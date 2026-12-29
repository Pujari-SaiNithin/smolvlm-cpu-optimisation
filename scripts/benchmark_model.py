import argparse
import json
import os
import statistics
import threading
import time

import psutil
import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from decoder_optimized_layers import (
    BfloatKernelDecoderLayer,
    LeanOptimizedDecoderLayerModule,
    MemoryLeanKernelDecoderLayer,
    OptimizedDecoderLayerModule,
)
from siglip_layer_common import append_to_optimization_log
from siglip_optimized_layers import (
    OptimizedVisionEncoderLayerModule,
    PytorchSdpaSiglipEncoderLayer,
    SharedCompiledSiglipEncoderLayer,
)

number_of_threads = 4
maximum_new_tokens = 64
number_of_timed_runs = 3
memory_sampling_interval_seconds = 0.05

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
test_images_directory = os.path.join(project_directory, "test_images")
results_directory = os.path.join(project_directory, "results")
test_set_path = os.path.join(project_directory, "test_set.json")
baseline_results_path = os.path.join(results_directory, "baseline_results.json")
reference_tokens_path = "/mnt/d/smolvlm_optimization_references/baseline_token_ids.json"


# ---------- variant registry: each entry changes the loaded model in place ----------
def replace_vision_layers(model, optimized_layer_class):
    vision_encoder_layers = model.model.vision_model.encoder.layers
    for layer_index in range(len(vision_encoder_layers)):
        vision_encoder_layers[layer_index] = OptimizedVisionEncoderLayerModule(
            vision_encoder_layers[layer_index], optimized_layer_class
        )


def replace_decoder_layers(model, optimized_layer_class):
    decoder_layers = model.model.text_model.layers
    for layer_index in range(len(decoder_layers)):
        decoder_layers[layer_index] = OptimizedDecoderLayerModule(decoder_layers[layer_index], optimized_layer_class)


def apply_vision_compiled_and_decoder_kernel(model):
    replace_vision_layers(model, SharedCompiledSiglipEncoderLayer)
    replace_decoder_layers(model, BfloatKernelDecoderLayer)

def apply_final_optimized_model(model):
    replace_vision_layers(model, SharedCompiledSiglipEncoderLayer)
    decoder_layers = model.model.text_model.layers
    for layer_index in range(len(decoder_layers)):
        decoder_layers[layer_index] = LeanOptimizedDecoderLayerModule(
            decoder_layers[layer_index], MemoryLeanKernelDecoderLayer
        )


model_variants = {
    "baseline": None,
    "vision_sdpa": lambda model: replace_vision_layers(model, PytorchSdpaSiglipEncoderLayer),
    "vision_compiled": lambda model: replace_vision_layers(model, SharedCompiledSiglipEncoderLayer),
    "vision_compiled_decoder_kernel": apply_vision_compiled_and_decoder_kernel,
    "final_optimized": apply_final_optimized_model,
}


class StageTimer:
    def __init__(self):
        self.call_durations = {}
        self.start_times = {}

    def attach(self, module, stage_name):
        def before_forward(module, inputs):
            self.start_times[stage_name] = time.perf_counter()

        def after_forward(module, inputs, outputs):
            duration = time.perf_counter() - self.start_times[stage_name]
            self.call_durations.setdefault(stage_name, []).append(duration)

        module.register_forward_pre_hook(before_forward)
        module.register_forward_hook(after_forward)

    def reset(self):
        self.call_durations = {}


class MemoryMonitor:
    def __init__(self, sampling_interval_seconds):
        self.sampling_interval_seconds = sampling_interval_seconds
        self.current_process = psutil.Process(os.getpid())
        self.peak_resident_bytes = 0
        self.swap_used_bytes_at_start = 0
        self.peak_swap_used_bytes = 0
        self.stop_event = threading.Event()
        self.sampling_thread = None

    def sample_until_stopped(self):
        while not self.stop_event.is_set():
            self.peak_resident_bytes = max(self.peak_resident_bytes, self.current_process.memory_info().rss)
            self.peak_swap_used_bytes = max(self.peak_swap_used_bytes, psutil.swap_memory().used)
            time.sleep(self.sampling_interval_seconds)

    def start(self):
        self.peak_resident_bytes = self.current_process.memory_info().rss
        self.swap_used_bytes_at_start = psutil.swap_memory().used
        self.peak_swap_used_bytes = self.swap_used_bytes_at_start
        self.stop_event.clear()
        self.sampling_thread = threading.Thread(target=self.sample_until_stopped, daemon=True)
        self.sampling_thread.start()

    def stop(self):
        self.stop_event.set()
        self.sampling_thread.join()


def build_model_inputs(processor, image, question):
    chat_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(chat_messages, add_generation_prompt=True)
    start_time = time.perf_counter()
    model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
    return model_inputs, time.perf_counter() - start_time


def run_one_generation(model, model_inputs, stage_timer, memory_monitor, new_token_limit):
    stage_timer.reset()
    memory_monitor.start()
    with torch.inference_mode():
        start_time = time.perf_counter()
        generated_token_ids = model.generate(**model_inputs, max_new_tokens=new_token_limit, do_sample=False)
        total_seconds = time.perf_counter() - start_time
    memory_monitor.stop()

    prompt_length = model_inputs["input_ids"].shape[1]
    new_token_ids = generated_token_ids[0, prompt_length:].tolist()
    durations = stage_timer.call_durations
    text_decoder_durations = durations.get("text_decoder", [])
    language_model_head_durations = durations.get("language_model_head", [])
    decode_steps = max(len(text_decoder_durations) - 1, 0)
    decode_total_seconds = sum(text_decoder_durations[1:]) + sum(language_model_head_durations[1:])
    return {
        "total_seconds": total_seconds,
        "vision_encoder_seconds": sum(durations.get("vision_encoder", [])),
        "connector_seconds": sum(durations.get("connector", [])),
        "decoder_prefill_seconds": text_decoder_durations[0] if text_decoder_durations else 0.0,
        "language_model_head_prefill_seconds": (
            language_model_head_durations[0] if language_model_head_durations else 0.0
        ),
        "decode_steps": decode_steps,
        "decode_milliseconds_per_token": 1000 * decode_total_seconds / decode_steps if decode_steps else 0.0,
        "peak_resident_megabytes": memory_monitor.peak_resident_bytes / 2**20,
        "peak_swap_used_megabytes": memory_monitor.peak_swap_used_bytes / 2**20,
        "swap_growth_megabytes": (
            memory_monitor.peak_swap_used_bytes - memory_monitor.swap_used_bytes_at_start
        ) / 2**20,
        "new_token_ids": new_token_ids,
    }


def median_of(runs, field_name):
    return statistics.median(run[field_name] for run in runs)


argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("--variant", choices=sorted(model_variants), required=True)
variant_name = argument_parser.parse_args().variant
variant_results_path = os.path.join(results_directory, f"benchmark_{variant_name}.json")

processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()
if model_variants[variant_name] is not None:
    model_variants[variant_name](model)
print(f"variant: {variant_name}\n")

stage_timer = StageTimer()
stage_timer.attach(model.model.vision_model, "vision_encoder")
stage_timer.attach(model.model.connector, "connector")
stage_timer.attach(model.model.text_model, "text_decoder")
stage_timer.attach(model.lm_head, "language_model_head")
memory_monitor = MemoryMonitor(memory_sampling_interval_seconds)

with open(test_set_path) as test_set_file:
    test_cases = json.load(test_set_file)
test_cases.sort(key=lambda test_case: test_case["case_name"] == "photo_square")  # largest case last
with open(reference_tokens_path) as reference_tokens_file:
    reference_tokens = json.load(reference_tokens_file)
with open(baseline_results_path) as baseline_results_file:
    baseline_by_case = {case_result["case_name"]: case_result for case_result in json.load(baseline_results_file)}

# Global warm-up: one short run on the smallest case, not recorded.
warm_up_case = next(test_case for test_case in test_cases if test_case["case_name"] == "banner_panorama")
warm_up_image = Image.open(os.path.join(test_images_directory, warm_up_case["image_file"])).convert("RGB")
warm_up_inputs, _ = build_model_inputs(processor, warm_up_image, warm_up_case["question"])
global_warm_up_start_time = time.perf_counter()
run_one_generation(model, warm_up_inputs, stage_timer, memory_monitor, 2)
print(f"global warm-up done in {time.perf_counter() - global_warm_up_start_time:.1f} s\n")

all_case_results = []
for test_case in test_cases:
    case_name = test_case["case_name"]
    image = Image.open(os.path.join(test_images_directory, test_case["image_file"])).convert("RGB")
    processor_timings = []
    for _ in range(number_of_timed_runs):
        model_inputs, processor_seconds = build_model_inputs(processor, image, test_case["question"])
        processor_timings.append(processor_seconds)

    # Per-case warm-up, not recorded: includes any compile for a new tile count.
    warm_up_start_time = time.perf_counter()
    run_one_generation(model, model_inputs, stage_timer, memory_monitor, 1)
    per_case_warm_up_seconds = time.perf_counter() - warm_up_start_time
    print(f"  {case_name} warm-up (includes compile for a new tile count): {per_case_warm_up_seconds:.1f} s")

    runs = []
    for run_index in range(number_of_timed_runs):
        run_result = run_one_generation(model, model_inputs, stage_timer, memory_monitor, maximum_new_tokens)
        runs.append(run_result)
        print(f"  {case_name} run {run_index + 1}: {run_result['total_seconds']:.1f} s, "
              f"swap growth {run_result['swap_growth_megabytes']:.0f} MB")

    tokens_identical_across_runs = all(run["new_token_ids"] == runs[0]["new_token_ids"] for run in runs)
    tokens_match_baseline = runs[0]["new_token_ids"] == reference_tokens[case_name]["new_token_ids"]
    case_summary = {
        "case_name": case_name,
        "number_of_tiles": test_case["number_of_tiles"],
        "per_case_warm_up_seconds": per_case_warm_up_seconds,
        "processor_seconds_median": statistics.median(processor_timings),
        "total_seconds_median": median_of(runs, "total_seconds"),
        "vision_encoder_seconds_median": median_of(runs, "vision_encoder_seconds"),
        "connector_seconds_median": median_of(runs, "connector_seconds"),
        "decoder_prefill_seconds_median": median_of(runs, "decoder_prefill_seconds"),
        "language_model_head_prefill_seconds_median": median_of(runs, "language_model_head_prefill_seconds"),
        "decode_milliseconds_per_token_median": median_of(runs, "decode_milliseconds_per_token"),
        "generated_token_count": len(runs[0]["new_token_ids"]),
        "peak_resident_megabytes_maximum": max(run["peak_resident_megabytes"] for run in runs),
        "peak_swap_used_megabytes_maximum": max(run["peak_swap_used_megabytes"] for run in runs),
        "swap_growth_megabytes_maximum": max(run["swap_growth_megabytes"] for run in runs),
        "tokens_identical_across_runs": tokens_identical_across_runs,
        "tokens_match_baseline": tokens_match_baseline,
        "all_runs": [{key: value for key, value in run.items() if key != "new_token_ids"} for run in runs],
    }
    all_case_results.append(case_summary)
    with open(variant_results_path, "w") as results_file:
        json.dump(all_case_results, results_file, indent=2)

    baseline_case = baseline_by_case[case_name]
    print(f"{case_name}: tokens match baseline: {tokens_match_baseline} | "
          f"total {case_summary['total_seconds_median']:.1f} s "
          f"(baseline {baseline_case['total_seconds_median']:.1f}, "
          f"{baseline_case['total_seconds_median'] / case_summary['total_seconds_median']:.2f}x) | "
          f"vision {case_summary['vision_encoder_seconds_median']:.1f} s "
          f"(baseline {baseline_case['vision_encoder_seconds_median']:.1f}, "
          f"{baseline_case['vision_encoder_seconds_median'] / case_summary['vision_encoder_seconds_median']:.2f}x) | "
          f"prefill {case_summary['decoder_prefill_seconds_median']:.2f} s | "
          f"decode {case_summary['decode_milliseconds_per_token_median']:.0f} ms/token | "
          f"peak memory {case_summary['peak_resident_megabytes_maximum']:.0f} MB "
          f"(baseline {baseline_case['peak_resident_megabytes_maximum']:.0f}) | "
          f"swap growth {case_summary['swap_growth_megabytes_maximum']:.0f} MB\n")

decoder_fallback_calls = sum(
    getattr(decoder_layer, "fallback_call_count", 0) for decoder_layer in model.model.text_model.layers
)
print(f"decoder fallback calls to the original layer: {decoder_fallback_calls}")

append_to_optimization_log({
    "module": "full_model_benchmark",
    "variant": variant_name,
    "maximum_new_tokens": maximum_new_tokens,
    "number_of_timed_runs": number_of_timed_runs,
    "decoder_fallback_calls": decoder_fallback_calls,
    "all_tokens_match_baseline": all(case_result["tokens_match_baseline"] for case_result in all_case_results),
    "cases": [{key: value for key, value in case_result.items() if key != "all_runs"}
              for case_result in all_case_results],
})
print(f"results saved to {variant_results_path}")
print("logged to results/optimization_log.jsonl")