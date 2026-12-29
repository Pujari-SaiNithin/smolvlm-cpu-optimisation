import json
import os
import statistics
import threading
import time

import psutil
import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
maximum_new_tokens = 64
number_of_timed_runs = 3
memory_sampling_interval_seconds = 0.05

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
test_images_directory = os.path.join(project_directory, "test_images")
results_directory = os.path.join(project_directory, "results")
references_directory = "/mnt/d/smolvlm_optimization_references"
test_set_path = os.path.join(project_directory, "test_set.json")
baseline_results_path = os.path.join(results_directory, "baseline_results.json")
reference_tokens_path = os.path.join(references_directory, "baseline_token_ids.json")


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
        self.peak_swap_used_bytes = psutil.swap_memory().used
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
    processor_seconds = time.perf_counter() - start_time
    return model_inputs, processor_seconds


def run_one_generation(model, model_inputs, stage_timer, memory_monitor, new_token_limit):
    stage_timer.reset()
    memory_monitor.start()
    with torch.inference_mode():
        start_time = time.perf_counter()
        generated_token_ids = model.generate(
            **model_inputs,
            max_new_tokens=new_token_limit,
            do_sample=False,
        )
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
        "decode_milliseconds_per_token": (
            1000 * decode_total_seconds / decode_steps if decode_steps else 0.0
        ),
        "peak_resident_megabytes": memory_monitor.peak_resident_bytes / 2**20,
        "peak_swap_used_megabytes": memory_monitor.peak_swap_used_bytes / 2**20,
        "new_token_ids": new_token_ids,
    }


def median_of(runs, field_name):
    return statistics.median(run[field_name] for run in runs)


processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()

stage_timer = StageTimer()
stage_timer.attach(model.model.vision_model, "vision_encoder")
stage_timer.attach(model.model.connector, "connector")
stage_timer.attach(model.model.text_model, "text_decoder")
stage_timer.attach(model.lm_head, "language_model_head")
memory_monitor = MemoryMonitor(memory_sampling_interval_seconds)

with open(test_set_path) as test_set_file:
    test_cases = json.load(test_set_file)
test_cases.sort(key=lambda test_case: test_case["case_name"] == "photo_square")  # largest case last

# Warm-up: one short run on the smallest case, not recorded.
warm_up_case = next(test_case for test_case in test_cases if test_case["case_name"] == "banner_panorama")
warm_up_image = Image.open(os.path.join(test_images_directory, warm_up_case["image_file"])).convert("RGB")
warm_up_inputs, _ = build_model_inputs(processor, warm_up_image, warm_up_case["question"])
run_one_generation(model, warm_up_inputs, stage_timer, memory_monitor, 2)
print("warm-up done\n")

all_case_results = []
reference_tokens = {}
for test_case in test_cases:
    image = Image.open(os.path.join(test_images_directory, test_case["image_file"])).convert("RGB")
    processor_timings = []
    for _ in range(number_of_timed_runs):
        model_inputs, processor_seconds = build_model_inputs(processor, image, test_case["question"])
        processor_timings.append(processor_seconds)

    runs = []
    for run_index in range(number_of_timed_runs):
        run_result = run_one_generation(model, model_inputs, stage_timer, memory_monitor, maximum_new_tokens)
        runs.append(run_result)
        print(f"  {test_case['case_name']} run {run_index + 1}: {run_result['total_seconds']:.1f} s, "
              f"peak swap {run_result['peak_swap_used_megabytes']:.0f} MB")

    tokens_identical_across_runs = all(run["new_token_ids"] == runs[0]["new_token_ids"] for run in runs)
    answer_text = processor.decode(runs[0]["new_token_ids"], skip_special_tokens=True)
    case_summary = {
        "case_name": test_case["case_name"],
        "number_of_tiles": test_case["number_of_tiles"],
        "input_token_count": test_case["input_token_count"],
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
        "tokens_identical_across_runs": tokens_identical_across_runs,
        "answer_text": answer_text,
        "all_runs": [{key: value for key, value in run.items() if key != "new_token_ids"} for run in runs],
    }
    all_case_results.append(case_summary)
    reference_tokens[test_case["case_name"]] = {
        "new_token_ids": runs[0]["new_token_ids"],
        "answer_text": answer_text,
    }

    with open(baseline_results_path, "w") as results_file:
        json.dump(all_case_results, results_file, indent=2)
    with open(reference_tokens_path, "w") as reference_file:
        json.dump(reference_tokens, reference_file, indent=2)

    print(f"{test_case['case_name']}: total {case_summary['total_seconds_median']:.1f} s | "
          f"vision {case_summary['vision_encoder_seconds_median']:.1f} s | "
          f"prefill {case_summary['decoder_prefill_seconds_median']:.2f} s | "
          f"decode {case_summary['decode_milliseconds_per_token_median']:.0f} ms/token | "
          f"peak memory {case_summary['peak_resident_megabytes_maximum']:.0f} MB | "
          f"peak swap {case_summary['peak_swap_used_megabytes_maximum']:.0f} MB | "
          f"tokens identical: {tokens_identical_across_runs}")
    print(f"  answer: {answer_text[:100]}\n")

print(f"Results saved to {baseline_results_path}")
print(f"Reference tokens saved to {reference_tokens_path}")