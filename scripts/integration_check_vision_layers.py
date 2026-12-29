import json
import os
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

from siglip_optimized_layers import OptimizedVisionEncoderLayerModule, PytorchSdpaSiglipEncoderLayer
from siglip_layer_common import append_to_optimization_log

number_of_threads = 4
maximum_new_tokens = 64
torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
test_images_directory = os.path.join(project_directory, "test_images")
test_set_path = os.path.join(project_directory, "test_set.json")
baseline_results_path = os.path.join(project_directory, "results", "baseline_results.json")
reference_tokens_path = "/mnt/d/smolvlm_optimization_references/baseline_token_ids.json"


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


processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()

vision_encoder_layers = model.model.vision_model.encoder.layers
for layer_index in range(len(vision_encoder_layers)):
    vision_encoder_layers[layer_index] = OptimizedVisionEncoderLayerModule(
        vision_encoder_layers[layer_index], PytorchSdpaSiglipEncoderLayer
    )
print(f"replaced {len(vision_encoder_layers)} vision encoder layers with {PytorchSdpaSiglipEncoderLayer.variant_name}\n")

stage_timer = StageTimer()
stage_timer.attach(model.model.vision_model, "vision_encoder")

with open(test_set_path) as test_set_file:
    test_cases = json.load(test_set_file)
with open(reference_tokens_path) as reference_tokens_file:
    reference_tokens = json.load(reference_tokens_file)
with open(baseline_results_path) as baseline_results_file:
    baseline_vision_seconds = {
        case_result["case_name"]: case_result["vision_encoder_seconds_median"]
        for case_result in json.load(baseline_results_file)
    }

integration_results = []
for test_case in test_cases:
    image = Image.open(os.path.join(test_images_directory, test_case["image_file"])).convert("RGB")
    chat_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": test_case["question"]},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(chat_messages, add_generation_prompt=True)
    model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")

    stage_timer.reset()
    with torch.inference_mode():
        start_time = time.perf_counter()
        generated_token_ids = model.generate(**model_inputs, max_new_tokens=maximum_new_tokens, do_sample=False)
        total_seconds = time.perf_counter() - start_time

    prompt_length = model_inputs["input_ids"].shape[1]
    new_token_ids = generated_token_ids[0, prompt_length:].tolist()
    baseline_token_ids = reference_tokens[test_case["case_name"]]["new_token_ids"]
    tokens_match = new_token_ids == baseline_token_ids
    first_difference_position = None
    if not tokens_match:
        first_difference_position = next(
            (position for position, (new_token, old_token) in enumerate(zip(new_token_ids, baseline_token_ids))
             if new_token != old_token),
            min(len(new_token_ids), len(baseline_token_ids)),
        )

    vision_seconds = sum(stage_timer.call_durations.get("vision_encoder", []))
    baseline_seconds = baseline_vision_seconds[test_case["case_name"]]
    integration_results.append({
        "case_name": test_case["case_name"],
        "number_of_tiles": test_case["number_of_tiles"],
        "tokens_match_baseline": tokens_match,
        "first_difference_position": first_difference_position,
        "vision_encoder_seconds": vision_seconds,
        "baseline_vision_encoder_seconds": baseline_seconds,
        "total_seconds": total_seconds,
    })
    print(f"{test_case['case_name']:<20} tiles {test_case['number_of_tiles']:>2} | "
          f"tokens match: {tokens_match} | vision {vision_seconds:5.1f} s "
          f"(baseline {baseline_seconds:5.1f} s, {baseline_seconds / vision_seconds:.2f}x) | "
          f"total {total_seconds:5.1f} s")
    if not tokens_match:
        print(f"   first different token at position {first_difference_position}")

fallback_calls = sum(layer.fallback_call_count for layer in vision_encoder_layers)
print(f"\nfallback calls to the original layer: {fallback_calls}")

append_to_optimization_log({
    "module": "integration_full_model",
    "variant": "vision_layers_" + PytorchSdpaSiglipEncoderLayer.variant_name,
    "maximum_new_tokens": maximum_new_tokens,
    "all_tokens_match_baseline": all(result["tokens_match_baseline"] for result in integration_results),
    "fallback_calls": fallback_calls,
    "cases": integration_results,
})
print("logged to results/optimization_log.jsonl")