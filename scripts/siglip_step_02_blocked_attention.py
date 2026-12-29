import gc
import os
import threading
import time

import psutil
import torch
import torch.nn.functional as functional

from siglip_layer_common import (
    HandBuiltSiglipEncoderLayer,
    append_to_optimization_log,
    attention_head_size,
    check_layer_variant_correctness,
    hidden_size,
    load_module_reference,
    load_siglip_layer_weights,
    time_layer_variant,
)

attention_core_stage_names = [
    "attention_scores_and_scale",
    "attention_softmax",
    "attention_weighted_sum",
    "attention_core",
]


def blocked_attention(query_states, key_states, value_states,
                      query_block_size=64, key_block_size=256):
    # all inputs: [tiles, heads, 1024, 64]; the 1/8 scale is already folded into the queries
    output_states = torch.empty_like(query_states)
    sequence_length = query_states.shape[2]
    for query_start in range(0, sequence_length, query_block_size):
        query_block = query_states[:, :, query_start:query_start + query_block_size]
        running_maximum = torch.full(query_block.shape[:-1] + (1,), float("-inf"))
        running_sum = torch.zeros(query_block.shape[:-1] + (1,))
        running_output = torch.zeros_like(query_block)
        for key_start in range(0, sequence_length, key_block_size):
            key_block = key_states[:, :, key_start:key_start + key_block_size]
            value_block = value_states[:, :, key_start:key_start + key_block_size]
            block_scores = torch.matmul(query_block, key_block.transpose(-2, -1))
            new_maximum = torch.maximum(running_maximum, block_scores.amax(dim=-1, keepdim=True))
            correction = torch.exp(running_maximum - new_maximum)
            block_weights = torch.exp(block_scores - new_maximum)
            running_sum = running_sum * correction + block_weights.sum(dim=-1, keepdim=True)
            running_output = running_output * correction + torch.matmul(block_weights, value_block)
            running_maximum = new_maximum
        output_states[:, :, query_start:query_start + query_block_size] = running_output / running_sum
    return output_states


class ScaleFoldedSiglipEncoderLayer(HandBuiltSiglipEncoderLayer):
    variant_name = "step_01_fold_attention_scale"

    def __init__(self, layer_weights):
        attention_scale = attention_head_size**-0.5
        folded_weights = dict(layer_weights)
        folded_weights["self_attn.q_proj.weight"] = layer_weights["self_attn.q_proj.weight"] * attention_scale
        folded_weights["self_attn.q_proj.bias"] = layer_weights["self_attn.q_proj.bias"] * attention_scale
        super().__init__(folded_weights)

    def compute_attention_scores(self, query_states, key_states):
        return torch.matmul(query_states, key_states.transpose(2, 3))

    def attention_core(self, query_states, key_states, value_states):
        raise NotImplementedError

    def self_attention_with_core(self, hidden_states, stage_timings):
        number_of_tiles, sequence_length, _ = hidden_states.shape
        start_time = time.perf_counter()
        query_states = self.split_into_heads(self.linear(hidden_states, "self_attn.q_proj"))
        key_states = self.split_into_heads(self.linear(hidden_states, "self_attn.k_proj"))
        value_states = self.split_into_heads(self.linear(hidden_states, "self_attn.v_proj"))
        start_time = self.record_stage(stage_timings, "attention_query_key_value_projections", start_time)

        attention_output = self.attention_core(query_states, key_states, value_states)
        attention_output = attention_output.transpose(1, 2).reshape(number_of_tiles, sequence_length, hidden_size)
        start_time = self.record_stage(stage_timings, "attention_core", start_time)

        attention_output = self.linear(attention_output, "self_attn.out_proj")
        self.record_stage(stage_timings, "attention_output_projection", start_time)
        return attention_output


class PythonBlockedAttentionSiglipEncoderLayer(ScaleFoldedSiglipEncoderLayer):
    variant_name = "step_02a_python_blocked_attention"

    def attention_core(self, query_states, key_states, value_states):
        return blocked_attention(query_states, key_states, value_states)

    def self_attention(self, hidden_states, stage_timings):
        return self.self_attention_with_core(hidden_states, stage_timings)


class PytorchSdpaSiglipEncoderLayer(ScaleFoldedSiglipEncoderLayer):
    variant_name = "step_02b_pytorch_sdpa_attention"

    def attention_core(self, query_states, key_states, value_states):
        return functional.scaled_dot_product_attention(
            query_states, key_states, value_states, scale=1.0
        )

    def self_attention(self, hidden_states, stage_timings):
        return self.self_attention_with_core(hidden_states, stage_timings)


def measure_peak_extra_memory_megabytes(layer, layer_input):
    current_process = psutil.Process(os.getpid())
    gc.collect()
    resident_bytes_before = current_process.memory_info().rss
    peak_resident_bytes = resident_bytes_before
    stop_event = threading.Event()

    def sample_until_stopped():
        nonlocal peak_resident_bytes
        while not stop_event.is_set():
            peak_resident_bytes = max(peak_resident_bytes, current_process.memory_info().rss)
            time.sleep(0.01)

    sampling_thread = threading.Thread(target=sample_until_stopped, daemon=True)
    sampling_thread.start()
    with torch.inference_mode():
        layer.forward(layer_input)
    stop_event.set()
    sampling_thread.join()
    return (peak_resident_bytes - resident_bytes_before) / 2**20


layer_variant_classes = [
    HandBuiltSiglipEncoderLayer,
    ScaleFoldedSiglipEncoderLayer,
    PythonBlockedAttentionSiglipEncoderLayer,
    PytorchSdpaSiglipEncoderLayer,
]

layer_weights = load_siglip_layer_weights(0)
layer_input = load_module_reference("vision_encoder_layer_00_call_0")["arguments"][0]

variant_results = []
for layer_variant_class in layer_variant_classes:
    correctness_results = check_layer_variant_correctness(layer_variant_class)
    layer = layer_variant_class(layer_weights)
    peak_extra_megabytes = measure_peak_extra_memory_megabytes(layer, layer_input)
    total_seconds, stage_seconds = time_layer_variant(layer, layer_input)
    attention_core_seconds = sum(
        stage_seconds.get(stage_name, 0.0) for stage_name in attention_core_stage_names
    )
    variant_results.append({
        "variant": layer_variant_class.variant_name,
        "total_seconds": total_seconds,
        "attention_core_seconds": attention_core_seconds,
        "peak_extra_megabytes": peak_extra_megabytes,
        "correctness": correctness_results,
        "stage_seconds": stage_seconds,
    })
    print(f"done: {layer_variant_class.variant_name}")

original_total_seconds = variant_results[0]["total_seconds"]
print(f"\n{'variant':<38}{'total s':>9}{'speed-up':>10}{'attn core s':>13}"
      f"{'peak extra MB':>15}{'max diff L0':>13}{'max diff L11':>14}")
for variant_result in variant_results:
    correctness_results = variant_result["correctness"]
    print(f"{variant_result['variant']:<38}"
          f"{variant_result['total_seconds']:>9.2f}"
          f"{original_total_seconds / variant_result['total_seconds']:>9.2f}x"
          f"{variant_result['attention_core_seconds']:>13.3f}"
          f"{variant_result['peak_extra_megabytes']:>15.0f}"
          f"{correctness_results['layer_00']['maximum_absolute_difference']:>13.2e}"
          f"{correctness_results['layer_11']['maximum_absolute_difference']:>14.2e}")

for variant_result in variant_results[2:]:
    append_to_optimization_log({
        "module": "M2_siglip_encoder_layer",
        "variant": variant_result["variant"],
        "number_of_tiles": int(layer_input.shape[0]),
        "original_seconds": original_total_seconds,
        "optimized_seconds": variant_result["total_seconds"],
        "speed_up": original_total_seconds / variant_result["total_seconds"],
        "attention_core_seconds": variant_result["attention_core_seconds"],
        "peak_extra_megabytes": variant_result["peak_extra_megabytes"],
        "correctness": variant_result["correctness"],
        "optimized_stage_seconds": variant_result["stage_seconds"],
    })
print("\nlogged step 02a and 02b to results/optimization_log.jsonl")