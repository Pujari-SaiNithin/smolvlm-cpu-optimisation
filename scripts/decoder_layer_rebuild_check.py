import statistics
import time

import torch

from decoder_layer_common import (
    HandBuiltDecoderLayer,
    compare_with_reference,
    load_decoder_layer_weights,
    load_module_reference,
    memory_bandwidth_bytes_per_second,
    unpack_decoder_reference,
)

number_of_decode_iterations = 300
number_of_prefill_runs = 3

# ---- Part A: correctness in prefill mode and in decode mode, layers 0 and 29 ----
for layer_index, reference_prefix in [(0, "decoder_layer_00"), (29, "decoder_layer_29")]:
    hand_built_layer = HandBuiltDecoderLayer(load_decoder_layer_weights(layer_index))
    prefill_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_0"))
    decode_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_1"))
    key_value_cache = {}
    with torch.inference_mode():
        prefill_output = hand_built_layer.forward(
            prefill_reference["hidden_states"], prefill_reference["attention_mask"],
            prefill_reference["cosine"], prefill_reference["sine"], key_value_cache,
        )
        decode_output = hand_built_layer.forward(
            decode_reference["hidden_states"], decode_reference["attention_mask"],
            decode_reference["cosine"], decode_reference["sine"], key_value_cache,
        )
    for mode_name, produced_output, reference_output in [
        ("prefill", prefill_output, prefill_reference["output"]),
        ("decode ", decode_output, decode_reference["output"]),
    ]:
        comparison = compare_with_reference(produced_output, reference_output)
        print(f"layer {layer_index:02d} {mode_name}: bit identical = {comparison['bit_identical']} | "
              f"max difference = {comparison['maximum_absolute_difference']:.3e} | "
              f"relative = {comparison['maximum_difference_relative_to_largest_value']:.3e}")
    print(f"  key/value cache length after decode step: {key_value_cache['key_states'].shape[2]}")

# ---- Part B: decode-step cost map for layer 0 (cache of 876 tokens + 1 new token) ----
layer_weights = load_decoder_layer_weights(0)
hand_built_layer = HandBuiltDecoderLayer(layer_weights)
prefill_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_0"))
decode_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_1"))
prefill_cache = {}
with torch.inference_mode():
    hand_built_layer.forward(
        prefill_reference["hidden_states"], prefill_reference["attention_mask"],
        prefill_reference["cosine"], prefill_reference["sine"], prefill_cache,
    )

decode_step_seconds = []
decode_stage_totals = {}
with torch.inference_mode():
    for iteration_index in range(number_of_decode_iterations + 20):
        iteration_cache = {"key_states": prefill_cache["key_states"], "value_states": prefill_cache["value_states"]}
        stage_timings = {}
        start_time = time.perf_counter()
        hand_built_layer.forward(
            decode_reference["hidden_states"], decode_reference["attention_mask"],
            decode_reference["cosine"], decode_reference["sine"], iteration_cache, stage_timings,
        )
        elapsed_seconds = time.perf_counter() - start_time
        if iteration_index >= 20:  # the first 20 iterations are warm-up
            decode_step_seconds.append(elapsed_seconds)
            for stage_name, stage_seconds in stage_timings.items():
                decode_stage_totals[stage_name] = decode_stage_totals.get(stage_name, 0.0) + stage_seconds

decode_step_median_milliseconds = 1000 * statistics.median(decode_step_seconds)
layer_weight_bytes = sum(weight.numel() * 4 for weight in layer_weights.values())
memory_floor_milliseconds = 1000 * layer_weight_bytes / memory_bandwidth_bytes_per_second
print(f"\nDecode step, one decoder layer (cache 876 + 1 token), {number_of_decode_iterations} iterations:")
print(f"  median {decode_step_median_milliseconds:.3f} ms per layer  →  × 30 layers = "
      f"{30 * decode_step_median_milliseconds:.1f} ms per token")
print(f"  memory floor: {layer_weight_bytes / 2**20:.1f} MB of FP32 weights at 11 GB/s = "
      f"{memory_floor_milliseconds:.3f} ms per layer  →  × 30 = {30 * memory_floor_milliseconds:.1f} ms")
print(f"\n{'stage':<42}{'mean ms':>10}{'share':>9}")
sum_of_stage_means = sum(decode_stage_totals.values()) / number_of_decode_iterations
for stage_name, stage_total_seconds in decode_stage_totals.items():
    stage_mean_milliseconds = 1000 * stage_total_seconds / number_of_decode_iterations
    print(f"{stage_name:<42}{stage_mean_milliseconds:>10.3f}"
          f"{100 * stage_mean_milliseconds / (1000 * sum_of_stage_means):>8.1f}%")

# ---- Part C: prefill timing for layer 0 (876 tokens), for M5a later ----
prefill_seconds = []
prefill_stage_runs = []
with torch.inference_mode():
    hand_built_layer.forward(
        prefill_reference["hidden_states"], prefill_reference["attention_mask"],
        prefill_reference["cosine"], prefill_reference["sine"], {},
    )  # warm-up
    for _ in range(number_of_prefill_runs):
        stage_timings = {}
        start_time = time.perf_counter()
        hand_built_layer.forward(
            prefill_reference["hidden_states"], prefill_reference["attention_mask"],
            prefill_reference["cosine"], prefill_reference["sine"], {}, stage_timings,
        )
        prefill_seconds.append(time.perf_counter() - start_time)
        prefill_stage_runs.append(stage_timings)

prefill_median_seconds = statistics.median(prefill_seconds)
print(f"\nPrefill, one decoder layer, 876 tokens: median {1000 * prefill_median_seconds:.1f} ms  "
      f"→ × 30 layers = {30 * prefill_median_seconds:.2f} s")
print(f"{'stage':<42}{'median ms':>10}{'share':>9}")
for stage_name in prefill_stage_runs[0]:
    stage_median_milliseconds = 1000 * statistics.median(run[stage_name] for run in prefill_stage_runs)
    print(f"{stage_name:<42}{stage_median_milliseconds:>10.2f}"
          f"{100 * stage_median_milliseconds / (1000 * prefill_median_seconds):>8.1f}%")