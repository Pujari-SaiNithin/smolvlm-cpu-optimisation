import statistics
import time

import torch

from decoder_layer_common import (
    compare_with_reference,
    load_decoder_layer_weights,
    load_module_reference,
    memory_bandwidth_bytes_per_second,
    unpack_decoder_reference,
)
from decoder_optimized_layers import FusedProjectionsDecoderLayer, StaticCacheGroupedAttentionDecoderLayer
from siglip_layer_common import append_to_optimization_log

prefill_length = 876
number_of_decode_iterations = 300
number_of_timing_rounds = 3

stage_weight_bytes = {
    "attention_query_key_value_projections": 960 * 576 * 4,
    "attention_output_projection": 576 * 576 * 4,
    "mlp_gate_and_up_projections": 3072 * 576 * 4,
    "mlp_down_projection": 576 * 1536 * 4,
}

layer_variant_classes = [StaticCacheGroupedAttentionDecoderLayer, FusedProjectionsDecoderLayer]

# ---- correctness: vs the original reference, and vs the current best (05c) ----
correctness_by_variant = {}
for layer_index, reference_prefix in [(0, "decoder_layer_00"), (29, "decoder_layer_29")]:
    layer_weights = load_decoder_layer_weights(layer_index)
    prefill_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_0"))
    decode_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_1"))
    current_best_outputs = {}
    for layer_variant_class in layer_variant_classes:
        layer = layer_variant_class(layer_weights)
        key_value_cache = {}
        with torch.inference_mode():
            prefill_output = layer.forward(
                prefill_reference["hidden_states"], prefill_reference["attention_mask"],
                prefill_reference["cosine"], prefill_reference["sine"], key_value_cache,
            )
            decode_output = layer.forward(
                decode_reference["hidden_states"], decode_reference["attention_mask"],
                decode_reference["cosine"], decode_reference["sine"], key_value_cache,
            )
        if not current_best_outputs:
            current_best_outputs = {"prefill": prefill_output, "decode": decode_output}
        variant_report = correctness_by_variant.setdefault(layer_variant_class.variant_name, {})
        for mode_name, produced_output, reference_output in [
            ("prefill", prefill_output, prefill_reference["output"]),
            ("decode", decode_output, decode_reference["output"]),
        ]:
            report = compare_with_reference(produced_output, reference_output)
            report["bit_identical_to_current_best"] = torch.equal(produced_output, current_best_outputs[mode_name])
            variant_report[f"layer_{layer_index:02d}_{mode_name}"] = report
    print(f"correctness check for layer {layer_index} done")

# ---- decode timing, layer 0, interleaved rounds, with per-stage means ----
layer_weights = load_decoder_layer_weights(0)
prefill_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_0"))
decode_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_1"))

prepared_variants = {}
for layer_variant_class in layer_variant_classes:
    layer = layer_variant_class(layer_weights)
    prefill_cache = {}
    with torch.inference_mode():
        layer.forward(
            prefill_reference["hidden_states"], prefill_reference["attention_mask"],
            prefill_reference["cosine"], prefill_reference["sine"], prefill_cache,
        )
    prepared_variants[layer_variant_class.variant_name] = (layer, prefill_cache)


def time_decode_steps(layer, prefill_cache):
    step_seconds = []
    stage_totals = {}
    with torch.inference_mode():
        for iteration_index in range(number_of_decode_iterations + 20):
            prefill_cache["current_length"] = prefill_length
            stage_timings = {}
            start_time = time.perf_counter()
            layer.forward(
                decode_reference["hidden_states"], decode_reference["attention_mask"],
                decode_reference["cosine"], decode_reference["sine"], prefill_cache, stage_timings,
            )
            elapsed_seconds = time.perf_counter() - start_time
            if iteration_index >= 20:
                step_seconds.append(elapsed_seconds)
                for stage_name, stage_seconds in stage_timings.items():
                    stage_totals[stage_name] = stage_totals.get(stage_name, 0.0) + stage_seconds
    stage_means_milliseconds = {
        stage_name: 1000 * total_seconds / number_of_decode_iterations for stage_name, total_seconds in stage_totals.items()
    }
    return 1000 * statistics.median(step_seconds), stage_means_milliseconds


round_results = {variant_name: [] for variant_name in prepared_variants}
for round_index in range(number_of_timing_rounds):
    for variant_name, (layer, prefill_cache) in prepared_variants.items():
        round_results[variant_name].append(time_decode_steps(layer, prefill_cache))
    print(f"timing round {round_index + 1} of {number_of_timing_rounds} done")

current_best_name = StaticCacheGroupedAttentionDecoderLayer.variant_name
current_best_median = statistics.median(result[0] for result in round_results[current_best_name])
print(f"\n{'variant':<46}{'median ms':>10}{'×30 ms':>9}{'vs 05c':>9}{'max rel. diff':>15}{'same as 05c (P0 D0 P29 D29)':>30}")
for variant_name, results in round_results.items():
    median_milliseconds = statistics.median(result[0] for result in results)
    variant_report = correctness_by_variant[variant_name]
    largest_relative_difference = max(
        check_report["maximum_difference_relative_to_largest_value"] for check_report in variant_report.values()
    )
    same_as_best_flags = " ".join(
        "Y" if variant_report[check_name]["bit_identical_to_current_best"] else "N"
        for check_name in ["layer_00_prefill", "layer_00_decode", "layer_29_prefill", "layer_29_decode"]
    )
    print(f"{variant_name:<46}{median_milliseconds:>10.3f}{30 * median_milliseconds:>9.1f}"
          f"{current_best_median / median_milliseconds:>8.2f}x{largest_relative_difference:>15.2e}{same_as_best_flags:>30}")
    if variant_name != current_best_name:
        append_to_optimization_log({
            "module": "M5b_decoder_layer_decode_step",
            "variant": variant_name,
            "cache_length": prefill_length,
            "current_best_median_milliseconds": current_best_median,
            "optimized_median_milliseconds": median_milliseconds,
            "speed_up_over_current_best": current_best_median / median_milliseconds,
            "correctness": variant_report,
        })

print(f"\nstage means (ms) compared with the FP32 / BF16 memory floor at 11 GB/s:")
print(f"{'stage':<42}{'05c':>9}{'06':>9}{'FP32 floor':>12}{'BF16 floor':>12}")
for stage_name in round_results[current_best_name][0][1]:
    stage_values = []
    for variant_name in prepared_variants:
        stage_values.append(statistics.median(result[1][stage_name] for result in round_results[variant_name]))
    weight_bytes = stage_weight_bytes.get(stage_name)
    fp32_floor_text = f"{1000 * weight_bytes / memory_bandwidth_bytes_per_second:.3f}" if weight_bytes else "-"
    bf16_floor_text = f"{1000 * weight_bytes / 2 / memory_bandwidth_bytes_per_second:.3f}" if weight_bytes else "-"
    print(f"{stage_name:<42}{stage_values[0]:>9.3f}{stage_values[1]:>9.3f}{fp32_floor_text:>12}{bf16_floor_text:>12}")
print("\nlogged step 06 to results/optimization_log.jsonl")