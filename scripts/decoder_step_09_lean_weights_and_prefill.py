import statistics
import time

import torch

from decoder_layer_common import (
    compare_with_reference,
    load_decoder_layer_weights,
    load_module_reference,
    unpack_decoder_reference,
)
from decoder_optimized_layers import BfloatKernelDecoderLayer, MemoryLeanKernelDecoderLayer
from siglip_layer_common import append_to_optimization_log

prefill_length = 876
number_of_prefill_runs = 5
number_of_decode_iterations = 300

layer_variant_classes = [BfloatKernelDecoderLayer, MemoryLeanKernelDecoderLayer]

# ---- correctness: prefill + decode, layers 0 and 29 ----
correctness_by_variant = {}
for layer_index, reference_prefix in [(0, "decoder_layer_00"), (29, "decoder_layer_29")]:
    layer_weights = load_decoder_layer_weights(layer_index)
    prefill_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_0"))
    decode_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_1"))
    for layer_variant_class in layer_variant_classes:
        layer = layer_variant_class(layer_weights)
        key_value_cache = {}
        prefill_mask = prefill_reference["attention_mask"] if layer_variant_class is BfloatKernelDecoderLayer else None
        decode_mask = decode_reference["attention_mask"] if layer_variant_class is BfloatKernelDecoderLayer else None
        with torch.inference_mode():
            prefill_output = layer.forward(
                prefill_reference["hidden_states"], prefill_mask,
                prefill_reference["cosine"], prefill_reference["sine"], key_value_cache,
            )
            decode_output = layer.forward(
                decode_reference["hidden_states"], decode_mask,
                decode_reference["cosine"], decode_reference["sine"], key_value_cache,
            )
        variant_report = correctness_by_variant.setdefault(layer_variant_class.variant_name, {})
        variant_report[f"layer_{layer_index:02d}_prefill"] = compare_with_reference(prefill_output, prefill_reference["output"])
        variant_report[f"layer_{layer_index:02d}_decode"] = compare_with_reference(decode_output, decode_reference["output"])
    print(f"correctness check for layer {layer_index} done")

# ---- timing: prefill (876 tokens) and decode step, layer 0 ----
layer_weights = load_decoder_layer_weights(0)
prefill_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_0"))
decode_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_1"))
timing_results = {}
for layer_variant_class in layer_variant_classes:
    layer = layer_variant_class(layer_weights)
    prefill_mask = prefill_reference["attention_mask"] if layer_variant_class is BfloatKernelDecoderLayer else None
    prefill_seconds = []
    with torch.inference_mode():
        for run_index in range(number_of_prefill_runs + 1):
            prefill_cache = {}
            start_time = time.perf_counter()
            layer.forward(prefill_reference["hidden_states"], prefill_mask,
                          prefill_reference["cosine"], prefill_reference["sine"], prefill_cache)
            if run_index > 0:  # the first run is warm-up
                prefill_seconds.append(time.perf_counter() - start_time)
        decode_seconds = []
        for iteration_index in range(number_of_decode_iterations + 20):
            prefill_cache["current_length"] = prefill_length
            start_time = time.perf_counter()
            layer.forward(decode_reference["hidden_states"], None,
                          decode_reference["cosine"], decode_reference["sine"], prefill_cache)
            if iteration_index >= 20:
                decode_seconds.append(time.perf_counter() - start_time)
    timing_results[layer_variant_class.variant_name] = (
        1000 * statistics.median(prefill_seconds), 1000 * statistics.median(decode_seconds)
    )

previous_prefill, previous_decode = timing_results[BfloatKernelDecoderLayer.variant_name]
print(f"\n{'variant':<56}{'prefill ms':>11}{'×30 s':>8}{'decode ms':>11}{'×30 ms':>9}{'max rel. diff':>15}")
for variant_name, (prefill_milliseconds, decode_milliseconds) in timing_results.items():
    largest_relative_difference = max(
        check_report["maximum_difference_relative_to_largest_value"]
        for check_report in correctness_by_variant[variant_name].values()
    )
    print(f"{variant_name:<56}{prefill_milliseconds:>11.1f}{30 * prefill_milliseconds / 1000:>8.2f}"
          f"{decode_milliseconds:>11.3f}{30 * decode_milliseconds:>9.1f}{largest_relative_difference:>15.2e}")

lean_prefill, lean_decode = timing_results[MemoryLeanKernelDecoderLayer.variant_name]
append_to_optimization_log({
    "module": "M5_decoder_layer",
    "variant": MemoryLeanKernelDecoderLayer.variant_name,
    "previous_variant": BfloatKernelDecoderLayer.variant_name,
    "previous_prefill_milliseconds": previous_prefill,
    "optimized_prefill_milliseconds": lean_prefill,
    "previous_decode_milliseconds": previous_decode,
    "optimized_decode_milliseconds": lean_decode,
    "correctness": correctness_by_variant[MemoryLeanKernelDecoderLayer.variant_name],
})
print("\nlogged step 09 to results/optimization_log.jsonl")