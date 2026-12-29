import statistics
import time

import torch
import torch.nn.functional as functional

from bfloat16_kernel import bfloat16_weight_matrix_vector_product
from decoder_layer_common import (
    compare_with_reference,
    load_decoder_layer_weights,
    load_module_reference,
    unpack_decoder_reference,
)
from decoder_optimized_layers import FusedProjectionsDecoderLayer
from siglip_layer_common import append_to_optimization_log

prefill_length = 876
number_of_decode_iterations = 300
number_of_timing_rounds = 3
number_of_kernel_repetitions = 300

kernel_weight_names = [
    "self_attn.qkv_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_up_proj.weight",
    "mlp.down_proj.weight",
]


class BfloatKernelDecoderLayer(FusedProjectionsDecoderLayer):
    variant_name = "step_07_bfloat16_avx2_kernel_for_decode"

    def __init__(self, layer_weights):
        super().__init__(layer_weights)
        self.bfloat16_weights = {
            weight_name: self.weights[weight_name].to(torch.bfloat16).contiguous()
            for weight_name in kernel_weight_names
        }

    def linear(self, hidden_states, weight_name):
        bfloat16_weight = self.bfloat16_weights.get(weight_name)
        if bfloat16_weight is not None and hidden_states.shape[-2] == 1:  # one token: decode
            return bfloat16_weight_matrix_vector_product(hidden_states, bfloat16_weight)
        return super().linear(hidden_states, weight_name)


def median_milliseconds(function_to_time, repetitions):
    for _ in range(20):
        function_to_time()
    durations = []
    for _ in range(repetitions):
        start_time = time.perf_counter()
        function_to_time()
        durations.append(time.perf_counter() - start_time)
    return 1000 * statistics.median(durations)


# ---- Part A: the kernel alone, on every decode weight shape of layer 0 ----
layer_weights = load_decoder_layer_weights(0)
reference_layer = FusedProjectionsDecoderLayer(layer_weights)
print("Part A: kernel vs PyTorch on each weight (layer 0, one token)")
print(f"{'weight':<30}{'shape':>14}{'low 16 bits zero':>18}{'rel. diff':>11}"
      f"{'PyTorch ms':>12}{'kernel ms':>11}{'speed-up':>10}{'kernel GB/s':>13}")
with torch.inference_mode():
    for weight_name in kernel_weight_names:
        weight_float32 = reference_layer.weights[weight_name].contiguous()
        weight_bfloat16 = weight_float32.to(torch.bfloat16).contiguous()
        low_bits_are_zero = bool(((weight_float32.view(torch.int32) & 0xFFFF) == 0).all())
        input_vector = torch.randn(1, 1, weight_float32.shape[1])
        pytorch_output = functional.linear(input_vector, weight_float32)
        kernel_output = bfloat16_weight_matrix_vector_product(input_vector, weight_bfloat16)
        relative_difference = ((kernel_output - pytorch_output).abs().max() / pytorch_output.abs().max()).item()
        pytorch_milliseconds = median_milliseconds(
            lambda: functional.linear(input_vector, weight_float32), number_of_kernel_repetitions)
        kernel_milliseconds = median_milliseconds(
            lambda: bfloat16_weight_matrix_vector_product(input_vector, weight_bfloat16), number_of_kernel_repetitions)
        kernel_gigabytes_per_second = weight_bfloat16.numel() * 2 / (kernel_milliseconds / 1000) / 1e9
        shape_text = f"{weight_float32.shape[0]}x{weight_float32.shape[1]}"
        print(f"{weight_name:<30}{shape_text:>14}{str(low_bits_are_zero):>18}{relative_difference:>11.2e}"
              f"{pytorch_milliseconds:>12.3f}{kernel_milliseconds:>11.3f}"
              f"{pytorch_milliseconds / kernel_milliseconds:>9.2f}x{kernel_gigabytes_per_second:>13.1f}")

# ---- Part B: correctness of the full layer, prefill + decode, layers 0 and 29 ----
print("\nPart B: decoder layer with the kernel (decode uses the kernel, prefill uses PyTorch)")
correctness_report = {}
for layer_index, reference_prefix in [(0, "decoder_layer_00"), (29, "decoder_layer_29")]:
    kernel_layer = BfloatKernelDecoderLayer(load_decoder_layer_weights(layer_index))
    prefill_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_0"))
    decode_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_1"))
    key_value_cache = {}
    with torch.inference_mode():
        prefill_output = kernel_layer.forward(
            prefill_reference["hidden_states"], prefill_reference["attention_mask"],
            prefill_reference["cosine"], prefill_reference["sine"], key_value_cache,
        )
        decode_output = kernel_layer.forward(
            decode_reference["hidden_states"], decode_reference["attention_mask"],
            decode_reference["cosine"], decode_reference["sine"], key_value_cache,
        )
    for mode_name, produced_output, reference_output in [
        ("prefill", prefill_output, prefill_reference["output"]),
        ("decode", decode_output, decode_reference["output"]),
    ]:
        report = compare_with_reference(produced_output, reference_output)
        correctness_report[f"layer_{layer_index:02d}_{mode_name}"] = report
        print(f"  layer {layer_index:02d} {mode_name:<8} relative difference "
              f"{report['maximum_difference_relative_to_largest_value']:.2e}  bit identical {report['bit_identical']}")

# ---- Part C: decode-step timing, step 06 vs step 07, interleaved ----
prefill_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_0"))
decode_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_1"))
prepared_variants = {}
for layer_variant_class in [FusedProjectionsDecoderLayer, BfloatKernelDecoderLayer]:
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
    return 1000 * statistics.median(step_seconds), {
        stage_name: 1000 * total_seconds / number_of_decode_iterations for stage_name, total_seconds in stage_totals.items()
    }


round_results = {variant_name: [] for variant_name in prepared_variants}
for round_index in range(number_of_timing_rounds):
    for variant_name, (layer, prefill_cache) in prepared_variants.items():
        round_results[variant_name].append(time_decode_steps(layer, prefill_cache))
    print(f"timing round {round_index + 1} of {number_of_timing_rounds} done")

previous_name = FusedProjectionsDecoderLayer.variant_name
previous_median = statistics.median(result[0] for result in round_results[previous_name])
print(f"\nPart C: decode step, one layer, cache 876")
print(f"{'variant':<46}{'median ms':>10}{'×30 ms':>9}{'vs step 06':>12}")
for variant_name, results in round_results.items():
    variant_median = statistics.median(result[0] for result in results)
    print(f"{variant_name:<46}{variant_median:>10.3f}{30 * variant_median:>9.1f}{previous_median / variant_median:>11.2f}x")

print(f"\n{'stage':<42}{'step 06':>10}{'step 07':>10}")
for stage_name in round_results[previous_name][0][1]:
    stage_values = [statistics.median(result[1][stage_name] for result in round_results[variant_name])
                    for variant_name in prepared_variants]
    print(f"{stage_name:<42}{stage_values[0]:>10.3f}{stage_values[1]:>10.3f}")

kernel_median = statistics.median(result[0] for result in round_results[BfloatKernelDecoderLayer.variant_name])
append_to_optimization_log({
    "module": "M5b_decoder_layer_decode_step",
    "variant": BfloatKernelDecoderLayer.variant_name,
    "cache_length": prefill_length,
    "previous_variant": previous_name,
    "previous_median_milliseconds": previous_median,
    "optimized_median_milliseconds": kernel_median,
    "speed_up_over_previous": previous_median / kernel_median,
    "correctness": correctness_report,
})
print("\nlogged step 07 to results/optimization_log.jsonl")