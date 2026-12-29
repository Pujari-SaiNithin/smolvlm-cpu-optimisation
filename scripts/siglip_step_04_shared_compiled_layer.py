import statistics
import time

import torch

from siglip_layer_common import (
    append_to_optimization_log,
    load_module_reference,
    load_siglip_layer_weights,
    time_layer_variant,
)
from siglip_optimized_layers import (
    ChunkedMlp1024SiglipEncoderLayer,
    PytorchSdpaSiglipEncoderLayer,
    SharedCompiledChunkedSiglipEncoderLayer,
    SharedCompiledSiglipEncoderLayer,
)

number_of_timing_rounds = 7


def describe_difference(produced_output, reference_output):
    absolute_difference = (produced_output - reference_output).abs()
    return {
        "maximum_absolute_difference": absolute_difference.max().item(),
        "maximum_difference_relative_to_largest_value": (
            absolute_difference.max() / reference_output.abs().max()
        ).item(),
    }


def time_first_call_seconds(layer, layer_input):
    with torch.inference_mode():
        start_time = time.perf_counter()
        produced_output = layer.forward(layer_input)
        return time.perf_counter() - start_time, produced_output


compiled_variant_classes = [SharedCompiledSiglipEncoderLayer, SharedCompiledChunkedSiglipEncoderLayer]

# ---- compile behaviour + correctness ----
first_call_report = {}
correctness_by_variant = {}
for layer_index, reference_name in [(0, "vision_encoder_layer_00_call_0"), (11, "vision_encoder_layer_11_call_0")]:
    layer_weights = load_siglip_layer_weights(layer_index)
    reference_record = load_module_reference(reference_name)
    layer_input = reference_record["arguments"][0]
    reference_output = reference_record["output"]
    for layer_variant_class in compiled_variant_classes:
        layer = layer_variant_class(layer_weights)
        first_call_seconds, produced_output = time_first_call_seconds(layer, layer_input)
        first_call_report.setdefault(layer_variant_class.variant_name, {})[f"layer_{layer_index:02d}_13_tiles"] = first_call_seconds
        correctness_by_variant.setdefault(layer_variant_class.variant_name, {})[f"layer_{layer_index:02d}"] = (
            describe_difference(produced_output, reference_output)
        )
    del reference_record, layer_input, reference_output
    print(f"compile + correctness check for layer {layer_index} done")

# a different tile count (5 tiles) triggers a new compile for the new shape
layer_weights = load_siglip_layer_weights(0)
layer_input = load_module_reference("vision_encoder_layer_00_call_0")["arguments"][0]
five_tile_input = layer_input[:5].contiguous()
for layer_variant_class in compiled_variant_classes:
    first_call_seconds, _ = time_first_call_seconds(layer_variant_class(layer_weights), five_tile_input)
    first_call_report[layer_variant_class.variant_name]["layer_00_5_tiles_new_shape"] = first_call_seconds
print("new-shape compile check done")

try:
    from torch._dynamo.utils import counters
    unique_compiled_graphs = int(counters["stats"]["unique_graphs"])
except Exception:
    unique_compiled_graphs = -1

# ---- fair interleaved timing on layer 0, 13 tiles ----
timed_layers = {
    PytorchSdpaSiglipEncoderLayer.variant_name: PytorchSdpaSiglipEncoderLayer(layer_weights),
    ChunkedMlp1024SiglipEncoderLayer.variant_name: ChunkedMlp1024SiglipEncoderLayer(layer_weights),
    SharedCompiledSiglipEncoderLayer.variant_name: SharedCompiledSiglipEncoderLayer(layer_weights),
    SharedCompiledChunkedSiglipEncoderLayer.variant_name: SharedCompiledChunkedSiglipEncoderLayer(layer_weights),
}
timings_by_variant = {variant_name: [] for variant_name in timed_layers}
for round_index in range(number_of_timing_rounds):
    for variant_name, layer in timed_layers.items():
        seconds, _ = time_layer_variant(layer, layer_input, number_of_timed_runs=1)
        timings_by_variant[variant_name].append(seconds)
    print(f"timing round {round_index + 1} of {number_of_timing_rounds} done")

reference_median = statistics.median(timings_by_variant[PytorchSdpaSiglipEncoderLayer.variant_name])
print(f"\n{'variant':<66}{'min s':>7}{'median s':>9}{'max s':>7}{'vs SDPA':>9}")
for variant_name, timings in timings_by_variant.items():
    print(f"{variant_name:<66}{min(timings):>7.2f}{statistics.median(timings):>9.2f}{max(timings):>7.2f}"
          f"{reference_median / statistics.median(timings):>8.2f}x")

print(f"\n{'compiled variant':<66}{'rel. diff L0':>13}{'rel. diff L11':>14}")
for variant_name, layer_reports in correctness_by_variant.items():
    print(f"{variant_name:<66}"
          f"{layer_reports['layer_00']['maximum_difference_relative_to_largest_value']:>13.2e}"
          f"{layer_reports['layer_11']['maximum_difference_relative_to_largest_value']:>14.2e}")

print(f"\nfirst-call times (include compiling when needed):")
for variant_name, call_times in first_call_report.items():
    print(f"  {variant_name}")
    for call_name, call_seconds in call_times.items():
        print(f"    {call_name:<32}{call_seconds:>8.1f} s")
print(f"unique compiled graphs: {unique_compiled_graphs}")

for variant_name in [SharedCompiledSiglipEncoderLayer.variant_name, SharedCompiledChunkedSiglipEncoderLayer.variant_name]:
    timings = timings_by_variant[variant_name]
    append_to_optimization_log({
        "module": "M2_siglip_encoder_layer",
        "variant": variant_name,
        "number_of_tiles": 13,
        "number_of_timing_rounds": number_of_timing_rounds,
        "reference_variant": PytorchSdpaSiglipEncoderLayer.variant_name,
        "reference_seconds": reference_median,
        "optimized_seconds": statistics.median(timings),
        "minimum_seconds": min(timings),
        "maximum_seconds": max(timings),
        "speed_up_over_reference": reference_median / statistics.median(timings),
        "all_round_seconds": timings,
        "correctness": correctness_by_variant[variant_name],
        "first_call_seconds": first_call_report[variant_name],
        "unique_compiled_graphs": unique_compiled_graphs,
    })
print("\nlogged step 04 variants to results/optimization_log.jsonl")