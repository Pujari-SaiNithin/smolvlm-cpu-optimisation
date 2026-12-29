import statistics

import torch
import torch.nn.functional as functional

from siglip_layer_common import (
    append_to_optimization_log,
    attention_head_size,
    hidden_size,
    load_module_reference,
    load_siglip_layer_weights,
    number_of_attention_heads,
    time_layer_variant,
)
from siglip_optimized_layers import PytorchSdpaSiglipEncoderLayer

number_of_timing_rounds = 7


class FusedQueryKeyValueSiglipEncoderLayer(PytorchSdpaSiglipEncoderLayer):
    variant_name = "step_03a_fused_query_key_value_projection"

    def __init__(self, layer_weights):
        super().__init__(layer_weights)  # folds the 1/8 scale into q_proj first
        self.weights["self_attn.qkv_proj.weight"] = torch.cat(
            [self.weights["self_attn.q_proj.weight"],
             self.weights["self_attn.k_proj.weight"],
             self.weights["self_attn.v_proj.weight"]], dim=0
        ).contiguous()
        self.weights["self_attn.qkv_proj.bias"] = torch.cat(
            [self.weights["self_attn.q_proj.bias"],
             self.weights["self_attn.k_proj.bias"],
             self.weights["self_attn.v_proj.bias"]], dim=0
        ).contiguous()

    def self_attention(self, hidden_states, stage_timings):
        number_of_tiles, sequence_length, _ = hidden_states.shape
        projected_states = self.linear(hidden_states, "self_attn.qkv_proj")  # [tiles, 1024, 2304]
        projected_states = projected_states.view(
            number_of_tiles, sequence_length, 3, number_of_attention_heads, attention_head_size
        ).permute(2, 0, 3, 1, 4)  # [3, tiles, heads, 1024, 64]
        query_states, key_states, value_states = projected_states[0], projected_states[1], projected_states[2]
        attention_output = functional.scaled_dot_product_attention(
            query_states, key_states, value_states, scale=1.0
        )
        attention_output = attention_output.transpose(1, 2).reshape(number_of_tiles, sequence_length, hidden_size)
        return self.linear(attention_output, "self_attn.out_proj")


class ChunkedMultilayerPerceptronMixin:
    tokens_per_chunk = 1024

    def multilayer_perceptron(self, hidden_states, stage_timings):
        flattened_states = hidden_states.reshape(-1, hidden_size)
        output_states = torch.empty_like(flattened_states)
        for chunk_start in range(0, flattened_states.shape[0], self.tokens_per_chunk):
            chunk_end = chunk_start + self.tokens_per_chunk
            intermediate_states = functional.linear(
                flattened_states[chunk_start:chunk_end], self.weights["mlp.fc1.weight"], self.weights["mlp.fc1.bias"]
            )
            intermediate_states = functional.gelu(intermediate_states, approximate="tanh")
            output_states[chunk_start:chunk_end] = functional.linear(
                intermediate_states, self.weights["mlp.fc2.weight"], self.weights["mlp.fc2.bias"]
            )
        return output_states.view_as(hidden_states)


class ChunkedMlp1024SiglipEncoderLayer(ChunkedMultilayerPerceptronMixin, FusedQueryKeyValueSiglipEncoderLayer):
    variant_name = "step_03b_fused_qkv_and_mlp_chunks_of_1024_tokens"
    tokens_per_chunk = 1024


class ChunkedMlp512SiglipEncoderLayer(ChunkedMultilayerPerceptronMixin, FusedQueryKeyValueSiglipEncoderLayer):
    variant_name = "step_03e_fused_qkv_and_mlp_chunks_of_512_tokens"
    tokens_per_chunk = 512


class ChunkedMlp256SiglipEncoderLayer(ChunkedMultilayerPerceptronMixin, FusedQueryKeyValueSiglipEncoderLayer):
    variant_name = "step_03c_fused_qkv_and_mlp_chunks_of_256_tokens"
    tokens_per_chunk = 256


class CompiledSiglipEncoderLayer:
    variant_name = "step_03d_fused_qkv_with_torch_compile"

    def __init__(self, layer_weights):
        self.inner_layer = FusedQueryKeyValueSiglipEncoderLayer(layer_weights)
        self.compiled_forward = torch.compile(self.pure_forward, dynamic=False)

    def pure_forward(self, hidden_states):
        inner_layer = self.inner_layer
        residual = hidden_states
        hidden_states = inner_layer.layer_norm(hidden_states, "layer_norm1")
        hidden_states = residual + inner_layer.self_attention(hidden_states, None)
        residual = hidden_states
        hidden_states = inner_layer.layer_norm(hidden_states, "layer_norm2")
        hidden_states = functional.linear(
            hidden_states, inner_layer.weights["mlp.fc1.weight"], inner_layer.weights["mlp.fc1.bias"]
        )
        hidden_states = functional.gelu(hidden_states, approximate="tanh")
        hidden_states = functional.linear(
            hidden_states, inner_layer.weights["mlp.fc2.weight"], inner_layer.weights["mlp.fc2.bias"]
        )
        return residual + hidden_states

    def forward(self, hidden_states, stage_timings=None):
        return self.compiled_forward(hidden_states)


def describe_difference(produced_output, reference_output):
    absolute_difference = (produced_output - reference_output).abs()
    return {
        "maximum_absolute_difference": absolute_difference.max().item(),
        "maximum_difference_relative_to_largest_value": (
            absolute_difference.max() / reference_output.abs().max()
        ).item(),
    }


layer_variant_classes = [
    PytorchSdpaSiglipEncoderLayer,
    FusedQueryKeyValueSiglipEncoderLayer,
    ChunkedMlp1024SiglipEncoderLayer,
    ChunkedMlp512SiglipEncoderLayer,
    ChunkedMlp256SiglipEncoderLayer,
    CompiledSiglipEncoderLayer,
]

# ---- correctness: every variant vs the original reference, and vs the current best ----
correctness_by_variant = {}
for layer_index, reference_name in [(0, "vision_encoder_layer_00_call_0"), (11, "vision_encoder_layer_11_call_0")]:
    layer_weights = load_siglip_layer_weights(layer_index)
    reference_record = load_module_reference(reference_name)
    layer_input = reference_record["arguments"][0]
    reference_output = reference_record["output"]
    current_best_output = None
    for layer_variant_class in layer_variant_classes:
        try:
            layer = layer_variant_class(layer_weights)
            with torch.inference_mode():
                produced_output = layer.forward(layer_input)
        except Exception as error:  # torch.compile can fail if the compiler toolchain is missing
            print(f"{layer_variant_class.variant_name} failed on layer {layer_index}: {type(error).__name__}: {error}")
            correctness_by_variant.setdefault(layer_variant_class.variant_name, {})[f"layer_{layer_index:02d}"] = None
            continue
        if current_best_output is None:
            current_best_output = produced_output
        report = describe_difference(produced_output, reference_output)
        report["bit_identical_to_current_best"] = torch.equal(produced_output, current_best_output)
        correctness_by_variant.setdefault(layer_variant_class.variant_name, {})[f"layer_{layer_index:02d}"] = report
    del reference_record, layer_input, reference_output, current_best_output
    print(f"correctness check for layer {layer_index} done")

# ---- fair interleaved timing on layer 0, 13 tiles ----
layer_weights = load_siglip_layer_weights(0)
layer_input = load_module_reference("vision_encoder_layer_00_call_0")["arguments"][0]
working_layers = {}
for layer_variant_class in layer_variant_classes:
    if correctness_by_variant[layer_variant_class.variant_name].get("layer_00") is not None:
        working_layers[layer_variant_class.variant_name] = layer_variant_class(layer_weights)

timings_by_variant = {variant_name: [] for variant_name in working_layers}
for round_index in range(number_of_timing_rounds):
    for variant_name, layer in working_layers.items():
        seconds, _ = time_layer_variant(layer, layer_input, number_of_timed_runs=1)
        timings_by_variant[variant_name].append(seconds)
    print(f"timing round {round_index + 1} of {number_of_timing_rounds} done")

current_best_median = statistics.median(timings_by_variant[PytorchSdpaSiglipEncoderLayer.variant_name])
print(f"\n{'variant':<52}{'min s':>7}{'median s':>9}{'max s':>7}{'vs best':>9}"
      f"{'rel. diff L0':>14}{'rel. diff L11':>15}{'same as best':>14}")
for variant_name, timings in timings_by_variant.items():
    median_seconds = statistics.median(timings)
    layer_reports = correctness_by_variant[variant_name]
    print(f"{variant_name:<52}{min(timings):>7.2f}{median_seconds:>9.2f}{max(timings):>7.2f}"
          f"{current_best_median / median_seconds:>8.2f}x"
          f"{layer_reports['layer_00']['maximum_difference_relative_to_largest_value']:>14.2e}"
          f"{layer_reports['layer_11']['maximum_difference_relative_to_largest_value']:>15.2e}"
          f"{str(layer_reports['layer_00']['bit_identical_to_current_best']):>14}")
    if variant_name != PytorchSdpaSiglipEncoderLayer.variant_name:
        append_to_optimization_log({
            "module": "M2_siglip_encoder_layer",
            "variant": variant_name,
            "number_of_tiles": int(layer_input.shape[0]),
            "number_of_timing_rounds": number_of_timing_rounds,
            "current_best_seconds": current_best_median,
            "optimized_seconds": median_seconds,
            "minimum_seconds": min(timings),
            "maximum_seconds": max(timings),
            "speed_up_over_current_best": current_best_median / median_seconds,
            "all_round_seconds": timings,
            "correctness": layer_reports,
        })
print("\nlogged step 03 variants to results/optimization_log.jsonl")