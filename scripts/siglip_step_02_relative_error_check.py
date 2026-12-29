import statistics
import time

import torch
import torch.nn.functional as functional

from siglip_layer_common import (
    HandBuiltSiglipEncoderLayer,
    attention_head_size,
    hidden_size,
    load_module_reference,
    load_siglip_layer_weights,
    time_layer_variant,
)


class ScaleFoldedSiglipEncoderLayer(HandBuiltSiglipEncoderLayer):
    def __init__(self, layer_weights):
        attention_scale = attention_head_size**-0.5
        folded_weights = dict(layer_weights)
        folded_weights["self_attn.q_proj.weight"] = layer_weights["self_attn.q_proj.weight"] * attention_scale
        folded_weights["self_attn.q_proj.bias"] = layer_weights["self_attn.q_proj.bias"] * attention_scale
        super().__init__(folded_weights)

    def compute_attention_scores(self, query_states, key_states):
        return torch.matmul(query_states, key_states.transpose(2, 3))


class PytorchSdpaSiglipEncoderLayer(ScaleFoldedSiglipEncoderLayer):
    def self_attention(self, hidden_states, stage_timings):
        number_of_tiles, sequence_length, _ = hidden_states.shape
        query_states = self.split_into_heads(self.linear(hidden_states, "self_attn.q_proj"))
        key_states = self.split_into_heads(self.linear(hidden_states, "self_attn.k_proj"))
        value_states = self.split_into_heads(self.linear(hidden_states, "self_attn.v_proj"))
        attention_output = functional.scaled_dot_product_attention(
            query_states, key_states, value_states, scale=1.0
        )
        attention_output = attention_output.transpose(1, 2).reshape(number_of_tiles, sequence_length, hidden_size)
        return self.linear(attention_output, "self_attn.out_proj")


def describe_difference(produced_output, reference_output):
    absolute_difference = (produced_output - reference_output).abs()
    position_of_maximum = torch.argmax(absolute_difference)
    relative_l2_error = (
        torch.linalg.vector_norm(produced_output - reference_output)
        / torch.linalg.vector_norm(reference_output)
    ).item()
    return {
        "maximum_absolute_difference": absolute_difference.max().item(),
        "reference_value_at_maximum_difference": reference_output.flatten()[position_of_maximum].item(),
        "largest_absolute_reference_value": reference_output.abs().max().item(),
        "maximum_difference_relative_to_largest_value": (
            absolute_difference.max() / reference_output.abs().max()
        ).item(),
        "relative_l2_error": relative_l2_error,
    }


for layer_index, reference_name in [(0, "vision_encoder_layer_00_call_0"), (11, "vision_encoder_layer_11_call_0")]:
    layer_weights = load_siglip_layer_weights(layer_index)
    reference_record = load_module_reference(reference_name)
    layer_input = reference_record["arguments"][0]
    reference_output = reference_record["output"]
    with torch.inference_mode():
        sdpa_output = PytorchSdpaSiglipEncoderLayer(layer_weights).forward(layer_input)
    difference_report = describe_difference(sdpa_output, reference_output)
    print(f"layer {layer_index:02d} (SDPA vs original):")
    for report_name, report_value in difference_report.items():
        print(f"  {report_name:<46}{report_value:.3e}")
    del reference_record, layer_input, reference_output, sdpa_output

# ---- fair interleaved timing: step 01 and SDPA alternate A, B, A, B, A, B ----
layer_weights = load_siglip_layer_weights(0)
layer_input = load_module_reference("vision_encoder_layer_00_call_0")["arguments"][0]
step_01_layer = ScaleFoldedSiglipEncoderLayer(layer_weights)
sdpa_layer = PytorchSdpaSiglipEncoderLayer(layer_weights)

step_01_timings = []
sdpa_timings = []
for _ in range(3):
    step_01_seconds, _ = time_layer_variant(step_01_layer, layer_input, number_of_timed_runs=1)
    step_01_timings.append(step_01_seconds)
    sdpa_seconds, _ = time_layer_variant(sdpa_layer, layer_input, number_of_timed_runs=1)
    sdpa_timings.append(sdpa_seconds)

step_01_median = statistics.median(step_01_timings)
sdpa_median = statistics.median(sdpa_timings)
print(f"\ninterleaved timing, one layer, 13 tiles:")
print(f"  step 01 runs: {[round(value, 2) for value in step_01_timings]} → median {step_01_median:.2f} s")
print(f"  SDPA runs   : {[round(value, 2) for value in sdpa_timings]} → median {sdpa_median:.2f} s")
print(f"  fair speed-up of SDPA over step 01: {step_01_median / sdpa_median:.2f}x")