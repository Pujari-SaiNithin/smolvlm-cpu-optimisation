import os
import statistics
import time

import torch
import torch.nn.functional as functional
from safetensors import safe_open

number_of_threads = 4
number_of_timed_runs = 3
hidden_size = 768
number_of_attention_heads = 12
attention_head_size = 64
layer_norm_epsilon = 1e-6

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
weights_path = os.path.join(project_directory, "model_files", "model.safetensors")
module_references_directory = "/mnt/d/smolvlm_optimization_references/module_references"


def load_siglip_layer_weights(layer_index):
    weight_name_prefix = f"model.vision_model.encoder.layers.{layer_index}."
    layer_weights = {}
    with safe_open(weights_path, framework="pt") as weights_file:
        for weight_name in weights_file.keys():
            if weight_name.startswith(weight_name_prefix):
                short_weight_name = weight_name[len(weight_name_prefix):]
                layer_weights[short_weight_name] = weights_file.get_tensor(weight_name).to(torch.float32)
    return layer_weights


class HandBuiltSiglipEncoderLayer:
    def __init__(self, layer_weights):
        self.weights = layer_weights
        self.attention_scale = attention_head_size**-0.5

    def record_stage(self, stage_timings, stage_name, start_time):
        current_time = time.perf_counter()
        if stage_timings is not None:
            stage_timings[stage_name] = stage_timings.get(stage_name, 0.0) + (current_time - start_time)
        return current_time

    def layer_norm(self, hidden_states, weight_prefix):
        return functional.layer_norm(
            hidden_states,
            (hidden_size,),
            self.weights[f"{weight_prefix}.weight"],
            self.weights[f"{weight_prefix}.bias"],
            layer_norm_epsilon,
        )

    def linear(self, hidden_states, weight_prefix):
        return functional.linear(
            hidden_states,
            self.weights[f"{weight_prefix}.weight"],
            self.weights[f"{weight_prefix}.bias"],
        )

    def split_into_heads(self, projected_states):
        number_of_tiles, sequence_length, _ = projected_states.shape
        return projected_states.view(
            number_of_tiles, sequence_length, number_of_attention_heads, attention_head_size
        ).transpose(1, 2)

    def self_attention(self, hidden_states, stage_timings):
        number_of_tiles, sequence_length, _ = hidden_states.shape
        start_time = time.perf_counter()
        query_states = self.split_into_heads(self.linear(hidden_states, "self_attn.q_proj"))
        key_states = self.split_into_heads(self.linear(hidden_states, "self_attn.k_proj"))
        value_states = self.split_into_heads(self.linear(hidden_states, "self_attn.v_proj"))
        start_time = self.record_stage(stage_timings, "attention_query_key_value_projections", start_time)

        attention_scores = torch.matmul(query_states, key_states.transpose(2, 3)) * self.attention_scale
        start_time = self.record_stage(stage_timings, "attention_scores_and_scale", start_time)

        attention_probabilities = functional.softmax(
            attention_scores, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        start_time = self.record_stage(stage_timings, "attention_softmax", start_time)

        attention_output = torch.matmul(attention_probabilities, value_states)
        attention_output = attention_output.transpose(1, 2).reshape(number_of_tiles, sequence_length, hidden_size)
        start_time = self.record_stage(stage_timings, "attention_weighted_sum", start_time)

        attention_output = self.linear(attention_output, "self_attn.out_proj")
        self.record_stage(stage_timings, "attention_output_projection", start_time)
        return attention_output

    def multilayer_perceptron(self, hidden_states, stage_timings):
        start_time = time.perf_counter()
        hidden_states = self.linear(hidden_states, "mlp.fc1")
        start_time = self.record_stage(stage_timings, "mlp_fc1", start_time)
        hidden_states = functional.gelu(hidden_states, approximate="tanh")
        start_time = self.record_stage(stage_timings, "mlp_gelu", start_time)
        hidden_states = self.linear(hidden_states, "mlp.fc2")
        self.record_stage(stage_timings, "mlp_fc2", start_time)
        return hidden_states

    def forward(self, hidden_states, stage_timings=None):
        residual = hidden_states
        start_time = time.perf_counter()
        hidden_states = self.layer_norm(hidden_states, "layer_norm1")
        self.record_stage(stage_timings, "layer_norm_1", start_time)

        hidden_states = self.self_attention(hidden_states, stage_timings)

        start_time = time.perf_counter()
        hidden_states = residual + hidden_states
        self.record_stage(stage_timings, "residual_add_1", start_time)

        residual = hidden_states
        start_time = time.perf_counter()
        hidden_states = self.layer_norm(hidden_states, "layer_norm2")
        self.record_stage(stage_timings, "layer_norm_2", start_time)

        hidden_states = self.multilayer_perceptron(hidden_states, stage_timings)

        start_time = time.perf_counter()
        hidden_states = residual + hidden_states
        self.record_stage(stage_timings, "residual_add_2", start_time)
        return hidden_states


def compare_with_reference(produced_output, reference_output):
    absolute_difference = (produced_output - reference_output).abs()
    return {
        "maximum_absolute_difference": absolute_difference.max().item(),
        "mean_absolute_difference": absolute_difference.mean().item(),
        "bit_identical": torch.equal(produced_output, reference_output),
    }


# ---- Part A: correctness for layer 0 and layer 11 ----
for layer_index, reference_name in [(0, "vision_encoder_layer_00_call_0"), (11, "vision_encoder_layer_11_call_0")]:
    hand_built_layer = HandBuiltSiglipEncoderLayer(load_siglip_layer_weights(layer_index))
    reference_record = torch.load(os.path.join(module_references_directory, f"{reference_name}.pt"))
    reference_input = reference_record["arguments"][0]
    reference_output = reference_record["output"]
    with torch.inference_mode():
        produced_output = hand_built_layer.forward(reference_input)
    comparison = compare_with_reference(produced_output, reference_output)
    print(f"layer {layer_index:02d}: bit identical = {comparison['bit_identical']} | "
          f"max difference = {comparison['maximum_absolute_difference']:.3e} | "
          f"mean difference = {comparison['mean_absolute_difference']:.3e}")
    del reference_record, reference_input, reference_output, produced_output

# ---- Part B: stage-by-stage timing of layer 0 on all 13 tiles ----
hand_built_layer = HandBuiltSiglipEncoderLayer(load_siglip_layer_weights(0))
reference_input = torch.load(
    os.path.join(module_references_directory, "vision_encoder_layer_00_call_0.pt")
)["arguments"][0]

with torch.inference_mode():
    hand_built_layer.forward(reference_input)  # warm-up, not timed
    all_run_stage_timings = []
    all_run_totals = []
    for _ in range(number_of_timed_runs):
        stage_timings = {}
        start_time = time.perf_counter()
        hand_built_layer.forward(reference_input, stage_timings)
        all_run_totals.append(time.perf_counter() - start_time)
        all_run_stage_timings.append(stage_timings)

total_median_seconds = statistics.median(all_run_totals)
print(f"\nOne SigLIP layer, {reference_input.shape[0]} tiles: median {total_median_seconds:.2f} s "
      f"(baseline estimate: 51.7 s / 12 layers = {51.7 / 12:.2f} s)\n")
print(f"{'stage':<40}{'median s':>10}{'share':>9}")
for stage_name in all_run_stage_timings[0]:
    stage_median_seconds = statistics.median(run[stage_name] for run in all_run_stage_timings)
    print(f"{stage_name:<40}{stage_median_seconds:>10.3f}{100 * stage_median_seconds / total_median_seconds:>8.1f}%")