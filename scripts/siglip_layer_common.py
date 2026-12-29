import json
import os
import statistics
import time

import torch
import torch.nn.functional as functional
from safetensors import safe_open

number_of_threads = 4
hidden_size = 768
number_of_attention_heads = 12
attention_head_size = 64
layer_norm_epsilon = 1e-6

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
weights_path = os.path.join(project_directory, "model_files", "model.safetensors")
module_references_directory = "/mnt/d/smolvlm_optimization_references/module_references"
optimization_log_path = os.path.join(project_directory, "results", "optimization_log.jsonl")


def load_siglip_layer_weights(layer_index):
    weight_name_prefix = f"model.vision_model.encoder.layers.{layer_index}."
    layer_weights = {}
    with safe_open(weights_path, framework="pt") as weights_file:
        for weight_name in weights_file.keys():
            if weight_name.startswith(weight_name_prefix):
                short_weight_name = weight_name[len(weight_name_prefix):]
                layer_weights[short_weight_name] = weights_file.get_tensor(weight_name).to(torch.float32)
    return layer_weights


def load_module_reference(reference_name):
    return torch.load(os.path.join(module_references_directory, f"{reference_name}.pt"))


class HandBuiltSiglipEncoderLayer:
    variant_name = "original_hand_built"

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

    def compute_attention_scores(self, query_states, key_states):
        return torch.matmul(query_states, key_states.transpose(2, 3)) * self.attention_scale

    def self_attention(self, hidden_states, stage_timings):
        number_of_tiles, sequence_length, _ = hidden_states.shape
        start_time = time.perf_counter()
        query_states = self.split_into_heads(self.linear(hidden_states, "self_attn.q_proj"))
        key_states = self.split_into_heads(self.linear(hidden_states, "self_attn.k_proj"))
        value_states = self.split_into_heads(self.linear(hidden_states, "self_attn.v_proj"))
        start_time = self.record_stage(stage_timings, "attention_query_key_value_projections", start_time)

        attention_scores = self.compute_attention_scores(query_states, key_states)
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


def check_layer_variant_correctness(layer_variant_class):
    results = {}
    for layer_index, reference_name in [(0, "vision_encoder_layer_00_call_0"),
                                        (11, "vision_encoder_layer_11_call_0")]:
        layer = layer_variant_class(load_siglip_layer_weights(layer_index))
        reference_record = load_module_reference(reference_name)
        with torch.inference_mode():
            produced_output = layer.forward(reference_record["arguments"][0])
        results[f"layer_{layer_index:02d}"] = compare_with_reference(produced_output, reference_record["output"])
        del reference_record, produced_output
    return results


def time_layer_variant(layer, layer_input, number_of_timed_runs=3):
    with torch.inference_mode():
        layer.forward(layer_input)  # warm-up, not timed
        run_totals = []
        run_stage_timings = []
        for _ in range(number_of_timed_runs):
            stage_timings = {}
            start_time = time.perf_counter()
            layer.forward(layer_input, stage_timings)
            run_totals.append(time.perf_counter() - start_time)
            run_stage_timings.append(stage_timings)
    stage_medians = {
        stage_name: statistics.median(run[stage_name] for run in run_stage_timings)
        for stage_name in run_stage_timings[0]
    }
    return statistics.median(run_totals), stage_medians


def append_to_optimization_log(log_entry):
    log_entry["logged_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(optimization_log_path, "a") as log_file:
        log_file.write(json.dumps(log_entry) + "\n")