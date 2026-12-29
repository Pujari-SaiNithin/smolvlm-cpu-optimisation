import os
import time

import torch
import torch.nn.functional as functional
from safetensors import safe_open

number_of_threads = 4
decoder_hidden_size = 576
number_of_query_heads = 9
number_of_key_value_heads = 3
decoder_head_size = 64
query_heads_per_key_value_head = number_of_query_heads // number_of_key_value_heads
rms_norm_epsilon = 1e-5
memory_bandwidth_bytes_per_second = 11e9  # measured with the LM head test

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
weights_path = os.path.join(project_directory, "model_files", "model.safetensors")
module_references_directory = "/mnt/d/smolvlm_optimization_references/module_references"


def load_decoder_layer_weights(layer_index):
    weight_name_prefix = f"model.text_model.layers.{layer_index}."
    layer_weights = {}
    with safe_open(weights_path, framework="pt") as weights_file:
        for weight_name in weights_file.keys():
            if weight_name.startswith(weight_name_prefix):
                short_weight_name = weight_name[len(weight_name_prefix):]
                layer_weights[short_weight_name] = weights_file.get_tensor(weight_name).to(torch.float32)
    return layer_weights


def load_module_reference(reference_name):
    return torch.load(os.path.join(module_references_directory, f"{reference_name}.pt"))


def rotate_half(states):
    first_half = states[..., : decoder_head_size // 2]
    second_half = states[..., decoder_head_size // 2:]
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_position_embedding(states, cosine, sine):
    # states: [batch, heads, length, 64]; cosine and sine: [batch, length, 64]
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    return (states * cosine) + (rotate_half(states) * sine)


class HandBuiltDecoderLayer:
    variant_name = "original_hand_built_decoder_layer"

    def __init__(self, layer_weights):
        self.weights = layer_weights
        self.attention_scale = decoder_head_size**-0.5

    def record_stage(self, stage_timings, stage_name, start_time):
        current_time = time.perf_counter()
        if stage_timings is not None:
            stage_timings[stage_name] = stage_timings.get(stage_name, 0.0) + (current_time - start_time)
        return current_time

    def rms_norm(self, hidden_states, weight_name):
        input_dtype = hidden_states.dtype
        hidden_states_float = hidden_states.to(torch.float32)
        variance = hidden_states_float.pow(2).mean(-1, keepdim=True)
        hidden_states_float = hidden_states_float * torch.rsqrt(variance + rms_norm_epsilon)
        return self.weights[weight_name] * hidden_states_float.to(input_dtype)

    def linear(self, hidden_states, weight_name):
        return functional.linear(hidden_states, self.weights[weight_name])

    def split_into_heads(self, projected_states, number_of_heads):
        batch_size, sequence_length, _ = projected_states.shape
        return projected_states.view(batch_size, sequence_length, number_of_heads, decoder_head_size).transpose(1, 2)

    def repeat_key_value_heads(self, states):
        batch_size, number_of_heads, sequence_length, head_size = states.shape
        return states[:, :, None, :, :].expand(
            batch_size, number_of_heads, query_heads_per_key_value_head, sequence_length, head_size
        ).reshape(batch_size, number_of_heads * query_heads_per_key_value_head, sequence_length, head_size)

    def self_attention(self, hidden_states, attention_mask, cosine, sine, key_value_cache, stage_timings):
        batch_size, sequence_length, _ = hidden_states.shape
        start_time = time.perf_counter()
        query_states = self.split_into_heads(self.linear(hidden_states, "self_attn.q_proj.weight"), number_of_query_heads)
        key_states = self.split_into_heads(self.linear(hidden_states, "self_attn.k_proj.weight"), number_of_key_value_heads)
        value_states = self.split_into_heads(self.linear(hidden_states, "self_attn.v_proj.weight"), number_of_key_value_heads)
        start_time = self.record_stage(stage_timings, "attention_query_key_value_projections", start_time)

        query_states = apply_rotary_position_embedding(query_states, cosine, sine)
        key_states = apply_rotary_position_embedding(key_states, cosine, sine)
        start_time = self.record_stage(stage_timings, "rotary_position_embedding", start_time)

        if key_value_cache is not None and "key_states" in key_value_cache:
            key_states = torch.cat([key_value_cache["key_states"], key_states], dim=2)
            value_states = torch.cat([key_value_cache["value_states"], value_states], dim=2)
        if key_value_cache is not None:
            key_value_cache["key_states"] = key_states
            key_value_cache["value_states"] = value_states
        start_time = self.record_stage(stage_timings, "key_value_cache_update", start_time)

        repeated_key_states = self.repeat_key_value_heads(key_states)
        repeated_value_states = self.repeat_key_value_heads(value_states)
        attention_scores = torch.matmul(query_states, repeated_key_states.transpose(2, 3)) * self.attention_scale
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask[:, :, :, : repeated_key_states.shape[-2]]
        attention_probabilities = functional.softmax(attention_scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attention_output = torch.matmul(attention_probabilities, repeated_value_states)
        attention_output = attention_output.transpose(1, 2).contiguous().reshape(batch_size, sequence_length, -1)
        start_time = self.record_stage(stage_timings, "attention_core", start_time)

        attention_output = self.linear(attention_output, "self_attn.o_proj.weight")
        self.record_stage(stage_timings, "attention_output_projection", start_time)
        return attention_output

    def multilayer_perceptron(self, hidden_states, stage_timings):
        start_time = time.perf_counter()
        gate_states = self.linear(hidden_states, "mlp.gate_proj.weight")
        up_states = self.linear(hidden_states, "mlp.up_proj.weight")
        start_time = self.record_stage(stage_timings, "mlp_gate_and_up_projections", start_time)
        activated_states = functional.silu(gate_states) * up_states
        start_time = self.record_stage(stage_timings, "mlp_silu_and_multiply", start_time)
        output_states = self.linear(activated_states, "mlp.down_proj.weight")
        self.record_stage(stage_timings, "mlp_down_projection", start_time)
        return output_states

    def forward(self, hidden_states, attention_mask, cosine, sine, key_value_cache=None, stage_timings=None):
        residual = hidden_states
        start_time = time.perf_counter()
        hidden_states = self.rms_norm(hidden_states, "input_layernorm.weight")
        self.record_stage(stage_timings, "input_rms_norm", start_time)

        hidden_states = self.self_attention(hidden_states, attention_mask, cosine, sine, key_value_cache, stage_timings)

        start_time = time.perf_counter()
        hidden_states = residual + hidden_states
        self.record_stage(stage_timings, "residual_add_1", start_time)

        residual = hidden_states
        start_time = time.perf_counter()
        hidden_states = self.rms_norm(hidden_states, "post_attention_layernorm.weight")
        self.record_stage(stage_timings, "post_attention_rms_norm", start_time)

        hidden_states = self.multilayer_perceptron(hidden_states, stage_timings)

        start_time = time.perf_counter()
        hidden_states = residual + hidden_states
        self.record_stage(stage_timings, "residual_add_2", start_time)
        return hidden_states


def compare_with_reference(produced_output, reference_output):
    absolute_difference = (produced_output - reference_output).abs()
    return {
        "maximum_absolute_difference": absolute_difference.max().item(),
        "maximum_difference_relative_to_largest_value": (
            absolute_difference.max() / reference_output.abs().max()
        ).item(),
        "bit_identical": torch.equal(produced_output, reference_output),
    }


def unpack_decoder_reference(reference_record):
    keyword_arguments = reference_record["keyword_arguments"]
    cosine, sine = keyword_arguments["position_embeddings"]
    return {
        "hidden_states": reference_record["arguments"][0],
        "attention_mask": keyword_arguments["attention_mask"],
        "cosine": cosine,
        "sine": sine,
        "output": reference_record["output"],
    }