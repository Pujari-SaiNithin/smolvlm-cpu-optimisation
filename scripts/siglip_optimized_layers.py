import torch
import torch.nn.functional as functional

from siglip_layer_common import (
    HandBuiltSiglipEncoderLayer,
    attention_head_size,
    hidden_size,
    layer_norm_epsilon,
    number_of_attention_heads,
)


class ScaleFoldedSiglipEncoderLayer(HandBuiltSiglipEncoderLayer):
    variant_name = "step_01_fold_attention_scale"

    def __init__(self, layer_weights):
        attention_scale = attention_head_size**-0.5
        folded_weights = dict(layer_weights)
        folded_weights["self_attn.q_proj.weight"] = layer_weights["self_attn.q_proj.weight"] * attention_scale
        folded_weights["self_attn.q_proj.bias"] = layer_weights["self_attn.q_proj.bias"] * attention_scale
        super().__init__(folded_weights)

    def compute_attention_scores(self, query_states, key_states):
        return torch.matmul(query_states, key_states.transpose(2, 3))


class PytorchSdpaSiglipEncoderLayer(ScaleFoldedSiglipEncoderLayer):
    variant_name = "step_02b_pytorch_sdpa_attention"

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
        projected_states = self.linear(hidden_states, "self_attn.qkv_proj")
        projected_states = projected_states.view(
            number_of_tiles, sequence_length, 3, number_of_attention_heads, attention_head_size
        ).permute(2, 0, 3, 1, 4)
        attention_output = functional.scaled_dot_product_attention(
            projected_states[0], projected_states[1], projected_states[2], scale=1.0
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


# ---------- one plain function for the whole layer: compiled once, shared by all 12 layers ----------
def siglip_layer_function(
    hidden_states,
    layer_norm_1_weight, layer_norm_1_bias,
    query_key_value_weight, query_key_value_bias,
    output_projection_weight, output_projection_bias,
    layer_norm_2_weight, layer_norm_2_bias,
    fully_connected_1_weight, fully_connected_1_bias,
    fully_connected_2_weight, fully_connected_2_bias,
    tokens_per_chunk,
):
    number_of_tiles, sequence_length, _ = hidden_states.shape
    residual = hidden_states
    normalized_states = functional.layer_norm(
        hidden_states, (hidden_size,), layer_norm_1_weight, layer_norm_1_bias, layer_norm_epsilon
    )
    projected_states = functional.linear(normalized_states, query_key_value_weight, query_key_value_bias)
    projected_states = projected_states.view(
        number_of_tiles, sequence_length, 3, number_of_attention_heads, attention_head_size
    ).permute(2, 0, 3, 1, 4)
    attention_output = functional.scaled_dot_product_attention(
        projected_states[0], projected_states[1], projected_states[2], scale=1.0
    )
    attention_output = attention_output.transpose(1, 2).reshape(number_of_tiles, sequence_length, hidden_size)
    hidden_states = residual + functional.linear(attention_output, output_projection_weight, output_projection_bias)

    residual = hidden_states
    normalized_states = functional.layer_norm(
        hidden_states, (hidden_size,), layer_norm_2_weight, layer_norm_2_bias, layer_norm_epsilon
    )
    if tokens_per_chunk == 0:
        intermediate_states = functional.linear(normalized_states, fully_connected_1_weight, fully_connected_1_bias)
        intermediate_states = functional.gelu(intermediate_states, approximate="tanh")
        multilayer_perceptron_output = functional.linear(
            intermediate_states, fully_connected_2_weight, fully_connected_2_bias
        )
    else:
        flattened_states = normalized_states.reshape(-1, hidden_size)
        chunk_outputs = []
        for chunk_start in range(0, flattened_states.shape[0], tokens_per_chunk):
            chunk_states = flattened_states[chunk_start:chunk_start + tokens_per_chunk]
            intermediate_states = functional.linear(chunk_states, fully_connected_1_weight, fully_connected_1_bias)
            intermediate_states = functional.gelu(intermediate_states, approximate="tanh")
            chunk_outputs.append(
                functional.linear(intermediate_states, fully_connected_2_weight, fully_connected_2_bias)
            )
        multilayer_perceptron_output = torch.cat(chunk_outputs, dim=0).view_as(normalized_states)
    return residual + multilayer_perceptron_output


shared_compiled_siglip_layer_function = torch.compile(siglip_layer_function, dynamic=False)

shared_function_weight_names = [
    "layer_norm1.weight", "layer_norm1.bias",
    "self_attn.qkv_proj.weight", "self_attn.qkv_proj.bias",
    "self_attn.out_proj.weight", "self_attn.out_proj.bias",
    "layer_norm2.weight", "layer_norm2.bias",
    "mlp.fc1.weight", "mlp.fc1.bias",
    "mlp.fc2.weight", "mlp.fc2.bias",
]


class SharedCompiledSiglipEncoderLayer:
    variant_name = "step_04a_shared_compiled_layer_function"
    tokens_per_chunk = 0

    def __init__(self, layer_weights):
        prepared_weights = FusedQueryKeyValueSiglipEncoderLayer(layer_weights).weights  # scale folded + fused QKV
        self.weight_arguments = tuple(prepared_weights[weight_name] for weight_name in shared_function_weight_names)

    def forward(self, hidden_states, stage_timings=None):
        return shared_compiled_siglip_layer_function(hidden_states, *self.weight_arguments, self.tokens_per_chunk)


class SharedCompiledChunkedSiglipEncoderLayer(SharedCompiledSiglipEncoderLayer):
    variant_name = "step_04b_shared_compiled_layer_function_mlp_chunks_of_1024_tokens"
    tokens_per_chunk = 1024


class OptimizedVisionEncoderLayerModule(torch.nn.Module):
    """Drop-in replacement for one vision encoder layer inside the Hugging Face model."""

    def __init__(self, original_layer, optimized_layer_class):
        super().__init__()
        layer_weights = {
            parameter_name: parameter.detach()
            for parameter_name, parameter in original_layer.named_parameters()
        }
        self.optimized_layer = optimized_layer_class(layer_weights)
        self.original_layer = original_layer
        self.fallback_call_count = 0

    def forward(self, hidden_states, attention_mask=None, *arguments, **keyword_arguments):
        if attention_mask is not None:
            self.fallback_call_count += 1
            return self.original_layer(hidden_states, attention_mask, *arguments, **keyword_arguments)
        return self.optimized_layer.forward(hidden_states)