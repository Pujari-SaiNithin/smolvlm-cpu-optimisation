import time

import torch
import torch.nn.functional as functional

from decoder_layer_common import (
    HandBuiltDecoderLayer,
    apply_rotary_position_embedding,
    decoder_head_size,
    decoder_hidden_size,
    number_of_key_value_heads,
    number_of_query_heads,
    query_heads_per_key_value_head,
)

default_maximum_cache_length = 876 + 64
key_value_projection_size = number_of_key_value_heads * decoder_head_size  # 192
intermediate_size = 1536


class StaticCacheGroupedAttentionDecoderLayer(HandBuiltDecoderLayer):
    variant_name = "step_05c_static_cache_and_grouped_attention"

    def update_key_value_cache(self, key_states, value_states, key_value_cache):
        batch_size, _, new_length, _ = key_states.shape
        if "key_buffer" not in key_value_cache:
            maximum_cache_length = key_value_cache.get("maximum_length", default_maximum_cache_length)
            buffer_shape = (batch_size, number_of_key_value_heads, maximum_cache_length, decoder_head_size)
            key_value_cache["key_buffer"] = torch.empty(buffer_shape)
            key_value_cache["value_buffer"] = torch.empty(buffer_shape)
            key_value_cache["current_length"] = 0
        start_position = key_value_cache["current_length"]
        end_position = start_position + new_length
        key_value_cache["key_buffer"][:, :, start_position:end_position] = key_states
        key_value_cache["value_buffer"][:, :, start_position:end_position] = value_states
        key_value_cache["current_length"] = end_position
        return (key_value_cache["key_buffer"][:, :, :end_position],
                key_value_cache["value_buffer"][:, :, :end_position])

    def attention_core(self, query_states, key_states, value_states, attention_mask):
        batch_size, _, query_length, _ = query_states.shape
        key_length = key_states.shape[2]
        grouped_query_states = query_states.reshape(
            batch_size, number_of_key_value_heads, query_heads_per_key_value_head * query_length, decoder_head_size
        )
        attention_scores = torch.matmul(grouped_query_states, key_states.transpose(2, 3)) * self.attention_scale
        attention_scores = attention_scores.view(batch_size, number_of_query_heads, query_length, key_length)
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask[:, :, :, :key_length]
        attention_probabilities = functional.softmax(attention_scores, dim=-1, dtype=torch.float32)
        grouped_probabilities = attention_probabilities.view(
            batch_size, number_of_key_value_heads, query_heads_per_key_value_head * query_length, key_length
        )
        attention_output = torch.matmul(grouped_probabilities, value_states)
        return attention_output.view(batch_size, number_of_query_heads, query_length, decoder_head_size)

    def project_query_key_value(self, hidden_states):
        query_states = self.linear(hidden_states, "self_attn.q_proj.weight")
        key_states = self.linear(hidden_states, "self_attn.k_proj.weight")
        value_states = self.linear(hidden_states, "self_attn.v_proj.weight")
        return query_states, key_states, value_states

    def self_attention(self, hidden_states, attention_mask, cosine, sine, key_value_cache, stage_timings):
        batch_size, sequence_length, _ = hidden_states.shape
        start_time = time.perf_counter()
        query_states, key_states, value_states = self.project_query_key_value(hidden_states)
        query_states = self.split_into_heads(query_states, number_of_query_heads)
        key_states = self.split_into_heads(key_states, number_of_key_value_heads)
        value_states = self.split_into_heads(value_states, number_of_key_value_heads)
        start_time = self.record_stage(stage_timings, "attention_query_key_value_projections", start_time)

        query_states = apply_rotary_position_embedding(query_states, cosine, sine)
        key_states = apply_rotary_position_embedding(key_states, cosine, sine)
        start_time = self.record_stage(stage_timings, "rotary_position_embedding", start_time)

        key_states, value_states = self.update_key_value_cache(key_states, value_states, key_value_cache)
        start_time = self.record_stage(stage_timings, "key_value_cache_update", start_time)

        attention_output = self.attention_core(query_states, key_states, value_states, attention_mask)
        attention_output = attention_output.transpose(1, 2).contiguous().reshape(batch_size, sequence_length, -1)
        start_time = self.record_stage(stage_timings, "attention_core", start_time)

        attention_output = self.linear(attention_output, "self_attn.o_proj.weight")
        self.record_stage(stage_timings, "attention_output_projection", start_time)
        return attention_output


class FusedProjectionsDecoderLayer(StaticCacheGroupedAttentionDecoderLayer):
    variant_name = "step_06_fused_qkv_and_gate_up_projections"

    def __init__(self, layer_weights):
        super().__init__(dict(layer_weights))
        self.weights["self_attn.qkv_proj.weight"] = torch.cat(
            [self.weights["self_attn.q_proj.weight"],
             self.weights["self_attn.k_proj.weight"],
             self.weights["self_attn.v_proj.weight"]], dim=0
        ).contiguous()  # [960, 576]
        self.weights["mlp.gate_up_proj.weight"] = torch.cat(
            [self.weights["mlp.gate_proj.weight"],
             self.weights["mlp.up_proj.weight"]], dim=0
        ).contiguous()  # [3072, 576]

    def project_query_key_value(self, hidden_states):
        projected_states = self.linear(hidden_states, "self_attn.qkv_proj.weight")
        query_states = projected_states[..., :decoder_hidden_size]
        key_states = projected_states[..., decoder_hidden_size:decoder_hidden_size + key_value_projection_size]
        value_states = projected_states[..., decoder_hidden_size + key_value_projection_size:]
        return query_states, key_states, value_states

    def multilayer_perceptron(self, hidden_states, stage_timings):
        start_time = time.perf_counter()
        gate_up_states = self.linear(hidden_states, "mlp.gate_up_proj.weight")
        gate_states, up_states = gate_up_states.split(intermediate_size, dim=-1)
        start_time = self.record_stage(stage_timings, "mlp_gate_and_up_projections", start_time)
        activated_states = functional.silu(gate_states) * up_states
        start_time = self.record_stage(stage_timings, "mlp_silu_and_multiply", start_time)
        output_states = self.linear(activated_states, "mlp.down_proj.weight")
        self.record_stage(stage_timings, "mlp_down_projection", start_time)
        return output_states

from bfloat16_kernel import bfloat16_weight_matrix_vector_product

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


class OptimizedDecoderLayerModule(torch.nn.Module):
    """Drop-in replacement for one decoder layer inside the Hugging Face model (batch size 1)."""

    reserved_new_tokens = 512

    def __init__(self, original_layer, optimized_layer_class):
        super().__init__()
        layer_weights = {
            parameter_name: parameter.detach()
            for parameter_name, parameter in original_layer.named_parameters()
        }
        self.optimized_layer = optimized_layer_class(layer_weights)
        self.original_layer = original_layer
        self.key_value_cache = {}
        self.fallback_call_count = 0

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=None, cache_position=None, position_embeddings=None, **keyword_arguments):
        if hidden_states.shape[0] != 1 or position_embeddings is None:
            self.fallback_call_count += 1
            return self.original_layer(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, use_cache=use_cache, cache_position=cache_position,
                position_embeddings=position_embeddings, **keyword_arguments,
            )
        cosine, sine = position_embeddings
        sequence_length = hidden_states.shape[1]
        if sequence_length > 1 or "key_buffer" not in self.key_value_cache:
            # prefill of a new prompt: start a fresh static cache, use the causal mask
            self.key_value_cache = {"maximum_length": sequence_length + self.reserved_new_tokens}
            layer_attention_mask = attention_mask
        else:
            # decode: the one new token may see every cached token, so no mask is needed
            layer_attention_mask = None
        return self.optimized_layer.forward(hidden_states, layer_attention_mask, cosine, sine, self.key_value_cache)

class MemoryLeanKernelDecoderLayer(BfloatKernelDecoderLayer):
    """Keeps only BF16 copies of the 4 big weights; prefill converts them to FP32 on the fly (exact)."""

    variant_name = "step_09_bfloat16_only_weights_and_causal_sdpa_prefill"

    def __init__(self, layer_weights):
        super().__init__(layer_weights)
        kept_small_weight_names = ["input_layernorm.weight", "post_attention_layernorm.weight"]
        self.weights = {weight_name: self.weights[weight_name].clone() for weight_name in kept_small_weight_names}

    def linear(self, hidden_states, weight_name):
        bfloat16_weight = self.bfloat16_weights[weight_name]
        if hidden_states.shape[-2] == 1:  # one token: decode with the C++ kernel
            return bfloat16_weight_matrix_vector_product(hidden_states, bfloat16_weight)
        return functional.linear(hidden_states, bfloat16_weight.float())  # prefill: exact BF16 → FP32

    def attention_core(self, query_states, key_states, value_states, attention_mask):
        if query_states.shape[2] == 1:  # decode: grouped attention, no mask needed
            return super().attention_core(query_states, key_states, value_states, attention_mask)
        # prefill of a fresh prompt: causal SDPA, 3 key/value heads shared by 9 query heads
        return functional.scaled_dot_product_attention(
            query_states, key_states, value_states,
            is_causal=True, scale=self.attention_scale, enable_gqa=True,
        )


class LeanOptimizedDecoderLayerModule(torch.nn.Module):
    """Like OptimizedDecoderLayerModule, but does not keep the original layer, so its FP32 weights are freed."""

    reserved_new_tokens = 512

    def __init__(self, original_layer, optimized_layer_class):
        super().__init__()
        layer_weights = {
            parameter_name: parameter.detach()
            for parameter_name, parameter in original_layer.named_parameters()
        }
        self.optimized_layer = optimized_layer_class(layer_weights)
        self.key_value_cache = {}

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=None, cache_position=None, position_embeddings=None, **keyword_arguments):
        if hidden_states.shape[0] != 1 or position_embeddings is None:
            raise RuntimeError("LeanOptimizedDecoderLayerModule supports batch size 1 with position embeddings only")
        cosine, sine = position_embeddings
        sequence_length = hidden_states.shape[1]
        if sequence_length > 1 or "key_buffer" not in self.key_value_cache:
            self.key_value_cache = {"maximum_length": sequence_length + self.reserved_new_tokens}
        return self.optimized_layer.forward(hidden_states, None, cosine, sine, self.key_value_cache)