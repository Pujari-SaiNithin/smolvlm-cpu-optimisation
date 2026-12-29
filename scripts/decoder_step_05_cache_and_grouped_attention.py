import statistics
import time

import torch
import torch.nn.functional as functional

from decoder_layer_common import (
    HandBuiltDecoderLayer,
    apply_rotary_position_embedding,
    compare_with_reference,
    decoder_head_size,
    load_decoder_layer_weights,
    load_module_reference,
    number_of_key_value_heads,
    number_of_query_heads,
    query_heads_per_key_value_head,
    unpack_decoder_reference,
)
from siglip_layer_common import append_to_optimization_log

maximum_cache_length = 876 + 64
prefill_length = 876
number_of_decode_iterations = 300
number_of_timing_rounds = 3


class ConfigurableDecodeDecoderLayer(HandBuiltDecoderLayer):
    variant_name = "original_hand_built_decoder_layer"
    use_static_cache = False
    use_grouped_attention = False

    def update_key_value_cache(self, key_states, value_states, key_value_cache):
        if not self.use_static_cache:
            if "key_states" in key_value_cache:
                key_states = torch.cat([key_value_cache["key_states"], key_states], dim=2)
                value_states = torch.cat([key_value_cache["value_states"], value_states], dim=2)
            key_value_cache["key_states"] = key_states
            key_value_cache["value_states"] = value_states
            return key_states, value_states

        batch_size, _, new_length, _ = key_states.shape
        if "key_buffer" not in key_value_cache:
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
        if not self.use_grouped_attention:
            repeated_key_states = self.repeat_key_value_heads(key_states)
            repeated_value_states = self.repeat_key_value_heads(value_states)
            attention_scores = torch.matmul(query_states, repeated_key_states.transpose(2, 3)) * self.attention_scale
            if attention_mask is not None:
                attention_scores = attention_scores + attention_mask[:, :, :, :key_length]
            attention_probabilities = functional.softmax(attention_scores, dim=-1, dtype=torch.float32)
            return torch.matmul(attention_probabilities, repeated_value_states)

        # grouped: [1, 9, length, 64] → [1, 3, 3 × length, 64], one K/V head per group, no copies of K/V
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

        key_states, value_states = self.update_key_value_cache(key_states, value_states, key_value_cache)
        start_time = self.record_stage(stage_timings, "key_value_cache_update", start_time)

        attention_output = self.attention_core(query_states, key_states, value_states, attention_mask)
        attention_output = attention_output.transpose(1, 2).contiguous().reshape(batch_size, sequence_length, -1)
        start_time = self.record_stage(stage_timings, "attention_core", start_time)

        attention_output = self.linear(attention_output, "self_attn.o_proj.weight")
        self.record_stage(stage_timings, "attention_output_projection", start_time)
        return attention_output


class StaticCacheDecoderLayer(ConfigurableDecodeDecoderLayer):
    variant_name = "step_05a_static_key_value_cache"
    use_static_cache = True


class GroupedAttentionDecoderLayer(ConfigurableDecodeDecoderLayer):
    variant_name = "step_05b_grouped_query_attention_without_repeat"
    use_grouped_attention = True


class StaticCacheGroupedAttentionDecoderLayer(ConfigurableDecodeDecoderLayer):
    variant_name = "step_05c_static_cache_and_grouped_attention"
    use_static_cache = True
    use_grouped_attention = True


layer_variant_classes = [
    ConfigurableDecodeDecoderLayer,
    StaticCacheDecoderLayer,
    GroupedAttentionDecoderLayer,
    StaticCacheGroupedAttentionDecoderLayer,
]

# ---- correctness: prefill + decode, layers 0 and 29 ----
correctness_by_variant = {}
for layer_index, reference_prefix in [(0, "decoder_layer_00"), (29, "decoder_layer_29")]:
    layer_weights = load_decoder_layer_weights(layer_index)
    prefill_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_0"))
    decode_reference = unpack_decoder_reference(load_module_reference(f"{reference_prefix}_call_1"))
    for layer_variant_class in layer_variant_classes:
        layer = layer_variant_class(layer_weights)
        key_value_cache = {}
        with torch.inference_mode():
            prefill_output = layer.forward(
                prefill_reference["hidden_states"], prefill_reference["attention_mask"],
                prefill_reference["cosine"], prefill_reference["sine"], key_value_cache,
            )
            decode_output = layer.forward(
                decode_reference["hidden_states"], decode_reference["attention_mask"],
                decode_reference["cosine"], decode_reference["sine"], key_value_cache,
            )
        variant_report = correctness_by_variant.setdefault(layer_variant_class.variant_name, {})
        variant_report[f"layer_{layer_index:02d}_prefill"] = compare_with_reference(prefill_output, prefill_reference["output"])
        variant_report[f"layer_{layer_index:02d}_decode"] = compare_with_reference(decode_output, decode_reference["output"])
    print(f"correctness check for layer {layer_index} done")

# ---- decode timing, layer 0, interleaved rounds ----
layer_weights = load_decoder_layer_weights(0)
prefill_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_0"))
decode_reference = unpack_decoder_reference(load_module_reference("decoder_layer_00_call_1"))

prepared_variants = {}
for layer_variant_class in layer_variant_classes:
    layer = layer_variant_class(layer_weights)
    prefill_cache = {}
    with torch.inference_mode():
        layer.forward(
            prefill_reference["hidden_states"], prefill_reference["attention_mask"],
            prefill_reference["cosine"], prefill_reference["sine"], prefill_cache,
        )
    prepared_variants[layer_variant_class.variant_name] = (layer, prefill_cache)


def make_iteration_cache(layer, prefill_cache):
    if layer.use_static_cache:
        prefill_cache["current_length"] = prefill_length  # reuse the buffer, overwrite row 876 each step
        return prefill_cache
    return {"key_states": prefill_cache["key_states"], "value_states": prefill_cache["value_states"]}


def time_decode_steps(layer, prefill_cache):
    step_seconds = []
    stage_totals = {}
    with torch.inference_mode():
        for iteration_index in range(number_of_decode_iterations + 20):
            iteration_cache = make_iteration_cache(layer, prefill_cache)
            stage_timings = {}
            start_time = time.perf_counter()
            layer.forward(
                decode_reference["hidden_states"], decode_reference["attention_mask"],
                decode_reference["cosine"], decode_reference["sine"], iteration_cache, stage_timings,
            )
            elapsed_seconds = time.perf_counter() - start_time
            if iteration_index >= 20:
                step_seconds.append(elapsed_seconds)
                for stage_name, stage_seconds in stage_timings.items():
                    stage_totals[stage_name] = stage_totals.get(stage_name, 0.0) + stage_seconds
    stage_means_milliseconds = {
        stage_name: 1000 * total_seconds / number_of_decode_iterations for stage_name, total_seconds in stage_totals.items()
    }
    return 1000 * statistics.median(step_seconds), 1000 * statistics.mean(step_seconds), stage_means_milliseconds


round_results = {variant_name: [] for variant_name in prepared_variants}
for round_index in range(number_of_timing_rounds):
    for variant_name, (layer, prefill_cache) in prepared_variants.items():
        round_results[variant_name].append(time_decode_steps(layer, prefill_cache))
    print(f"timing round {round_index + 1} of {number_of_timing_rounds} done")

original_median_milliseconds = statistics.median(
    result[0] for result in round_results[ConfigurableDecodeDecoderLayer.variant_name]
)
print(f"\n{'variant':<50}{'median ms':>10}{'×30 ms':>9}{'mean ms':>9}{'speed-up':>10}"
      f"{'cache ms':>10}{'attn ms':>9}{'bit-identical (P0 D0 P29 D29)':>32}")
for variant_name, results in round_results.items():
    median_milliseconds = statistics.median(result[0] for result in results)
    mean_milliseconds = statistics.median(result[1] for result in results)
    cache_milliseconds = statistics.median(result[2]["key_value_cache_update"] for result in results)
    attention_milliseconds = statistics.median(result[2]["attention_core"] for result in results)
    variant_report = correctness_by_variant[variant_name]
    bit_identical_flags = " ".join(
        "Y" if variant_report[check_name]["bit_identical"] else "N"
        for check_name in ["layer_00_prefill", "layer_00_decode", "layer_29_prefill", "layer_29_decode"]
    )
    print(f"{variant_name:<50}{median_milliseconds:>10.3f}{30 * median_milliseconds:>9.1f}{mean_milliseconds:>9.3f}"
          f"{original_median_milliseconds / median_milliseconds:>9.2f}x{cache_milliseconds:>10.3f}"
          f"{attention_milliseconds:>9.3f}{bit_identical_flags:>32}")
    if variant_name != ConfigurableDecodeDecoderLayer.variant_name:
        append_to_optimization_log({
            "module": "M5b_decoder_layer_decode_step",
            "variant": variant_name,
            "cache_length": prefill_length,
            "original_median_milliseconds": original_median_milliseconds,
            "optimized_median_milliseconds": median_milliseconds,
            "optimized_mean_milliseconds": mean_milliseconds,
            "speed_up": original_median_milliseconds / median_milliseconds,
            "correctness": variant_report,
        })

print("\nlargest relative difference per variant (any layer/mode):")
for variant_name, variant_report in correctness_by_variant.items():
    largest_relative_difference = max(
        check_report["maximum_difference_relative_to_largest_value"] for check_report in variant_report.values()
    )
    print(f"  {variant_name:<50}{largest_relative_difference:.2e}")
print("\nlogged step 05 variants to results/optimization_log.jsonl")