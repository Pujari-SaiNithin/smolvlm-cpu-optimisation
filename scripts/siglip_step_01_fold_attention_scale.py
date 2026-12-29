from siglip_layer_common import (
    HandBuiltSiglipEncoderLayer,
    append_to_optimization_log,
    attention_head_size,
    check_layer_variant_correctness,
    load_module_reference,
    load_siglip_layer_weights,
    time_layer_variant,
)


class ScaleFoldedSiglipEncoderLayer(HandBuiltSiglipEncoderLayer):
    variant_name = "step_01_fold_attention_scale_into_query_projection"

    def __init__(self, layer_weights):
        attention_scale = attention_head_size**-0.5  # 0.125, a power of two
        folded_weights = dict(layer_weights)
        folded_weights["self_attn.q_proj.weight"] = layer_weights["self_attn.q_proj.weight"] * attention_scale
        folded_weights["self_attn.q_proj.bias"] = layer_weights["self_attn.q_proj.bias"] * attention_scale
        super().__init__(folded_weights)

    def compute_attention_scores(self, query_states, key_states):
        return torch.matmul(query_states, key_states.transpose(2, 3))  # scale already inside query


import torch  # noqa: E402  (used by the method above)

# ---- correctness ----
correctness_results = check_layer_variant_correctness(ScaleFoldedSiglipEncoderLayer)
for layer_name, comparison in correctness_results.items():
    print(f"{layer_name}: bit identical = {comparison['bit_identical']} | "
          f"max difference = {comparison['maximum_absolute_difference']:.3e}")

# ---- timing: original and optimized in the same run, for a fair comparison ----
layer_weights = load_siglip_layer_weights(0)
layer_input = load_module_reference("vision_encoder_layer_00_call_0")["arguments"][0]

original_seconds, original_stages = time_layer_variant(HandBuiltSiglipEncoderLayer(layer_weights), layer_input)
optimized_seconds, optimized_stages = time_layer_variant(ScaleFoldedSiglipEncoderLayer(layer_weights), layer_input)

print(f"\noriginal layer : {original_seconds:.2f} s")
print(f"optimized layer: {optimized_seconds:.2f} s  (speed-up {original_seconds / optimized_seconds:.2f}x)")
print(f"\n{'stage':<40}{'original s':>12}{'optimized s':>13}")
for stage_name in original_stages:
    print(f"{stage_name:<40}{original_stages[stage_name]:>12.3f}{optimized_stages[stage_name]:>13.3f}")

append_to_optimization_log({
    "module": "M2_siglip_encoder_layer",
    "variant": ScaleFoldedSiglipEncoderLayer.variant_name,
    "number_of_tiles": int(layer_input.shape[0]),
    "original_seconds": original_seconds,
    "optimized_seconds": optimized_seconds,
    "speed_up": original_seconds / optimized_seconds,
    "correctness": correctness_results,
    "original_stage_seconds": original_stages,
    "optimized_stage_seconds": optimized_stages,
})
print("\nlogged to results/optimization_log.jsonl")