import os

from safetensors import safe_open

project_directory = os.path.expanduser("~/smolvlm_optimization")
weights_path = os.path.join(project_directory, "model_files", "model.safetensors")

name_patterns_to_show = [
    "encoder.layers.0.",
    "text_model.layers.0.",
    "embeddings",
    "post_layernorm",
    "connector",
    "text_model.norm",
    "lm_head",
]

with safe_open(weights_path, framework="pt") as weights_file:
    all_weight_names = sorted(weights_file.keys())
    print(f"total tensors in file: {len(all_weight_names)}\n")
    for weight_name in all_weight_names:
        if any(name_pattern in weight_name for name_pattern in name_patterns_to_show):
            weight_tensor = weights_file.get_tensor(weight_name)
            shape_text = str(tuple(weight_tensor.shape))
            dtype_text = str(weight_tensor.dtype).replace("torch.", "")
            print(f"{weight_name:<75}{shape_text:<18}{dtype_text}")