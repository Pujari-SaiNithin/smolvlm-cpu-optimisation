import os

import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
image_path = os.path.join(project_directory, "test_images", "statue_of_liberty.jpg")
results_directory = os.path.join(project_directory, "results")

processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()

image = Image.open(image_path).convert("RGB")
chat_messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "Can you describe this image?"},
        ],
    }
]
prompt_text = processor.apply_chat_template(chat_messages, add_generation_prompt=True)
model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")

# Only 1 new token: this runs the vision encoder + decoder prefill once, which is what we want to profile.
with torch.inference_mode():
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as profiler_result:
        model.generate(**model_inputs, max_new_tokens=1, do_sample=False)

operations_table = profiler_result.key_averages().table(
    sort_by="self_cpu_time_total", row_limit=25
)
operations_by_shape_table = profiler_result.key_averages(group_by_input_shape=True).table(
    sort_by="self_cpu_time_total", row_limit=20
)

output_path = os.path.join(results_directory, "vision_encoder_profile.txt")
with open(output_path, "w") as output_file:
    output_file.write("=== Top operations by self CPU time ===\n")
    output_file.write(operations_table)
    output_file.write("\n\n=== Top operations grouped by input shape ===\n")
    output_file.write(operations_by_shape_table)

print(operations_table)
print(f"\nFull results saved to {output_path}")