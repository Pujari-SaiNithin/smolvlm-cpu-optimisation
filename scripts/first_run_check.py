import os
import resource
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
maximum_new_tokens = 50

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
image_path = os.path.join(project_directory, "test_images", "statue_of_liberty.jpg")

processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()

image = Image.open(image_path).convert("RGB")
print("original image size (width x height):", image.size)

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

image_token_count = int((model_inputs["input_ids"] == model.config.image_token_id).sum())
print("pixel_values shape:", tuple(model_inputs["pixel_values"].shape))
print("input_ids length:", model_inputs["input_ids"].shape[1])
print("image token count:", image_token_count)
print("number of tiles:", image_token_count // 64)

with torch.inference_mode():
    start_time = time.perf_counter()
    generated_token_ids = model.generate(
        **model_inputs,
        max_new_tokens=maximum_new_tokens,
        do_sample=False,
    )
    elapsed_seconds = time.perf_counter() - start_time

prompt_length = model_inputs["input_ids"].shape[1]
new_token_ids = generated_token_ids[0, prompt_length:]
answer_text = processor.decode(new_token_ids, skip_special_tokens=True)

peak_memory_megabytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print("answer:", answer_text)
print(f"generated {len(new_token_ids)} tokens in {elapsed_seconds:.1f} seconds")
print(f"peak memory: {peak_memory_megabytes:.0f} MB")