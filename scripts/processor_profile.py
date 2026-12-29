import cProfile
import io
import json
import os
import pstats
import time

from PIL import Image
from transformers import AutoProcessor

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
test_images_directory = os.path.join(project_directory, "test_images")
test_set_path = os.path.join(project_directory, "test_set.json")
results_directory = os.path.join(project_directory, "results")

processor = AutoProcessor.from_pretrained(model_directory)
with open(test_set_path) as test_set_file:
    test_cases = {test_case["case_name"]: test_case for test_case in json.load(test_set_file)}
test_case = test_cases["photo_landscape"]

image = Image.open(os.path.join(test_images_directory, test_case["image_file"])).convert("RGB")
chat_messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": test_case["question"]},
        ],
    }
]
prompt_text = processor.apply_chat_template(chat_messages, add_generation_prompt=True)

processor(text=prompt_text, images=[image], return_tensors="pt")  # warm-up

processor_timings = []
for _ in range(3):
    start_time = time.perf_counter()
    processor(text=prompt_text, images=[image], return_tensors="pt")
    processor_timings.append(time.perf_counter() - start_time)
print(f"processor timings (s): {[round(value, 3) for value in processor_timings]}")
print(f"image processor class: {type(processor.image_processor).__name__}\n")

profiler = cProfile.Profile()
profiler.enable()
processor(text=prompt_text, images=[image], return_tensors="pt")
profiler.disable()

profile_text_stream = io.StringIO()
profile_statistics = pstats.Stats(profiler, stream=profile_text_stream).sort_stats("cumulative")
profile_statistics.print_stats(30)
profile_text = profile_text_stream.getvalue()
print(profile_text)

output_path = os.path.join(results_directory, "processor_profile.txt")
with open(output_path, "w") as output_file:
    output_file.write(profile_text)
print(f"saved to {output_path}")