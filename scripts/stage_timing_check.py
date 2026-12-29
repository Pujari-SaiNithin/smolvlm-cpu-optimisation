import os
import resource
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
maximum_new_tokens = 50

torch.set_num_threads(number_of_threads)


def measure_matrix_multiplication_speed(matrix_size=2048, repetitions=10):
    left_matrix = torch.randn(matrix_size, matrix_size)
    right_matrix = torch.randn(matrix_size, matrix_size)
    torch.matmul(left_matrix, right_matrix)  # warm-up run, not timed
    start_time = time.perf_counter()
    for _ in range(repetitions):
        torch.matmul(left_matrix, right_matrix)
    elapsed_seconds = time.perf_counter() - start_time
    floating_point_operations = 2 * matrix_size**3 * repetitions
    return floating_point_operations / elapsed_seconds / 1e9


class StageTimer:
    def __init__(self):
        self.call_durations = {}
        self.start_times = {}

    def attach(self, module, stage_name):
        def before_forward(module, inputs):
            self.start_times[stage_name] = time.perf_counter()

        def after_forward(module, inputs, outputs):
            duration = time.perf_counter() - self.start_times[stage_name]
            self.call_durations.setdefault(stage_name, []).append(duration)

        module.register_forward_pre_hook(before_forward)
        module.register_forward_hook(after_forward)


print("threads used by torch:", torch.get_num_threads())
print(f"matrix multiplication speed: {measure_matrix_multiplication_speed():.1f} GFLOP/s")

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

stage_timer = StageTimer()
stage_timer.attach(model.model.vision_model, "vision_encoder")
stage_timer.attach(model.model.connector, "connector")
stage_timer.attach(model.model.text_model, "text_decoder")
stage_timer.attach(model.lm_head, "language_model_head")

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

processor_start_time = time.perf_counter()
model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
processor_seconds = time.perf_counter() - processor_start_time

with torch.inference_mode():
    generation_start_time = time.perf_counter()
    generated_token_ids = model.generate(
        **model_inputs,
        max_new_tokens=maximum_new_tokens,
        do_sample=False,
    )
    generation_seconds = time.perf_counter() - generation_start_time

print(f"\nprocessor: {processor_seconds:.2f} s")
for stage_name in ["vision_encoder", "connector", "language_model_head"]:
    durations = stage_timer.call_durations.get(stage_name, [])
    print(f"{stage_name}: called {len(durations)} times, total {sum(durations):.2f} s")

text_decoder_durations = stage_timer.call_durations.get("text_decoder", [])
if text_decoder_durations:
    prefill_seconds = text_decoder_durations[0]
    decode_durations = text_decoder_durations[1:]
    print(f"text_decoder prefill (first call): {prefill_seconds:.2f} s")
    if decode_durations:
        average_decode_milliseconds = 1000 * sum(decode_durations) / len(decode_durations)
        print(f"text_decoder decode: {len(decode_durations)} calls, "
              f"total {sum(decode_durations):.2f} s, average {average_decode_milliseconds:.1f} ms per token")

measured_seconds = sum(sum(durations) for durations in stage_timer.call_durations.values())
print(f"\ntotal generate: {generation_seconds:.2f} s")
print(f"time outside the measured stages: {generation_seconds - measured_seconds:.2f} s")
peak_memory_megabytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"peak memory: {peak_memory_megabytes:.0f} MB")