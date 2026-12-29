import os
import statistics
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
torch.set_num_threads(number_of_threads)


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

    def reset(self):
        self.call_durations = {}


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

# ---- Test 1: the LM head on one token, 20 times ----
language_model_head_input = torch.randn(1, 576)
language_model_head_milliseconds = []
with torch.inference_mode():
    for repetition_index in range(20):
        start_time = time.perf_counter()
        model.lm_head(language_model_head_input)
        language_model_head_milliseconds.append(1000 * (time.perf_counter() - start_time))
print("LM head, 1 token, 20 runs (ms):")
print(f"  minimum {min(language_model_head_milliseconds):.2f} | "
      f"median {statistics.median(language_model_head_milliseconds):.2f} | "
      f"maximum {max(language_model_head_milliseconds):.2f}")

# ---- Test 2: image + 1 new token, three configurations ----
stage_timer = StageTimer()
stage_timer.attach(model.model.vision_model, "vision_encoder")
stage_timer.attach(model.model.text_model, "text_decoder_prefill")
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
model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")

run_configurations = [
    ("run 1: normal", False),
    ("run 2: flush denormals", True),
    ("run 3: normal again", False),
]
for run_name, flush_denormal_enabled in run_configurations:
    torch.set_flush_denormal(flush_denormal_enabled)
    stage_timer.reset()
    with torch.inference_mode():
        start_time = time.perf_counter()
        model.generate(**model_inputs, max_new_tokens=1, do_sample=False)
        total_seconds = time.perf_counter() - start_time
    print(f"\n{run_name}: total {total_seconds:.1f} s")
    for stage_name, durations in stage_timer.call_durations.items():
        print(f"  {stage_name}: {sum(durations):.2f} s")

torch.set_flush_denormal(False)