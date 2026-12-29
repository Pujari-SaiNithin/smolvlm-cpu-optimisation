import json
import os

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

number_of_threads = 4
reference_case_name = "photo_landscape"
new_tokens_to_generate = 2  # call 0 = prefill, call 1 = decode

torch.set_num_threads(number_of_threads)

project_directory = os.path.expanduser("~/smolvlm_optimization")
model_directory = os.path.join(project_directory, "model_files")
test_images_directory = os.path.join(project_directory, "test_images")
test_set_path = os.path.join(project_directory, "test_set.json")
references_directory = "/mnt/d/smolvlm_optimization_references"
module_references_directory = os.path.join(references_directory, "module_references")
baseline_tokens_path = os.path.join(references_directory, "baseline_token_ids.json")
os.makedirs(module_references_directory, exist_ok=True)

language_model_head_vocabulary_size = 49280


def copy_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: copy_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [copy_tensors(item) for item in value]
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    return f"<not saved: {type(value).__name__}>"


def describe_shapes(value):
    if isinstance(value, torch.Tensor):
        return f"{tuple(value.shape)} {str(value.dtype).replace('torch.', '')}"
    if isinstance(value, dict):
        return {key: describe_shapes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [describe_shapes(item) for item in value]
    return value


class ReferenceRecorder:
    def __init__(self):
        self.call_counts = {}
        self.pending_inputs = {}
        self.records = {}

    def attach(self, module, module_name, calls_to_keep):
        def before_forward(module, arguments, keyword_arguments):
            call_index = self.call_counts.get(module_name, 0)
            if call_index in calls_to_keep:
                self.pending_inputs[module_name] = {
                    "arguments": copy_tensors(arguments),
                    "keyword_arguments": copy_tensors(keyword_arguments),
                }

        def after_forward(module, arguments, keyword_arguments, output):
            call_index = self.call_counts.get(module_name, 0)
            if call_index in calls_to_keep:
                saved_output = output
                if (module_name == "language_model_head"
                        and isinstance(output, torch.Tensor)
                        and output.shape[-1] == language_model_head_vocabulary_size):
                    saved_output = output[:, -1:, :]  # keep only the last position
                record = self.pending_inputs.pop(module_name)
                record["output"] = copy_tensors(saved_output)
                record["call_index"] = call_index
                self.records[f"{module_name}_call_{call_index}"] = record
            self.call_counts[module_name] = call_index + 1

        module.register_forward_pre_hook(before_forward, with_kwargs=True)
        module.register_forward_hook(after_forward, with_kwargs=True)


processor = AutoProcessor.from_pretrained(model_directory)
model = Idefics3ForConditionalGeneration.from_pretrained(
    model_directory,
    dtype=torch.float32,
    attn_implementation="eager",
)
model.eval()

vision_model = model.model.vision_model
text_model = model.model.text_model
modules_to_capture = [
    ("vision_embeddings", vision_model.embeddings, {0}),
    ("vision_encoder_layer_00", vision_model.encoder.layers[0], {0}),
    ("vision_encoder_layer_11", vision_model.encoder.layers[11], {0}),
    ("vision_post_layernorm", vision_model.post_layernorm, {0}),
    ("connector", model.model.connector, {0}),
    ("decoder_layer_00", text_model.layers[0], {0, 1}),
    ("decoder_layer_29", text_model.layers[29], {0, 1}),
    ("decoder_final_norm", text_model.norm, {0, 1}),
    ("language_model_head", model.lm_head, {0, 1}),
]
reference_recorder = ReferenceRecorder()
for module_name, module, calls_to_keep in modules_to_capture:
    reference_recorder.attach(module, module_name, calls_to_keep)

with open(test_set_path) as test_set_file:
    test_cases = json.load(test_set_file)
reference_case = next(test_case for test_case in test_cases if test_case["case_name"] == reference_case_name)
image = Image.open(os.path.join(test_images_directory, reference_case["image_file"])).convert("RGB")
chat_messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": reference_case["question"]},
        ],
    }
]
prompt_text = processor.apply_chat_template(chat_messages, add_generation_prompt=True)
model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
torch.save(
    copy_tensors(dict(model_inputs)),
    os.path.join(module_references_directory, "processor_outputs.pt"),
)

with torch.inference_mode():
    generated_token_ids = model.generate(
        **model_inputs,
        max_new_tokens=new_tokens_to_generate,
        do_sample=False,
    )

prompt_length = model_inputs["input_ids"].shape[1]
new_token_ids = generated_token_ids[0, prompt_length:].tolist()
with open(baseline_tokens_path) as baseline_tokens_file:
    baseline_token_ids = json.load(baseline_tokens_file)[reference_case_name]["new_token_ids"]
tokens_match_baseline = new_token_ids == baseline_token_ids[:new_tokens_to_generate]
print(f"generated tokens {new_token_ids} match baseline: {tokens_match_baseline}\n")

for record_name, record in reference_recorder.records.items():
    torch.save(record, os.path.join(module_references_directory, f"{record_name}.pt"))
    print(record_name)
    print("  input arguments:", describe_shapes(record["arguments"]))
    print("  input keyword arguments:", describe_shapes(record["keyword_arguments"]))
    print("  output:", describe_shapes(record["output"]))

reference_metadata = {
    "reference_case_name": reference_case_name,
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "dtype": "float32",
    "attention_implementation": "eager",
    "number_of_threads": number_of_threads,
    "new_token_ids": new_token_ids,
    "tokens_match_baseline": tokens_match_baseline,
    "saved_records": sorted(reference_recorder.records.keys()),
}
with open(os.path.join(module_references_directory, "reference_metadata.json"), "w") as metadata_file:
    json.dump(reference_metadata, metadata_file, indent=2)
print(f"\nSaved {len(reference_recorder.records)} records to {module_references_directory}")