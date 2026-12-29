import json
import os
import urllib.request

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor

project_directory = os.path.expanduser("~/smolvlm_optimization")
test_images_directory = os.path.join(project_directory, "test_images")
model_directory = os.path.join(project_directory, "model_files")
test_set_path = os.path.join(project_directory, "test_set.json")

candy_image_url = (
    "https://huggingface.co/datasets/huggingface/documentation-images/"
    "resolve/main/p-blog/candy.JPG"
)


def load_font(font_size):
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def create_square_photo():
    downloaded_path = os.path.join(test_images_directory, "candy_original.jpg")
    if not os.path.exists(downloaded_path):
        urllib.request.urlretrieve(candy_image_url, downloaded_path)
    candy_image = Image.open(downloaded_path).convert("RGB")
    side_length = min(candy_image.size)
    left_edge = (candy_image.width - side_length) // 2
    top_edge = (candy_image.height - side_length) // 2
    square_image = candy_image.crop(
        (left_edge, top_edge, left_edge + side_length, top_edge + side_length)
    )
    square_image.save(os.path.join(test_images_directory, "photo_square_candy.png"))


def create_document_page():
    page_image = Image.new("RGB", (768, 1024), "white")
    drawing = ImageDraw.Draw(page_image)
    title_font = load_font(40)
    body_font = load_font(24)
    drawing.text((60, 60), "Quarterly Water Usage Report", fill="black", font=title_font)
    body_lines = [
        "Prepared by the Facilities Team",
        "",
        "1. Total water used this quarter: 12,400 litres.",
        "2. Usage fell by 8% compared with last quarter.",
        "3. The largest saving came from fixing two leaks.",
        "4. Garden irrigation now runs only before 7 AM.",
        "5. Next review is planned for the end of March.",
        "",
        "Summary: water use is going down steadily,",
        "and the team expects a further 5% saving",
        "after the new timers are installed.",
    ]
    vertical_position = 160
    for body_line in body_lines:
        drawing.text((60, vertical_position), body_line, fill="black", font=body_font)
        vertical_position += 44
    page_image.save(os.path.join(test_images_directory, "document_portrait.png"))


def create_bar_chart():
    chart_image = Image.new("RGB", (1024, 512), "white")
    drawing = ImageDraw.Draw(chart_image)
    label_font = load_font(22)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    bar_values = [40, 65, 30, 90, 55]
    axis_left, axis_bottom, axis_top = 100, 440, 60
    drawing.line((axis_left, axis_top, axis_left, axis_bottom), fill="black", width=3)
    drawing.line((axis_left, axis_bottom, 980, axis_bottom), fill="black", width=3)
    bar_width, bar_gap = 110, 60
    for bar_index, (day_name, bar_value) in enumerate(zip(day_names, bar_values)):
        bar_left = axis_left + bar_gap + bar_index * (bar_width + bar_gap)
        bar_top = axis_bottom - int(bar_value * 3.8)
        drawing.rectangle((bar_left, bar_top, bar_left + bar_width, axis_bottom), fill="steelblue")
        drawing.text((bar_left + 30, axis_bottom + 12), day_name, fill="black", font=label_font)
        drawing.text((bar_left + 35, bar_top - 30), str(bar_value), fill="black", font=label_font)
    drawing.text((380, 15), "Visitors per day", fill="black", font=label_font)
    chart_image.save(os.path.join(test_images_directory, "bar_chart_wide.png"))


def create_banner_panorama():
    statue_image = Image.open(os.path.join(test_images_directory, "statue_of_liberty.jpg")).convert("RGB")
    strip_height = 400
    top_edge = (statue_image.height - strip_height) // 2
    banner_image = statue_image.crop((0, top_edge, statue_image.width, top_edge + strip_height))
    banner_image.save(os.path.join(test_images_directory, "banner_panorama.png"))


create_square_photo()
create_document_page()
create_bar_chart()
create_banner_panorama()

test_cases = [
    {"case_name": "photo_landscape", "image_file": "statue_of_liberty.jpg",
     "question": "Can you describe this image?"},
    {"case_name": "photo_square", "image_file": "photo_square_candy.png",
     "question": "What animal is on the candy?"},
    {"case_name": "document_portrait", "image_file": "document_portrait.png",
     "question": "What is the title of this document?"},
    {"case_name": "bar_chart", "image_file": "bar_chart_wide.png",
     "question": "Which day has the tallest bar?"},
    {"case_name": "banner_panorama", "image_file": "banner_panorama.png",
     "question": "Describe this image in one sentence."},
]

processor = AutoProcessor.from_pretrained(model_directory)
print(f"{'case':<20}{'original size':<16}{'tiles':>6}{'image tokens':>14}{'input tokens':>14}")
for test_case in test_cases:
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
    model_inputs = processor(text=prompt_text, images=[image], return_tensors="pt")
    test_case["original_size"] = list(image.size)
    test_case["number_of_tiles"] = int(model_inputs["pixel_values"].shape[1])
    test_case["image_token_count"] = test_case["number_of_tiles"] * 64
    test_case["input_token_count"] = int(model_inputs["input_ids"].shape[1])
    original_size_text = f"{image.width}x{image.height}"
    print(f"{test_case['case_name']:<20}{original_size_text:<16}"
          f"{test_case['number_of_tiles']:>6}{test_case['image_token_count']:>14}"
          f"{test_case['input_token_count']:>14}")

with open(test_set_path, "w") as test_set_file:
    json.dump(test_cases, test_set_file, indent=2)
print(f"\nTest set saved to {test_set_path}")