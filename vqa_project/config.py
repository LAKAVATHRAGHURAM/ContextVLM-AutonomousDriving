import os
from transformers import ViltConfig, ViltProcessor

ROOT_FOLDER = "/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/"
IMAGE_DIR = os.path.join(ROOT_FOLDER, "DC_hand_annotated")
QUESTION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_questions.json")
ANNOTATION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_annotations.json")
MODEL_NAME = "dandelin/vilt-b32-finetuned-vqa"

config = ViltConfig.from_pretrained(MODEL_NAME)
processor = ViltProcessor.from_pretrained(MODEL_NAME)
