# config.py
import os

#ROOT_FOLDER = "/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/"
#IMAGE_DIR = os.path.join(ROOT_FOLDER, "DC_hand_annotated")
#ROOT_FOLDER = "[ADD YOUR ROOT FOLDER HERE]"
#IMAGE_DIR = os.path.join(ROOT_FOLDER, "DrivingContexts/images")

ROOT_FOLDER = "/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/"
IMAGE_DIR = os.path.join(ROOT_FOLDER, "DC_hand_annotated")

QUESTION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_questions.json")
ANNOTATION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_annotations.json")
MODEL_DIR = os.path.join(ROOT_FOLDER, "Sequential_ft", "models_vilt")
#MODEL_DIR = "models_vilt"

BATCH_SIZE = 4
LEARNING_RATE = 5e-5
NUM_EPOCHS = 1
DATA_SPLIT = 0.7
