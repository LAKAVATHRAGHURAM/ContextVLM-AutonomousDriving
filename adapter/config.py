# --- config.py ---
import os

ROOT_FOLDER = "/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/"
IMAGE_DIR = os.path.join(ROOT_FOLDER, "DC_hand_annotated")

QUESTION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_questions.json")
ANNOTATION_PATH = os.path.join(IMAGE_DIR, "drivingcontexts_annotations.json")
MODEL_DIR = os.path.join(ROOT_FOLDER, "AdapterFinetune", "models_vilt_adapter")

BATCH_SIZE = 4
LEARNING_RATE = 5e-5
NUM_EPOCHS = 1
DATA_SPLIT = 0.7
SEED = 42
MC_ITERATIONS = 10

DEVICE = "cuda"  # or "cuda:0" or "cpu" depending on your environment
