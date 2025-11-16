
import random
import numpy as np
from config import QUESTION_PATH, ANNOTATION_PATH
from dataset import load_data, enrich_annotations
from train import train_model
from evaluate import evaluate_model

# Load and prepare data
questions, annotations = load_data(QUESTION_PATH, ANNOTATION_PATH)
annotations = enrich_annotations(annotations)

indices = np.arange(len(questions))
old_questions, old_annotations = questions[:], annotations[:]
temp = list(zip(questions, annotations, indices))
random.shuffle(temp)
questions, annotations, shuffled_indices = zip(*temp)
questions, annotations, shuffled_indices = list(questions), list(annotations), list(shuffled_indices)

# Training and evaluation
data_split = 0.7
split_index = int(data_split * len(questions))
shots_list = [1*24,4*24,16*24, split_index]

for shots in shots_list:
    print(f"\nTraining {int(shots/24)}-shot model")
    train_model(questions, annotations, shots, f"/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/models_vilt/model_{int(shots/24)}shot.pth")


# Evaluation
print("\nEvaluation:")
for shots in [0] + shots_list:
    model_path = f"models_vilt/model_{int(shots/24)}shot.pth" if shots != 0 else None
    eval_qs = questions[split_index:]
    eval_anns = annotations[split_index:]
    evaluate_model(eval_qs, eval_anns, old_annotations, shuffled_indices, data_split, model_path="/raid/cs21resch15003/DC_hand_annotated-20250516T115409Z-1-001/models_vilt/model_1shot.pth")


