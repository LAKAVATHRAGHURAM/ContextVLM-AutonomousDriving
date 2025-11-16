#--utils.py---
import json
import random
import numpy as np
from config import QUESTION_PATH, ANNOTATION_PATH, SEED
from transformers import ViltConfig

random.seed(SEED)
np.random.seed(SEED)

def load_data():
    with open(QUESTION_PATH, "r") as f:
        questions = json.load(f)['questions']
    with open(ANNOTATION_PATH, "r") as f:
        annotations = json.load(f)['annotations']
    return questions, annotations

def process_annotations(annotations):
    config = ViltConfig.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    def get_score(count): return min(1.0, count / 3)

    for annotation in annotations:
        answer_count = {}
        for answer in annotation['answers']:
            ans = answer["answer"]
            answer_count[ans] = answer_count.get(ans, 0) + 1

        labels, scores = [], []
        for answer in answer_count:
            if answer not in config.label2id:
                continue
            labels.append(config.label2id[answer])
            scores.append(get_score(answer_count[answer]))

        annotation['labels'] = labels
        annotation['scores'] = scores
    return annotations

def shuffle_data(questions, annotations):
    combined = list(zip(questions, annotations))
    random.shuffle(combined)
    questions[:], annotations[:] = zip(*combined)
    return questions, annotations
