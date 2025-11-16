# evaluate.py
import os
import torch
from dataset import VQADataset
from transformers import ViltProcessor, ViltForQuestionAnswering
from config import *
from utils import load_data, process_annotations, shuffle_data

def evaluate_model():
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations, _ = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_questions = questions[int(DATA_SPLIT * len(questions)):]
    eval_annotations = annotations[int(DATA_SPLIT * len(questions)):]

    eval_dataset = VQADataset(eval_questions, eval_annotations, processor)

    for shots in [0, 1, 4, 16, 64, 256, int(DATA_SPLIT * len(questions) / 24)]:
        model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
        model = torch.nn.DataParallel(model).to(device)

        if shots != 0:
            ckpt_path = os.path.join(MODEL_DIR, f"model_{shots}shot_sequential.pth")
            model.load_state_dict(torch.load(ckpt_path))

        model.eval()
        predicted, actual = [], []

        for i in range(len(eval_dataset)):
            sample = {k: v.unsqueeze(0).to(device) for k, v in eval_dataset[i].items()}
            outputs = model(**sample)
            answer = torch.topk(torch.sigmoid(outputs.logits), 1).indices.squeeze().item()
            predicted.append(answer)
            actual.append(eval_dataset[i]["labels"].argmax().item())

        correct = sum(p == t for p, t in zip(predicted, actual))
        print(f"{shots}-shot Accuracy:", correct / len(predicted))
