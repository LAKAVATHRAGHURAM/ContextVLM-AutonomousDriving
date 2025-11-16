#---evaluate.py---
import os
import torch
from tqdm import tqdm
from transformers import ViltForQuestionAnswering, ViltProcessor
from peft import PeftModel

from dataset import VQADataset
from config import *
from utils import load_data, process_annotations, shuffle_data

def mc_dropout_predict(model, sample, mc_iterations=MC_ITERATIONS):
    model.train()
    logits_list = []
    with torch.no_grad():
        for _ in range(mc_iterations):
            outputs = model(**sample)
            logits_list.append(torch.sigmoid(outputs.logits))
    model.eval()
    return torch.mean(torch.stack(logits_list), dim=0)

def calculate_accuracy(preds, labels, threshold=0.5):
    correct = 0
    total = 0
    for pred, label in zip(preds, labels):
        pred_labels = (pred >= threshold).float()
        correct += (pred_labels == label).sum().item() / len(label)
        total += 1
    return correct / total if total > 0 else 0.0

def evaluate_model(shots=0, use_adapter=False, use_mc_dropout=False):
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device(DEVICE)

    test_questions = questions[int(DATA_SPLIT * len(questions)):]
    test_annotations = annotations[int(DATA_SPLIT * len(questions)):]
    dataset = VQADataset(test_questions, test_annotations, processor)

    base_model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

    if use_adapter and shots > 0:
        adapter_path = os.path.join(PROGRESSIVE_PROMPT_MODEL_DIR, f"adapter_model_{shots}shot")
        if os.path.exists(adapter_path):
            model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            print(f"Warning: Adapter checkpoint not found at {adapter_path}")
            return
    else:
        model = base_model

    model = torch.nn.DataParallel(model).to(device)
    model.eval()

    preds, actuals = [], []

    for i in tqdm(range(len(dataset)), desc=f"Evaluating shots={shots}, adapter={use_adapter}, mc_dropout={use_mc_dropout}"):
        sample = dataset[i]
        inputs = {k: v.unsqueeze(0).to(device) for k, v in sample.items() if k != "labels"}
        label = sample["labels"]

        if use_mc_dropout:
            pred = mc_dropout_predict(model, inputs)
        else:
            with torch.no_grad():
                outputs = model(**inputs)
                pred = torch.sigmoid(outputs.logits)

        preds.append(pred.cpu().squeeze())
        actuals.append(label)

    accuracy = calculate_accuracy(preds, actuals)
    print(f"Accuracy (Shots: {shots}, Adapter: {use_adapter}, MC Dropout: {use_mc_dropout}): {accuracy:.11f}")

