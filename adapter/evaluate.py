import os
import torch
from dataset import VQADataset
from config import *
from utils import load_data, process_annotations, shuffle_data
from transformers import ViltProcessor, ViltForQuestionAnswering
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from tqdm import tqdm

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

def evaluate_model(mc_dropout=False, shots=0):
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device(DEVICE)

    test_questions = questions[int(DATA_SPLIT * len(questions)):]
    test_annotations = annotations[int(DATA_SPLIT * len(questions)):]

    dataset = VQADataset(test_questions, test_annotations, processor)

    base_model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

    if shots == 0:
        model = base_model
    else:
        adapter_path = os.path.join(MODEL_DIR, f"adapter_model_{shots}shot")
        if os.path.exists(adapter_path):
            model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            print(f"Warning: Adapter checkpoint not found at {adapter_path}")
            return

    model = torch.nn.DataParallel(model).to(device)

    if mc_dropout:
        print("\nEvaluating model with MC Dropout...")
        pbar_desc = f"Evaluating {shots}-shot Adapter MC Dropout"
    else:
        print("\nEvaluating model without MC Dropout...")
        pbar_desc = f"Evaluating {shots}-shot Adapter"

    model.eval()
    preds, actuals = [], []

    for i in tqdm(range(len(dataset)), desc=pbar_desc):
        sample = dataset[i]
        sample_inputs = {k: v.unsqueeze(0).to(device) for k, v in sample.items() if k != "labels"}
        label = sample["labels"]

        if mc_dropout:
            pred = mc_dropout_predict(model, sample_inputs, mc_iterations=MC_ITERATIONS)
        else:
            with torch.no_grad():
                outputs = model(**sample_inputs)
                pred = torch.sigmoid(outputs.logits)

        preds.append(pred.cpu().squeeze())
        actuals.append(label)

    accuracy = calculate_accuracy(preds, actuals)
    print(f"{shots}-shot Accuracy: {accuracy:.11f}\n")
