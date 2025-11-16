# --- evaluate.py ----
import os
import torch
from dataset import VQADataset
from transformers import ViltProcessor, ViltForQuestionAnswering
from config import *
from utils import load_data, process_annotations, shuffle_data
from tqdm import tqdm

def mc_dropout_predict(model, sample, mc_iterations=10):
    """
    Run MC Dropout prediction by doing mc_iterations forward passes
    with dropout enabled (model.train()), then average the logits.
    """
    model.train()  # Enable dropout

    logits_list = []
    with torch.no_grad():
        for _ in range(mc_iterations):
            outputs = model(**sample)
            logits_list.append(torch.sigmoid(outputs.logits))

    mean_logits = torch.mean(torch.stack(logits_list), dim=0)

    model.eval()  # Reset to eval mode after MC passes
    return mean_logits

def evaluate_model(mc_dropout=False, mc_iterations=10):
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations, _ = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_questions = questions[int(DATA_SPLIT * len(questions)):]
    eval_annotations = annotations[int(DATA_SPLIT * len(questions)):]

    eval_dataset = VQADataset(eval_questions, eval_annotations, processor)

    #for shots in [0, 1, 4, 16, 64, 256, int(DATA_SPLIT * len(questions) / 24)]:
    for shots in [0]:
        model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
        model = torch.nn.DataParallel(model).to(device)

        if shots != 0:
            ckpt_path = os.path.join(MODEL_DIR, f"model_{shots}shot_mc.pth")
            model.load_state_dict(torch.load(ckpt_path))

        if not mc_dropout:
            model.eval()  # Normal evaluation mode

        predicted, actual = [], []

        for i in tqdm(range(len(eval_dataset)), desc=f"Evaluating {shots}-shot {'MC Dropout' if mc_dropout else 'Standard'}"):
            sample = {k: v.unsqueeze(0).to(device) for k, v in eval_dataset[i].items()}

            if mc_dropout:
                mean_logits = mc_dropout_predict(model, sample, mc_iterations)
            else:
                with torch.no_grad():
                    outputs = model(**sample)
                    mean_logits = torch.sigmoid(outputs.logits)

            answer = torch.topk(mean_logits, 1).indices.squeeze().item()
            predicted.append(answer)
            actual.append(eval_dataset[i]["labels"].argmax().item())

        correct = sum(p == t for p, t in zip(predicted, actual))
        print(f"{shots}-shot Accuracy:", correct / len(predicted))
