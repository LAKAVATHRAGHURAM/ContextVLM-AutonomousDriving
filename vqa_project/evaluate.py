import torch
from tqdm import tqdm
from transformers import ViltForQuestionAnswering
from config import config, processor, MODEL_NAME
from dataset import VQADataset

def evaluate_model(questions, annotations, old_annotations, shuffled_indices, data_split, model_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dataset = VQADataset(questions, annotations)

    if model_path:
        model = ViltForQuestionAnswering.from_pretrained(MODEL_NAME, id2label=config.id2label, label2id=config.label2id)
        model = torch.nn.DataParallel(model)
        model.load_state_dict(torch.load(model_path)['model_state_dict'])
    else:
        model = ViltForQuestionAnswering.from_pretrained(MODEL_NAME, id2label=config.id2label, label2id=config.label2id)
        model = torch.nn.DataParallel(model)
    
    model.to(device)
    model.eval()

    predicted_answers = []
    annotated_answers = []

    for item in tqdm(range(len(eval_dataset))):
        example = eval_dataset[item]
        example = {k: v.unsqueeze(0).to(device) for k, v in example.items()}
        outputs = model(**example)
        logits = outputs.logits
        probs, classes = torch.topk(torch.sigmoid(logits), 5)
        answer = classes.squeeze().tolist()[0]
        predicted_answers.append(config.id2label[answer])
        annotated_answers.append(old_annotations[shuffled_indices[int(data_split*len(questions))+item]]["answers"][0]["answer"])

    binary_predictions = list(map(lambda x: 1 if x == "yes" else (0 if x == "no" else -1), predicted_answers))
    binary_annotations = list(map(lambda x: 1 if x == "yes" else (0 if x == "no" else -1), annotated_answers))

    tp = sum(1 for i in range(len(binary_predictions)) if binary_predictions[i]==1 and binary_annotations[i]==1)
    tn = sum(1 for i in range(len(binary_predictions)) if binary_predictions[i]==0 and binary_annotations[i]==0)
    fp = sum(1 for i in range(len(binary_predictions)) if binary_predictions[i]==1 and binary_annotations[i]==0)
    fn = sum(1 for i in range(len(binary_predictions)) if binary_predictions[i]==0 and binary_annotations[i]==1)

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)

    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, Accuracy: {accuracy:.4f}")
