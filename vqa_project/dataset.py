import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from config import IMAGE_DIR, processor, config

def load_data(question_path, annotation_path):
    with open(question_path, 'r') as f:
        data_questions = json.load(f)['questions']
    with open(annotation_path, 'r') as f:
        data_annotations = json.load(f)['annotations']
    return data_questions, data_annotations

def get_score(count: int) -> float:
    return min(1.0, count / 3)

def enrich_annotations(annotations):
    for annotation in annotations:
        answer_count = {}
        for answer in annotation['answers']:
            answer_ = answer["answer"]
            answer_count[answer_] = answer_count.get(answer_, 0) + 1
        labels, scores = [], []
        for answer in answer_count:
            if answer not in config.label2id:
                continue
            labels.append(config.label2id[answer])
            scores.append(get_score(answer_count[answer]))
        annotation['labels'] = labels
        annotation['scores'] = scores
    return annotations

class VQADataset(Dataset):
    def __init__(self, questions, annotations):
        self.questions = questions
        self.annotations = annotations

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        question = self.questions[idx]
        image = Image.open(f"{IMAGE_DIR}/{annotation['image_id']}").convert("RGB")
        encoding = processor(image, question['question'], padding="max_length", truncation=True, return_tensors="pt")
        encoding = {k: v.squeeze() for k, v in encoding.items()}
        
        targets = torch.zeros(len(config.id2label))
        for label, score in zip(annotation['labels'], annotation['scores']):
            targets[label] = score
        encoding["labels"] = targets
        return encoding

def collate_fn(batch):
    input_ids = [item['input_ids'] for item in batch]
    pixel_values = [item['pixel_values'] for item in batch]
    attention_mask = [item['attention_mask'] for item in batch]
    token_type_ids = [item['token_type_ids'] for item in batch]
    labels = [item['labels'] for item in batch]

    encoding = processor.image_processor.pad(pixel_values, return_tensors="pt")
    return {
        'input_ids': torch.stack(input_ids),
        'attention_mask': torch.stack(attention_mask),
        'token_type_ids': torch.stack(token_type_ids),
        'pixel_values': encoding['pixel_values'],
        'pixel_mask': encoding['pixel_mask'],
        'labels': torch.stack(labels)
    }
