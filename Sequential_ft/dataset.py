# dataset.py
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import ViltConfig

from config import IMAGE_DIR

class VQADataset(Dataset):
    def __init__(self, questions, annotations, processor):
        self.questions = questions
        self.annotations = annotations
        self.processor = processor
        self.num_labels = len(ViltConfig.from_pretrained("dandelin/vilt-b32-finetuned-vqa").id2label)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        question = self.questions[idx]
        image = Image.open(f"{IMAGE_DIR}/{annotation['image_id']}").convert("RGB")
        text = question['question']
        encoding = self.processor(image, text, padding="max_length", truncation=True, return_tensors="pt")
        encoding = {k: v.squeeze() for k, v in encoding.items()}

        targets = torch.zeros(self.num_labels)
        for label, score in zip(annotation['labels'], annotation['scores']):
            targets[label] = score

        encoding["labels"] = targets
        return encoding

def collate_fn(batch, processor):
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
