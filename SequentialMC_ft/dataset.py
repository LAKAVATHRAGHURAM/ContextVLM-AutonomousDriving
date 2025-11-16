# --- dataset.py ---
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
        
        # Load and resize image to fixed size
        image = Image.open(f"{IMAGE_DIR}/{annotation['image_id']}").convert("RGB")
        image = image.resize((384, 384))  # You can change size if needed

        text = question['question']
        encoding = self.processor(image, text, padding="max_length", truncation=True, return_tensors="pt")
        encoding = {k: v.squeeze() for k, v in encoding.items()}

        targets = torch.zeros(self.num_labels)
        for label, score in zip(annotation['labels'], annotation['scores']):
            targets[label] = score

        encoding["labels"] = targets
        return encoding

def collate_fn(batch, processor):
    keys = batch[0].keys()
    collated = {k: torch.stack([d[k] for d in batch]) for k in keys}
    return collated
