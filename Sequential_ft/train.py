# train.py
import os
import torch
from torch.utils.data import DataLoader
from transformers import ViltProcessor, ViltForQuestionAnswering
from dataset import VQADataset, collate_fn
from config import *
from utils import load_data, process_annotations, shuffle_data

def train_model():
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations, _ = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Sequential fine-tuning — cumulative
    # shots_list = [1, 4, 16, 64, 256, int(DATA_SPLIT * len(questions) / 24)]
    shots_list = [1, 4]
    total_examples = 0

    model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    model = torch.nn.DataParallel(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for shots in shots_list:
        print(f"\nSequential Fine-tuning for {shots}-shot...")

        total_examples = shots * 24
        dataset = VQADataset(questions[:total_examples], annotations[:total_examples], processor)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: collate_fn(x, processor))

        model.train()
        for epoch in range(NUM_EPOCHS):
            for batch in dataloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                outputs = model(**batch)
                loss = outputs.loss
                loss.sum().backward()
                optimizer.step()

        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"model_{shots}shot_sequential.pth"))
