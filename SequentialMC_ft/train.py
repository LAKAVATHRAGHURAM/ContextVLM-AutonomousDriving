# --- train.py ---
import os
import torch
from torch.utils.data import DataLoader
from transformers import ViltProcessor, ViltForQuestionAnswering
from dataset import VQADataset, collate_fn
from config import *
from utils import load_data, process_annotations, weighted_resample
from tqdm import tqdm

def train_model():
    questions, annotations = load_data()
    annotations = process_annotations(annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    model = torch.nn.DataParallel(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    particles = list(zip(questions, annotations))
    weights = [1] * len(particles)
    #shots_list = [1, 4, 16, 64, 256]
    shots_list = [1]

    for shots in shots_list:
        print(f"\nSequential Monte Carlo Training - {shots} shot")
        selected = weighted_resample(particles, weights, shots * 24)
        q, a = zip(*selected)
        dataset = VQADataset(q, a, processor)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: collate_fn(x, processor))

        model.train()
        for epoch in range(NUM_EPOCHS):
            loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
            for batch in loop:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                outputs = model(**batch)
                loss = outputs.loss
                loss.sum().backward()
                optimizer.step()
                loop.set_postfix(loss=loss.mean().item())

        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, f"model_{shots}shot_mc.pth"))
