#--train.py--
import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import ViltProcessor, ViltForQuestionAnswering
from dataset import VQADataset
from config import *
from config import NUM_EPOCHS, LEARNING_RATE
from utils import load_data, process_annotations, shuffle_data
from peft import LoraConfig, get_peft_model, TaskType

def train_model(shots=1):
    questions, annotations = load_data()
    annotations = process_annotations(annotations)
    questions, annotations = shuffle_data(questions, annotations)

    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    device = torch.device(DEVICE)

    train_questions = questions[:int(DATA_SPLIT * len(questions))]
    train_annotations = annotations[:int(DATA_SPLIT * len(questions))]

    train_questions = train_questions[:shots]
    train_annotations = train_annotations[:shots]

    dataset = VQADataset(train_questions, train_annotations, processor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    base_model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

    peft_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,  # fallback for vision models
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value"]
    )

    model = get_peft_model(base_model, peft_config)
    model = torch.nn.DataParallel(model).to(device)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for batch in dataloader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Loss: {running_loss / len(dataloader):.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    adapter_save_path = os.path.join(MODEL_DIR, f"adapter_model_{shots}shot")
    model.module.save_pretrained(adapter_save_path)

    print(f"Saved PEFT adapter checkpoint to {adapter_save_path}")
