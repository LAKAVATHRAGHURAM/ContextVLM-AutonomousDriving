import torch
from torch.utils.data import DataLoader
from transformers import ViltForQuestionAnswering
from tqdm import tqdm
from config import config, processor, MODEL_NAME
from dataset import VQADataset, collate_fn

def train_model(questions, annotations, shots, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = VQADataset(questions[:shots], annotations[:shots])
    dataloader = DataLoader(dataset, collate_fn=collate_fn, batch_size=4, shuffle=False)

    model = ViltForQuestionAnswering.from_pretrained(
        MODEL_NAME, id2label=config.id2label, label2id=config.label2id
    )
    model = torch.nn.DataParallel(model)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()

    for epoch in tqdm(range(5)):
        for batch in tqdm(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.sum().backward()
            optimizer.step()

    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }, model_path)

    torch.cuda.empty_cache()
