"""Train the model on the GPU and keep the epoch with the best validation QWK.

Usage: python -m upheld.train
"""
import time

import pandas as pd
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from upheld.data import make_loader
from upheld.dataset import ISSUES_PATH
from upheld.decisions import DATA
from upheld.metrics import scores
from upheld.model import FindingModel, predict

MODEL_PATH = DATA / 'models' / 'finding_model.pt'

EPOCHS = 3
BATCH_SIZE = 2  # the most that fits in 8 GB (notebooks/07_training.ipynb)
ACCUMULATE = 8  # update the weights after 8 batches, so each update sees 16 issues
LEARNING_RATE = 3e-5


def train_epoch(model, loader, optimizer, scheduler):
    """One pass over the training issues."""
    model.train()
    start, total = time.time(), 0
    for step, (inputs, levels) in enumerate(loader, 1):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model(**inputs.to('cuda')), levels.to('cuda'))
        (loss / ACCUMULATE).backward()
        total += loss.item()

        if step % ACCUMULATE == 0:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % 1000 == 0:
            print(f'  {step:,}/{len(loader):,}  loss {total / step:.3f}  {(time.time() - start) / 60:.0f} min', flush=True)


def main():
    df = pd.read_parquet(ISSUES_PATH)
    train, val = df[df['split'] == 'train'], df[df['split'] == 'val']
    loader, val_loader = make_loader(train, BATCH_SIZE, train=True), make_loader(val, batch_size=8)

    torch.manual_seed(0)
    model = FindingModel().to('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    updates = EPOCHS * len(loader) // ACCUMULATE
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=updates // 10, num_training_steps=updates)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    best = -1
    for epoch in range(1, EPOCHS + 1):
        train_epoch(model, loader, optimizer, scheduler)
        result = scores(val['level'].to_numpy(), predict(model, val_loader))
        print(f'Epoch {epoch}: {result.round(3).to_dict()}', flush=True)
        if result['qwk'] > best:
            best = result['qwk']
            torch.save(model.state_dict(), MODEL_PATH)


if __name__ == '__main__':
    main()