"""Feed the training table to PyTorch in batches of token IDs."""
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from transformers.trainer_pt_utils import LengthGroupedSampler

MODEL_NAME = 'answerdotai/ModernBERT-base'
MAX_TOKENS = 2048


class IssueDataset(Dataset):
    """One item per complaint issue: (issue, facts, level)."""

    def __init__(self, df):
        self.items = list(zip(df['issue'], df['facts'], df['level']))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_loader(df, batch_size, train=False):
    """Batches of (inputs, levels). Training batches are random but group texts of similar length, to waste less padding."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def collate(items):
        issues, facts, levels = zip(*items)
        # 'only_second': when a text is too long, cut the end of the facts, never the issue
        inputs = tokenizer(issues, facts, truncation='only_second', max_length=MAX_TOKENS, padding=True, return_tensors='pt')
        return inputs, torch.tensor(levels)

    sampler = LengthGroupedSampler(batch_size, lengths=df['facts'].str.len().tolist()) if train else None
    return DataLoader(IssueDataset(df), batch_size, sampler=sampler, collate_fn=collate)