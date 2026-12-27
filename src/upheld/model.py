"""ModernBERT with our own head on top: one score for each finding level."""
import pandas as pd
import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn
from transformers import AutoConfig, AutoModel

from upheld.data import MODEL_NAME, make_loader
from upheld.dataset import shift_years


class FindingModel(nn.Module, PyTorchModelHubMixin):
    """Reads the issue and the facts, and scores the four levels (0 not upheld ... 3 severe)."""

    def __init__(self, pretrained=True):
        super().__init__()
        # Training starts from ModernBERT's weights. The published model brings its own, so it only needs the structure
        if pretrained:
            self.body = AutoModel.from_pretrained(MODEL_NAME)
        else:
            self.body = AutoModel.from_config(AutoConfig.from_pretrained(MODEL_NAME))
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.body.config.hidden_size, 4)

    def forward(self, input_ids, attention_mask):
        tokens = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Average the vectors of the real tokens. Padding is multiplied by 0, so it adds nothing
        mask = attention_mask.unsqueeze(-1)
        average = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
        return self.head(self.dropout(average))


def predict(model, loader):
    """Probabilities of the four levels, one row per issue, in the loader's order."""
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        logits = torch.cat([model(**inputs.to(device)) for inputs, _ in loader])
    return logits.float().softmax(dim=1).cpu().numpy()


def chances(model, issues, story, year):
    """The chance that each issue is upheld, from a tenant's own words. The years are shifted, as they were in training."""
    df = pd.DataFrame({'issue': issues, 'facts': shift_years(story, year), 'level': 0})
    return (1 - predict(model, make_loader(df, batch_size=8))[:, 0]).astype(float).round(2).tolist()
