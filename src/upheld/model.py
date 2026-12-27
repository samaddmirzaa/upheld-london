"""ModernBERT with our own head on top: one score for each finding level."""
from torch import nn
from transformers import AutoModel

from upheld.data import MODEL_NAME


class FindingModel(nn.Module):
    """Reads the issue and the facts, and scores the four levels (0 not upheld ... 3 severe)."""

    def __init__(self):
        super().__init__()
        self.body = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.body.config.hidden_size, 4)

    def forward(self, input_ids, attention_mask):
        tokens = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Average the vectors of the real tokens. Padding is multiplied by 0, so it adds nothing
        mask = attention_mask.unsqueeze(-1)
        average = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
        return self.head(self.dropout(average))