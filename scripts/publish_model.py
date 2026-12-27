"""Publish the calibrated model and its model card on the Hugging Face Hub, then check the published copy.

Usage: python scripts/publish_model.py    (sign in first with: hf auth login)
"""
import numpy as np
import pandas as pd
import torch
from huggingface_hub import ModelCard

from upheld.data import make_loader
from upheld.decisions import DATA
from upheld.model import FindingModel, predict

REPO = 'samaddmirzaa/upheld-modernbert'

model = FindingModel(pretrained=False)
model.load_state_dict(torch.load(DATA / 'models' / 'calibrated_model.pt', map_location='cpu'))
model.push_to_hub(REPO, private=True)
ModelCard.load(DATA.parent / 'model_card.md').push_to_hub(REPO)

example = pd.DataFrame({'issue': ['handling of a leak'], 'facts': ['The leak took a year to fix.'], 'level': [0]})
published = FindingModel.from_pretrained(REPO, strict=True)
before, after = (predict(m, make_loader(example, batch_size=1)) for m in (model, published))
print('Published copy gives the same answer:', np.array_equal(before, after))
print(after.round(2))