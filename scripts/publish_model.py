"""Publish both models, their model cards and the search index on the Hugging Face Hub, then check the published copies.

Usage: python scripts/publish_model.py    (sign in first with: hf auth login)
"""
import numpy as np
import pandas as pd
import torch
from huggingface_hub import ModelCard, upload_file

from upheld.data import make_loader
from upheld.decisions import DATA
from upheld.model import FindingModel, predict
from upheld.precedents import INDEX_PATH

STORY_REPO = 'samaddmirzaa/upheld-story-modernbert'


def publish(repo, weights, card):
    model = FindingModel(pretrained=False)
    model.load_state_dict(torch.load(DATA / 'models' / weights, map_location='cpu'))
    model.push_to_hub(repo, private=True)
    ModelCard.load(DATA.parent / card).push_to_hub(repo)

    example = pd.DataFrame({'issue': ['handling of a leak'], 'facts': ['The leak took a year to fix.'], 'level': [0]})
    published = FindingModel.from_pretrained(repo, strict=True)
    before, after = (predict(m, make_loader(example, batch_size=1)) for m in (model, published))
    print(repo, 'gives the same answer:', np.array_equal(before, after))


publish('samaddmirzaa/upheld-modernbert', 'calibrated_model.pt', 'model_card.md')
publish(STORY_REPO, 'calibrated_story_model.pt', 'story_model_card.md')
upload_file(path_or_fileobj=INDEX_PATH, path_in_repo='precedents.joblib', repo_id=STORY_REPO)
print('Search index uploaded')
