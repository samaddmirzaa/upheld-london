---
license: apache-2.0
language: en
base_model: answerdotai/ModernBERT-base
pipeline_tag: text-classification
tags: [housing, legal, uk]
---

# Upheld: How would the Housing Ombudsman rule?

Given one issue in a complaint against a UK social landlord and the facts of the case, this model gives the probability of each
finding by the Housing Ombudsman: not upheld, service failure, maladministration or severe maladministration.

ModernBERT-base with a masked average over the tokens, dropout and one linear layer, fine-tuned with a PyTorch training loop on an
8 GB laptop GPU.

## Results

Test set: 2,590 issues decided from March 2026, all later than the training data. It was used once, after every decision was made.
Brackets show 95% confidence intervals, resampling whole cases.

| | QWK | Macro-F1 | AUC, upheld or not |
|---|---|---|---|
| TF-IDF + logistic regression | 0.270 (0.232 to 0.314) | 0.326 | 0.657 |
| **This model** | **0.380 (0.343 to 0.410)** | **0.392** | **0.726** |

- 52% of the predicted levels are exactly right, and 84% are within one level.
- The probabilities are calibrated: in five equal groups of test issues, the average chance of being upheld is within 4 points of
  what happened.
- On 1,000 of these issues, Amazon Nova 2 Lite with a prompt and no training scored an AUC of 0.550, against 0.720 for this model.

## Limits

- **It is not legal advice.** Many individual predictions are wrong. Use the probabilities as a guide.
- It rarely recognises severe maladministration (2 of 28 cases in validation). A low probability does not mean a case is not serious.
- It is weakest on complaint handling (validation AUC 0.64, against 0.74 for repairs, leaks and damp).
- It learned from cases that reached the Ombudsman. Most complaints never do, so they may turn out differently.
- It reads the facts as the Ombudsman's report describes them. For text written by a
  tenant, use [upheld-story-modernbert](https://huggingface.co/samaddmirzaa/upheld-story-modernbert).
- Years in the facts must be shifted so that the latest event is in 2025, as in training (`shift_years` in the project's code).

## Training data

26,640 issues from decisions published on the Housing Ombudsman's website between 2023 and 2025. Only the issue and the facts are
used, never the Ombudsman's reasoning. The text of the decisions is not included here.

## Use

```python
import pandas as pd
from upheld.data import make_loader
from upheld.model import FindingModel, predict

model = FindingModel.from_pretrained('samaddmirzaa/upheld-modernbert', strict=True)
case = pd.DataFrame({'issue': ['handling of a leak'], 'facts': ['The leak took a year to fix.'], 'level': [0]})
print(predict(model, make_loader(case, batch_size=1)))  # not upheld, service failure, maladministration, severe
```
