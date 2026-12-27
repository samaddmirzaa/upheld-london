---
license: apache-2.0
language: en
base_model: samaddmirzaa/upheld-modernbert
pipeline_tag: text-classification
tags: [housing, legal, uk]
---

# Upheld: How would the Housing Ombudsman Rule on a Tenant's Story?

Given a tenant's own description of a problem and the name of one issue, this model gives the probability of each finding by the
Housing Ombudsman: not upheld, service failure, maladministration or severe maladministration.

It is [upheld-modernbert](https://huggingface.co/samaddmirzaa/upheld-modernbert), which learned from the Ombudsman's reports, trained
for two more epochs on 3,000 cases retold in a tenant's words. The labels are the Ombudsman's real findings.

## Why a second model?

The first model reads official reports well (AUC 0.72 on 300 validation cases). On the same cases told by a tenant it scored 0.64, and
it gave "severe" a chance of 34% on average, when it happened in 1% of issues. After the extra training, AUC on those stories is 0.69
and the average chances are within 2 points of what happened.

## Results

Test set: 681 issues from 300 cases decided from March 2026, later than all the training data.
Brackets show 95% confidence intervals, resampling whole cases.

| | QWK | Macro-F1 | AUC, upheld or not |
|---|---|---|---|
| **This model** | 0.272 (0.200 to 0.342) | 0.336 | 0.651 (0.609 to 0.695) |

- The probabilities are calibrated: in five equal groups of test issues, the average chance of being upheld is within 6 points of what
  happened. The test stories were looked at twice, before and after this correction. The correction was learned on validation stories.
- On the validation stories, TF-IDF with logistic regression reaches an AUC of 0.651, against 0.686 for this model. The difference is
  0.035 (-0.001 to 0.068), so its lead is likely but not proven.

## Limits

- **It is not legal advice.** Many individual predictions are wrong. Use the probabilities as a guide.
- **The stories were written by an LLM** (Amazon Nova 2 Lite) from the Ombudsman's reports. Real tenants may be harder to understand.
- The scores above use the Ombudsman's own names for the issues. With names written by an LLM, as in the demo, AUC is about 0.04 lower.
- It learned from stories of 50 words or more. Do not use it on shorter ones.
- It learned from cases that reached the Ombudsman. Most complaints never do, so they may turn out differently.
- It gives "severe" about 3% on average, when it happens in 1% of issues.
- Years in the story must be shifted so that the latest event is in 2025, as in training (`shift_years` in the project's code).
