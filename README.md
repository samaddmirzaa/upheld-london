# Upheld

[![tests](https://github.com/samaddmirzaa/upheld-london/actions/workflows/tests.yml/badge.svg)](https://github.com/samaddmirzaa/upheld-london/actions/workflows/tests.yml)

**Has your landlord missed a legal deadline?** A council or housing association tenant describes a problem. Upheld finds the missed
deadlines, estimates how the Housing Ombudsman would rule, shows similar cases with what they were paid, and drafts the letter.

### [Try the live demo](https://huggingface.co/spaces/samaddmirzaa/upheld)

![The report for a tenant with a leaking ceiling](images/app.png)

It is built on 18,333 published decisions of the Housing Ombudsman, which covers social housing in England. On the test cases, the
model does better for London councils (AUC 0.80 on 430 issues) than for all other landlords (0.71).

## How it works

```mermaid
flowchart LR
    A[Tenant's story] --> B[LLM fills in a form:<br>problems, hazard, dates]
    B --> C{Tenant confirms<br>the facts}
    C -- adds something --> B
    C -- right --> D[Deadlines: tested code<br>Chances: ModernBERT<br>Similar cases: TF-IDF]
    D --> E[LLM drafts<br>the letter]
    E --> F{Tenant approves}
    F -- asks for a change --> E
    F -- right --> G[Letter to send]
```

Each job goes to the simplest tool that does it well. The LLM reads and writes. Dates and laws are checked by ordinary code with tests,
because they must be right every time. LangGraph pauses the workflow while it waits for the tenant.

## Results

**Predicting the finding from the Ombudsman's account of the facts.** 2,590 issues decided from March 2026, all later than the training
data, used once.

| | AUC, upheld or not | Weighted kappa, 4 levels |
|---|---|---|
| Amazon Nova 2 Lite with a prompt (1,000 of the issues) | 0.550 | 0.016 |
| TF-IDF + logistic regression | 0.657 | 0.270 |
| **ModernBERT, fine-tuned** | **0.726** (0.704 to 0.745) | **0.380** (0.343 to 0.410) |

**Predicting it from a tenant's own words.** 300 cases (681 issues) from the same period, retold by an LLM as a tenant would.

| | AUC, upheld or not |
|---|---|
| **ModernBERT, trained further on 3,000 retold cases** | **0.651** (0.609 to 0.695) |

Brackets show 95% confidence intervals, resampling whole cases.

## What went wrong, and what I did

- **A good test score hid a failure.** On tenants' stories the first model gave "severe" a chance of 34%, when it happens in 1% of
  issues. Training on retold cases, with the Ombudsman's real findings as labels, fixed it.
- **Right on average, wrong for each person.** The least likely group was told 27% and 44% of them were upheld. Temperature scaling
  brought all five groups within 6 points.
- **The LLM invented dates.** It turned "in March" into 1 March, even when told not to. Code now keeps a date only if the tenant wrote
  that day, or if it is from the last week.
- **Newer wasn't better.** TF-IDF found the right case in the top 5 for 81% of stories, against 58% for the embedding model I tested.
- **An unknown date is not a missed deadline.** The first version accused landlords of missing deadlines when the tenant simply hadn't
  given the date. Now the app only says what the facts prove.

The [notebooks](notebooks) show every step, each ending with its findings and decisions.

## Limits

- It is a demo, not legal advice, and it is often wrong about a single case.
- The tenants' stories used for training and testing were written by an LLM. Real tenants may be harder to understand.
- The test stories were looked at twice, before and after the temperature scaling.
- On short stories, ModernBERT's lead over TF-IDF is likely but not proven: 0.035 AUC on validation (-0.001 to 0.068).
- The legal rules were checked in December 2026: the Complaint Handling Code and Awaab's Law, with the hazards added that November.

## Run it yourself

You need Python 3.12 and AWS credentials that can use Amazon Nova 2 Lite in London (`eu-west-2`).

```
git clone https://github.com/samaddmirzaa/upheld-london
cd upheld-london
pip install -e ".[train,assistant,app]" pytest
pytest
python app.py
```

The [model](https://huggingface.co/samaddmirzaa/upheld-story-modernbert) and the search index download by themselves.

## What is where

| | |
|---|---|
| `src/upheld/` | The package: parser, dataset, model, training loop, search, deadlines, assistant and workflow |
| `app.py` | The Gradio app |
| `notebooks/` | 16 notebooks, from the raw data to the finished assistant |
| `tests/` | 40 tests, run on every push |
| `scraper/`, `scripts/` | Downloading the decisions, checking the parser by hand, publishing the model and the app |
| `gold/` | The hand check of the parser: 60 reports, 130 findings, every finding level right |

**Built with** PyTorch, Hugging Face Transformers, scikit-learn, LangChain, LangGraph, Amazon Bedrock and Gradio.

The decisions are published by the [Housing Ombudsman](https://www.housing-ombudsman.org.uk). Their text is not included here.
