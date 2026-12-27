# Upheld

[![tests](https://github.com/samaddmirzaa/upheld-london/actions/workflows/tests.yml/badge.svg)](https://github.com/samaddmirzaa/upheld-london/actions/workflows/tests.yml)

**Has your Landlord Missed a Legal Deadline?** A Council or Housing Association Tenant describes a Problem. Upheld finds the Missed
Deadlines, Estimates how the Housing Ombudsman would Rule, shows Similar Cases with what they were Paid, and Drafts the Letter.

### [Try the Live Demo](https://huggingface.co/spaces/samaddmirzaa/upheld)

![The Report for a Tenant with a Leaking Ceiling](images/app.png)

It is built on 18,333 Published Decisions of the Housing Ombudsman, which covers Social Housing in England. On the Test Cases, the
Model does better for London Councils (AUC 0.80 on 430 Issues) than for all other Landlords (0.71).

## How it Works

```mermaid
flowchart LR
    A[Tenant's Story] --> B[LLM fills in a Form:<br>Problems, Hazard, Dates]
    B --> C{Tenant Confirms<br>the Facts}
    C -- Adds Something --> B
    C -- Right --> D[Deadlines: Tested Code<br>Chances: ModernBERT<br>Similar Cases: TF-IDF]
    D --> E[LLM Drafts<br>the Letter]
    E --> F{Tenant Approves}
    F -- Asks for a Change --> E
    F -- Right --> G[Letter to Send]
```

Each Job goes to the Simplest Tool that does it well. The LLM Reads and Writes. Dates and Laws are checked by Ordinary Code with Tests,
because they must be right every time. LangGraph Pauses the Workflow while it waits for the Tenant.

## Results

**Predicting the Finding from the Ombudsman's Account of the Facts.** 2,590 Issues decided from March 2026, all later than the Training
Data, used once.

| | AUC, Upheld or Not | Weighted Kappa, 4 Levels |
|---|---|---|
| Amazon Nova 2 Lite with a Prompt (1,000 of the Issues) | 0.550 | 0.016 |
| TF-IDF + Logistic Regression | 0.657 | 0.270 |
| **ModernBERT, Fine-Tuned** | **0.726** (0.704 to 0.745) | **0.380** (0.343 to 0.410) |

**Predicting it from a Tenant's own Words.** 300 Cases (681 Issues) from the same Period, retold by an LLM as a Tenant would.

| | AUC, Upheld or Not |
|---|---|
| **ModernBERT, Trained Further on 3,000 Retold Cases** | **0.651** (0.609 to 0.695) |

Brackets show 95% Confidence Intervals, Resampling whole Cases.

## What went Wrong, and what I Did

- **A Good Test Score hid a Failure.** On Tenants' Stories the first Model gave "Severe" a Chance of 34%, when it happens in 1% of
  Issues. Training on Retold Cases, with the Ombudsman's real Findings as Labels, fixed it.
- **Right on Average, Wrong for each Person.** The Least Likely Group was told 27% and 44% of them were Upheld. Temperature Scaling
  brought all five Groups within 6 Points.
- **The LLM Invented Dates.** It turned "in March" into 1 March, even when told NOT to. Code now keeps a Date only if the Tenant wrote
  that Day, or if it is from the last Week.
- **Newer wasn't Better.** TF-IDF found the right Case in the Top 5 for 81% of Stories, against 58% for the Embedding Model I tested.
- **An Unknown Date is NOT a Missed Deadline.** The first Version accused Landlords of Missing Deadlines when the Tenant simply hadn't
  given the Date. Now the App only says what the Facts Prove.

The [Notebooks](notebooks) show every Step, each ending with its Findings and Decisions.

## Limits

- It is a Demo, NOT Legal Advice, and it is often wrong about a single Case.
- The Tenants' Stories used for Training and Testing were written by an LLM. Real Tenants may be harder to understand.
- The Test Stories were looked at twice, before and after the Temperature Scaling.
- On Short Stories, ModernBERT's Lead over TF-IDF is Likely but NOT Proven: 0.035 AUC on Validation (-0.001 to 0.068).
- The Legal Rules were checked in December 2026: the Complaint Handling Code and Awaab's Law, with the Hazards added that November.

## Run it Yourself

You need Python 3.12 and AWS Credentials that can use Amazon Nova 2 Lite in London (`eu-west-2`).

```
git clone https://github.com/samaddmirzaa/upheld-london
cd upheld-london
pip install -e ".[train,assistant,app]" pytest
pytest
python app.py
```

The [Model](https://huggingface.co/samaddmirzaa/upheld-story-modernbert) and the Search Index download by themselves.

## What is Where

| | |
|---|---|
| `src/upheld/` | The Package: Parser, Dataset, Model, Training Loop, Search, Deadlines, Assistant and Workflow |
| `app.py` | The Gradio App |
| `notebooks/` | 16 Notebooks, from the Raw Data to the Finished Assistant |
| `tests/` | 40 Tests, run on every Push |
| `scraper/`, `scripts/` | Downloading the Decisions, Checking the Parser by Hand, Publishing the Model and the App |
| `gold/` | The Hand Check of the Parser: 60 Reports, 130 Findings, every Finding Level right |

**Built with** PyTorch, Hugging Face Transformers, scikit-learn, LangChain, LangGraph, Amazon Bedrock and Gradio.

The Decisions are Published by the [Housing Ombudsman](https://www.housing-ombudsman.org.uk). Their Text is NOT included here.
