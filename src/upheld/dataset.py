"""Build data/processed/issues.parquet, the training table: one row per complaint issue.

Usage: python -m upheld.dataset
"""
import re

import pandas as pd

from upheld.decisions import DATA
from upheld.decisions import OUT_PATH as DECISIONS_PATH

ISSUES_PATH = DATA / 'processed' / 'issues.parquet'

# What the model predicts. Findings that are not listed were never judged, so they are left out
LEVELS = {
    'no maladministration': 0,
    'reasonable redress': 0,
    'service failure': 1,
    'maladministration': 2,
    'severe maladministration': 3,
}

# Decisions before VAL_START train the model, the next two months tune it, and the rest are the final test
VAL_START, TEST_START = '2026-01-01', '2026-03-01'

# Issues that can't be used: they contain the finding, name no issue ('landlord'), or are only raised by the Ombudsman
UNUSABLE = r'maladministration|service fail|redress|record[- ]?keeping|information management|^landlord$'

# The many ways to say 'complaint handling'. The wording hints at the finding, so all of them become the same issue
COMPLAINT_HANDLING = re.compile(
    r'(handling of |response to )?(the |his |her |their |resident’s |associated |formal |related |subsequent )*'
    r'complaints?( handling)?')

# 'The Ombudsman has also considered the landlord's complaint handling.' A tenant would never write this
ADDED_BY_OMBUDSMAN = re.compile(
    r'\b(the ombudsman|we|(this|the) (service|investigation|report))\b.*\b(consider|investigat|assess|address|look|finding)'
    r'|also been considered', re.I)

# Sentences in the facts where the Ombudsman states a finding: 'We have found maladministration.'
VERDICT = re.compile(r'maladministration|\bwe (have )?f(ou|i)nd\b', re.I)

def clean_issue(text):
    """'The landlord’s handling of a leak; and' -> 'handling of a leak'."""
    text = re.sub(r'^(the )?(landlord’s|its) ', '', text.lower())
    text = re.sub(r'[\s.,;:]+(and|or)?[\s.,;:]*$', '', text)
    return 'complaint handling' if COMPLAINT_HANDLING.fullmatch(text) else text


def drop_sentences(text, pattern):
    """Remove every sentence that matches the pattern."""
    return re.sub(r'[^.\n]+\.?', lambda sentence: '' if pattern.search(sentence[0]) else sentence[0], text)


def build(decisions):
    """One row per judged issue, with its level, clean text and split."""
    df = decisions.dropna(subset='date')
    facts = [drop_sentences(complaint, ADDED_BY_OMBUDSMAN) + '\n' + background
             for complaint, background in zip(df['complaint'], df['background'])]
    df = df.assign(facts=[drop_sentences(text, VERDICT).strip() for text in facts])
    df = df.explode(['finding', 'issue'], ignore_index=True)
    df['level'] = df['finding'].map(LEVELS)

    # 'Redress resolves the complaint' settles the whole case, so it doesn't say which issue it is about
    whole_case = (df['finding'] == 'reasonable redress') & df['issue'].str.fullmatch(r'complaint\W*', case=False, na=False)
    df = df[df['level'].notna() & ~whole_case].astype({'level': int})

    df['issue'] = df['issue'].map(clean_issue)
    df = df[~df['issue'].str.contains(UNUSABLE)]

    df['split'] = 'train'
    df.loc[df['date'] >= VAL_START, 'split'] = 'val'
    df.loc[df['date'] >= TEST_START, 'split'] = 'test'
    return df[['case_id', 'date', 'layout', 'landlord', 'issue', 'facts', 'level', 'split']].reset_index(drop=True)

def main():
    df = build(pd.read_parquet(DECISIONS_PATH))
    ISSUES_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ISSUES_PATH, index=False)
    print(f'{len(df):,} issues from {df["case_id"].nunique():,} decisions')
    print(pd.crosstab(df['split'], df['level']))


if __name__ == '__main__':
    main()