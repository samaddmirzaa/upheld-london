"""Find past decisions like a tenant's case, with how they ended and what was paid.

Usage: python -m upheld.precedents    (builds and saves the search index)
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from upheld.dataset import DECISIONS_PATH, ISSUES_PATH
from upheld.decisions import DATA

INDEX_PATH = DATA / 'models' / 'precedents.joblib'


def load_cases():
    """One row per decision from 2023 onwards. 'level' is the worst finding in the case."""
    issues = pd.read_parquet(ISSUES_PATH)
    cases = issues[issues['split'] != 'old'].groupby('case_id').agg(
        date=('date', 'first'), landlord=('landlord', 'first'), split=('split', 'first'),
        facts=('facts', 'first'), issues=('issue', list), level=('level', 'max'))
    return cases.merge(pd.read_parquet(DECISIONS_PATH, columns=['case_id', 'url', 'compensation']), on='case_id')


def build_index(cases):
    """Everything a search needs: the cases without their long texts, the fitted TF-IDF and one vector per case."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
    vectors = tfidf.fit_transform(cases['facts'])
    return cases.drop(columns='facts'), tfidf, vectors


def search(text, index, k=5):
    """The k past cases most similar to the text, best first."""
    cases, tfidf, vectors = index
    similarity = (vectors @ tfidf.transform([text]).T).toarray().ravel()
    return cases.assign(similarity=similarity).nlargest(k, 'similarity')


def main():
    index = build_index(load_cases())
    joblib.dump(index, INDEX_PATH, compress=3)
    print(f'{len(index[0]):,} cases, {INDEX_PATH.stat().st_size / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
