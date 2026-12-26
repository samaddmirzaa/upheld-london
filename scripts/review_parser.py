"""Check the parser by hand on 60 random reports. Verdicts are saved to gold/parser_review.csv.

Usage: python scripts/review_parser.py    (type q to stop; run it again to continue)
"""
import gzip
import sqlite3

import pandas as pd

from upheld.decisions import DATA, OUT_PATH, RAW_PATH
from upheld.parsing import split_sections

REVIEW_PATH = DATA.parent / 'gold' / 'parser_review.csv'
NOT_JUDGED = ['outside jurisdiction', 'resolved with intervention']  # never used for training, so not checked
QUESTIONS = {
    'missed': 'How many findings did it miss?',
    'wrong_finding': 'How many findings are wrong?',
    'wrong_issue': 'How many issue texts are wrong?',
    'wrong_date': 'Is the date wrong? (1 = yes)',
    'wrong_compensation': 'Is the compensation wrong? (1 = yes)',
}


def show(row, blob):
    """Print the report's own words, then what the parser read."""
    sections = split_sections(gzip.decompress(blob).decode('utf-8'))
    print('\n' + '=' * 100 + f'\n{row.url}\n\nREPORT SAYS')
    print('  Date:', sections['header'][-1])
    for line in sections['decision'] + [line for line in sections['orders'] if '£' in line]:
        print('  -', line)
    print('\nPARSER READ')
    print('  Date:', row.date)
    for finding, issue in zip(row.finding, row.issue):
        print(f'  - {finding.upper()}' + ('' if finding in NOT_JUDGED else f': {issue}'))
    print('  Compensation:', row.compensation)


def main():
    df = pd.read_parquet(OUT_PATH)
    sample = df.groupby('layout').sample(30, random_state=0).sample(frac=1, random_state=0)
    done = set(pd.read_csv(REVIEW_PATH)['url']) if REVIEW_PATH.exists() else set()
    REVIEW_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(f'{RAW_PATH.as_uri()}?mode=ro', uri=True)

    for i, row in enumerate(sample.itertuples(), 1):
        if row.url in done:
            continue
        show(row, con.execute('SELECT main_html_gz FROM pages WHERE url = ?', (row.url,)).fetchone()[0])
        answer = input(f'\n[{i}/60] All correct? Enter = yes, n = no, q = stop: ')
        if answer == 'q':
            break
        errors = {name: int(input(f'  {question} [0] ') or 0) if answer == 'n' else 0
                  for name, question in QUESTIONS.items()}
        verdict = {'url': row.url, 'layout': row.layout,
                   'findings': sum(finding not in NOT_JUDGED for finding in row.finding), **errors}
        pd.DataFrame([verdict]).to_csv(REVIEW_PATH, mode='a', header=not REVIEW_PATH.exists(), index=False)


if __name__ == '__main__':
    main()