"""Parse every stored report into data/interim/decisions.parquet: one row per decision.

Usage: python -m upheld.decisions
"""
import gzip
import sqlite3
from pathlib import Path

import pandas as pd

from upheld.parsing import read_compensation, read_findings, read_header, split_sections

DATA = Path(__file__).resolve().parents[2] / 'data'
RAW_PATH = DATA / 'raw' / 'ombudsman.sqlite'
OUT_PATH = DATA / 'interim' / 'decisions.parquet'


def parse_report(url, title, blob):
    """One report as a row of the table."""
    sections = split_sections(gzip.decompress(blob).decode('utf-8'))
    layout, date = read_header(sections['header'])
    findings = read_findings(sections['decision'])
    return {
        'url': url,
        'title': title,
        'layout': layout,
        'date': date,
        'complaint': '\n'.join(sections['complaint']),
        'background': '\n'.join(sections['background']),
        'finding': [finding for finding, _ in findings],
        'issue': [issue for _, issue in findings],
        'compensation': read_compensation(sections['orders']),
    }


def main():
    con = sqlite3.connect(f'{RAW_PATH.as_uri()}?mode=ro', uri=True)
    reports = con.execute("SELECT url, title, main_html_gz FROM pages WHERE status = 'ok' ORDER BY rowid")
    df = pd.DataFrame([parse_report(*report) for report in reports])

    df['date'] = pd.to_datetime(df['date'], format='%d %b %Y', errors='coerce')
    df['case_id'] = df['title'].str.extract(r'\((\d{9})\)')
    df['landlord'] = df['title'].str.replace(r'\s*\([^)]*\)', '', regex=True).str.strip()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns='title').to_parquet(OUT_PATH, index=False)

    print(f'{len(df):,} decisions, {df["finding"].str.len().sum():,} findings')
    print(f'No date: {df["date"].isna().sum()}, no findings: {(df["finding"].str.len() == 0).sum()}')


if __name__ == '__main__':
    main()