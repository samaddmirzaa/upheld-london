"""Checks for the training table: right levels, honest split, nothing that gives away the answer."""
import pandas as pd

from upheld.dataset import build, clean_issue, shift_years


def decision(case_id, date, findings, complaint='The complaint is about a leak.'):
    """A made-up parsed decision. findings is a list of (finding, issue)."""
    return {'case_id': case_id, 'date': pd.Timestamp(date), 'layout': 'new', 'landlord': 'Example Homes',
            'complaint': complaint, 'background': 'The resident reported a leak.',
            'finding': [finding for finding, _ in findings], 'issue': [issue for _, issue in findings]}


def test_each_judged_finding_becomes_one_row():
    df = build(pd.DataFrame([decision('1', '2025-05-01', [
        ('no maladministration', 'a leak'), ('reasonable redress', 'a door'), ('service failure', 'a window'),
        ('maladministration', 'a roof'), ('severe maladministration', 'a wall'), ('outside jurisdiction', 'rent')])]))
    assert df['level'].tolist() == [0, 0, 1, 2, 3]


def test_split_follows_the_date_and_keeps_a_case_together():
    findings = [('maladministration', 'a leak'), ('service failure', 'a door')]
    dates = ['2022-12-31', '2023-01-01', '2025-12-31', '2026-01-01', '2026-03-01']
    df = build(pd.DataFrame([decision(str(i), date, findings) for i, date in enumerate(dates)]))
    splits = df.groupby('case_id')['split'].unique().map(list).tolist()
    assert splits == [['old'], ['train'], ['train'], ['val'], ['test']]


def test_unusable_issues_are_dropped():
    df = build(pd.DataFrame([decision('1', '2025-05-01', [
        ('maladministration', 'the complaint and the level of redress'), ('service failure', 'record keeping.'),
        ('reasonable redress', 'complaint'), ('no maladministration', 'landlord.'), ('maladministration', 'a leak')])]))
    assert df['issue'].tolist() == ['a leak']


def test_the_ombudsmans_own_words_are_removed_from_the_facts():
    complaint = 'The complaint is about a leak.\nThe Ombudsman has also considered the landlord’s complaint handling.'
    df = build(pd.DataFrame([decision('1', '2025-05-01', [('maladministration', 'a leak')], complaint)]))
    assert df['facts'][0] == 'The complaint is about a leak.\n\nThe resident reported a leak.'

def test_the_ombudsmans_verdict_is_removed_from_the_facts():
    complaint = 'The complaint is about a leak. We have found maladministration. The landlord offered £50.'
    df = build(pd.DataFrame([decision('1', '2025-05-01', [('maladministration', 'a leak')], complaint)]))
    assert df['facts'][0].startswith('The complaint is about a leak. The landlord offered £50.')

def test_issue_text_is_cleaned():
    assert clean_issue('The landlord’s handling of a leak; and') == 'handling of a leak'
    assert clean_issue('Handling of the resident’s associated complaint.') == 'complaint handling'
    assert clean_issue('Response to the complaint about noise.') == 'response to the complaint about noise'

def test_years_are_shifted_but_delays_and_amounts_are_not():
    text = 'Reported in May 2021, fixed in June 2022. New windows are planned for 2030. It paid £2000 under the Housing Act 1988.'
    assert shift_years(text, decided=2023) == (
        'Reported in May 2024, fixed in June 2025. New windows are planned for 2033. It paid £2000 under the Housing Act 1988.')