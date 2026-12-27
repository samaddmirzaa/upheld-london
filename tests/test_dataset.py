"""Checks for the training table: right levels, honest split, nothing that gives away the answer."""
import pandas as pd

from upheld.dataset import build, clean_issue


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
    df = build(pd.DataFrame([decision('1', '2025-12-31', findings), decision('2', '2026-01-01', findings),
                             decision('3', '2026-03-01', findings)]))
    assert df.groupby('case_id')['split'].unique().map(list).tolist() == [['train'], ['val'], ['test']]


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