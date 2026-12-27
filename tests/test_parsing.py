"""Checks for the parser, on small made-up reports that copy the real wording."""
import pytest

from upheld.parsing import read_compensation, read_findings, read_header, split_sections

OLD_REPORT = """
<h1>Example Homes (202200001)</h1>
<p>REPORT</p><p>COMPLAINT 202200001</p><p>Example Homes</p><p><span>2</span><span>7 May 2025</span></p>
<p>Our approach</p><p>We decide what is fair.</p>
<p>The complaint</p>
<ol><li>The complaint is about the landlord’s handling of:<ol><li>a leak</li><li>the complaint</li></ol></li></ol>
<p>Background</p><p>The resident reported a leak in May 2024.</p>
<p>Assessment and findings</p><p>The landlord took too long.</p>
<p>The complaint</p><p>We have found service failure in the complaint handling.</p>
<p>Determination</p><p>There was maladministration in the landlord’s handling of the leak.</p>
<p>Orders</p><p>Pay the resident £200.</p>
"""


def test_sections_hold_the_right_text():
    sections = split_sections(OLD_REPORT)
    assert sections['complaint'] == ['The complaint is about the landlord’s handling of:', 'a leak', 'the complaint']
    assert sections['background'] == ['The resident reported a leak in May 2024.']
    assert sections['decision'] == ['There was maladministration in the landlord’s handling of the leak.']
    assert sections['orders'] == ['Pay the resident £200.']


def test_reasoning_never_reaches_the_facts():
    sections = split_sections(OLD_REPORT)
    facts = ' '.join(sections['complaint'] + sections['background'])
    assert 'too long' not in facts
    assert 'service failure' not in facts


def test_header_gives_layout_and_date():
    assert read_header(split_sections(OLD_REPORT)['header']) == ('old', '27 May 2025')
    assert read_header(['Decision', 'Case ID', '202500001', 'Date', '3 March 2026']) == ('new', '3 Mar 2026')

def test_plural_decision_heading_keeps_findings_out_of_the_facts():
    sections = split_sections('<p>What the complaint is about</p><ol><li>A leak.</li></ol>'
                              '<p>Our decisions (determinations)</p><ol><li>We found service failure.</li></ol>')
    assert sections['complaint'] == ['A leak.']
    assert sections['decision'] == ['We found service failure.']

def test_the_title_decision_is_part_of_the_header():
    sections = split_sections('<p>Decision</p><table><tr><td>Case ID</td><td>202500001</td></tr>'
                              '<tr><td>Date</td><td>5 March 2026</td></tr></table><p>Background</p>')
    assert read_header(sections['header']) == ('new', '5 Mar 2026')

def test_misspelt_month_is_read_and_missing_day_is_not():
    assert read_header(['Example Homes', '13 Janurary 2022']) == ('old', '13 Jan 2022')
    assert read_header(['Example Homes', 'February 2023']) == ('old', None)


@pytest.mark.parametrize('line, finding', [
    ('There was no maladministration in the landlord’s handling of the leak.', 'no maladministration'),
    ('There was severe maladministration in the landlord’s handling of the leak.', 'severe maladministration'),
    ('There was maladministration in the landlord’s handling of the leak.', 'maladministration'),
    ('There was service failure in the landlord’s handling of the leak.', 'service failure'),
    ('There was reasonable redress in the landlord’s handling of the leak.', 'reasonable redress'),
])
def test_each_finding_is_recognised_and_removed_from_the_issue(line, finding):
    assert read_findings([line]) == [(finding, 'handling of the leak.')]

def test_we_have_made_a_finding_is_not_the_end_of_the_findings():
    lines = ['We have made a finding of service failure in the landlord’s handling of the leak.', 'We have not made any orders.']
    assert read_findings(lines) == [('service failure', 'handling of the leak.')]

def test_a_finding_word_inside_the_issue_is_ignored():
    line = 'There was maladministration in the landlord’s handling of the complaint and the level of redress.'
    assert read_findings([line]) == [('maladministration', 'handling of the complaint and the level of redress.')]

def test_introductory_line_applies_to_the_lines_below():
    lines = ['We found:', 'There was maladministration in the landlord’s:', 'Handling of the leak.', 'Record keeping.',
             'We have made orders for the landlord to put things right.']
    assert read_findings(lines) == [('maladministration', 'Handling of the leak.'),
                                    ('maladministration', 'Record keeping.')]

def test_a_list_inside_a_list_keeps_the_finding():
    lines = ['There was reasonable redress in the landlord’s:', 'Handling of repairs, including:', 'Damp.', 'Windows.']
    assert read_findings(lines) == [('reasonable redress', 'Damp.'), ('reasonable redress', 'Windows.')]

def test_redress_wording_is_removed_from_the_issue():
    line = 'The landlord made an offer of redress which satisfactorily resolved the errors in its handling of the leak.'
    assert read_findings([line]) == [('reasonable redress', 'handling of the leak.')]

def test_compensation_does_not_count_the_breakdown_twice():
    assert read_compensation(['Pay the resident £1,450, made up of:', '£1,400 for the leak.', '£50 for the delay.']) == 1450
    assert read_compensation(['Pay £50 for the delay.', 'Pay £75 for the complaint handling.']) == 125
    assert read_compensation(['Pay the resident £300.', 'If the landlord has paid £50 already, it may deduct this.']) == 300
    assert read_compensation(['Offer the resident compensation of £500.']) == 500
    assert read_compensation(['Apologise to the resident.']) is None