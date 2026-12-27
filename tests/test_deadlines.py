"""Checks for the legal deadlines, worked out by hand on a calendar."""
from datetime import date

from upheld.deadlines import find_deadlines, ombudsman_deadline


def due_dates(events, **options):
    return [str(line['due']) for line in find_deadlines(events, **options)]


def test_bank_holidays_and_weekends_are_skipped():
    events = {'complaint_made': date(2025, 12, 10), 'complaint_acknowledged': date(2025, 12, 15),
              'stage_1_answer': date(2026, 1, 5)}
    assert due_dates(events) == ['2025-12-17', '2025-12-31']
    assert find_deadlines(events)[1]['working_days_late'] == 2


def test_without_an_acknowledgement_the_answer_is_due_after_both_periods():
    events = {'complaint_made': date(2026, 6, 1), 'stage_2_requested': date(2026, 6, 29)}
    assert due_dates(events) == ['2026-06-08', '2026-06-22', '2026-07-06', '2026-08-03']


def test_a_weekend_start_is_counted_the_way_each_law_says():
    saturday = date(2026, 6, 6)
    assert due_dates({'complaint_made': saturday})[0] == '2026-06-15'
    assert due_dates({'hazard_reported': saturday}, hazard='damp and mould')[0] == '2026-06-19'


def test_status_says_whether_the_duty_was_met():
    events = {'complaint_made': date(2026, 6, 1), 'complaint_acknowledged': date(2026, 6, 8), 'stage_1_answer': date(2026, 6, 24),
              'stage_2_requested': date(2026, 6, 25)}
    lines = find_deadlines(events, today=date(2026, 7, 3))
    assert [line['status'] for line in lines] == ['met', 'met late', 'missed', 'not due yet']
    assert [line['working_days_late'] for line in lines] == [0, 2, 1, 0]


def test_a_law_does_not_cover_what_was_reported_before_it_started():
    assert find_deadlines({'complaint_made': date(2024, 3, 31)}) == []
    assert find_deadlines({'hazard_reported': date(2025, 10, 26)}, hazard='damp and mould') == []
    assert find_deadlines({'hazard_reported': date(2026, 11, 29)}, hazard='other hazard') == []
    assert len(find_deadlines({'hazard_reported': date(2026, 11, 30)}, hazard='other hazard')) == 1


def test_repair_deadlines_start_only_after_the_investigation():
    events = {'hazard_reported': date(2026, 6, 1)}
    assert due_dates(events, hazard='damp and mould') == ['2026-06-15']
    events['hazard_investigated'] = date(2026, 6, 10)
    assert due_dates(events, hazard='damp and mould') == ['2026-06-15', '2026-06-15', '2026-06-17']


def test_an_emergency_must_be_safe_within_a_day_even_at_the_weekend():
    assert due_dates({'hazard_reported': date(2026, 6, 6)}, hazard='emergency') == ['2026-06-07']


def test_ombudsman_deadline_is_within_twelve_months():
    assert ombudsman_deadline(date(2026, 1, 15)) == date(2027, 1, 14)