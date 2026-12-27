"""Work out which legal deadlines a social landlord in England has met or missed.

The rules were checked on 27 December 2026 against:
- the Housing Ombudsman's Complaint Handling Code (sections 6.2, 6.3, 6.11 and 6.14)
- Awaab's Law: the Hazards in Social Housing (Prescribed Requirements) (England) Regulations 2025, as amended in 2026
"""
from datetime import date, timedelta
from typing import NamedTuple

import numpy as np


class Rule(NamedTuple):
    duty: str
    start: str  # the event that starts the clock
    end: str  # the event that stops it
    days: int  # working days allowed


COMPLAINT_RULES = [
    Rule('acknowledge the complaint', 'complaint_made', 'complaint_acknowledged', 5),
    Rule('answer the complaint (stage 1)', 'complaint_acknowledged', 'stage_1_answer', 10),
    Rule('acknowledge the request for stage 2', 'stage_2_requested', 'stage_2_acknowledged', 5),
    Rule('give the final answer (stage 2)', 'stage_2_acknowledged', 'final_answer', 20),
]
HAZARD_RULES = [
    Rule('investigate the hazard', 'hazard_reported', 'hazard_investigated', 10),
    Rule('send a written summary of the investigation', 'hazard_investigated', 'summary_received', 3),
    Rule('make the home safe if the inspection found a serious danger', 'hazard_investigated', 'made_safe', 5),
]

CODE = "the Housing Ombudsman's Complaint Handling Code"
AWAAB = "Awaab's Law"

# A law only covers complaints and hazards that the landlord was told about from this date
CODE_STARTS = date(2024, 4, 1)
HAZARD_LAW_STARTS = {'emergency': date(2025, 10, 27), 'damp and mould': date(2025, 10, 27), 'other hazard': date(2026, 11, 30)}

# England and Wales, from www.gov.uk/bank-holidays. Add 2029 when it is published
BANK_HOLIDAYS = [
    '2024-01-01', '2024-03-29', '2024-04-01', '2024-05-06', '2024-05-27', '2024-08-26', '2024-12-25', '2024-12-26',
    '2025-01-01', '2025-04-18', '2025-04-21', '2025-05-05', '2025-05-26', '2025-08-25', '2025-12-25', '2025-12-26',
    '2026-01-01', '2026-04-03', '2026-04-06', '2026-05-04', '2026-05-25', '2026-08-31', '2026-12-25', '2026-12-28',
    '2027-01-01', '2027-03-26', '2027-03-29', '2027-05-03', '2027-05-31', '2027-08-30', '2027-12-27', '2027-12-28',
    '2028-01-03', '2028-04-14', '2028-04-17', '2028-05-01', '2028-05-29', '2028-08-28', '2028-12-25', '2028-12-26',
]


def result(duty, due, done, today):
    """One line of the report: when it was due, when it was done, and how late it is in working days."""
    late = max(0, int(np.busday_count(due, done or today, holidays=BANK_HOLIDAYS)))
    if (done or today) <= due:
        status = 'met' if done else 'not due yet'
    else:
        status = 'met late' if done else 'missed'
    return {'duty': duty, 'due': due, 'done': done, 'status': status, 'working_days_late': late}


def check(rules, events, today, weekend, chain):
    """Check each rule whose clock has started. With chain, a missing step counts as done on its own last day."""
    latest, results = dict(events), []
    for rule in rules:
        if rule.start in latest:
            due = np.busday_offset(latest[rule.start], rule.days, roll=weekend, holidays=BANK_HOLIDAYS).astype(date)
            if chain:
                latest.setdefault(rule.end, due)
            results.append(result(rule.duty, due, events.get(rule.end), today))
    return results


def find_deadlines(events, hazard=None, today=None):
    """All deadlines for a case. events maps names such as 'complaint_made' to dates; leave out what hasn't happened."""
    today = today or date.today()
    results = []
    if events.get('complaint_made', date.min) >= CODE_STARTS:
        # A complaint that arrives at the weekend counts as received on the next working day. The landlord can't gain time by
        # not acknowledging it, so the answer is due after both periods
        lines = check(COMPLAINT_RULES, events, today, weekend='forward', chain=True)
        results += [{**line, 'law': CODE} for line in lines]
    if hazard and events.get('hazard_reported', date.min) >= HAZARD_LAW_STARTS[hazard]:
        if hazard == 'emergency':
            due = events['hazard_reported'] + timedelta(days=1)
            lines = [result('make the emergency safe within 24 hours', due, events.get('made_safe'), today)]
        else:
            # Awaab's Law starts counting on the first working day after the report. What follows depends on what is found
            lines = check(HAZARD_RULES, events, today, weekend='backward', chain=False)
        results += [{**line, 'law': AWAAB} for line in lines]
    return results


def ombudsman_deadline(final_answer):
    """The last safe day to take the case to the Ombudsman, who needs it less than 12 months after the final answer."""
    return final_answer + timedelta(days=364)
