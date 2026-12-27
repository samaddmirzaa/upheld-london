"""Checks that the assistant asks, waits, loops and stops at the right moments. The LLM and the model are simple stand-ins."""
from datetime import date

import pandas as pd
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from upheld.assistant import Case, drop_guesses
from upheld.deadlines import COMPLAINT_RULES, find_deadlines
from upheld.precedents import build_index
from upheld.workflow import QUESTIONS, STAGES, build_workflow, proven, questions

STORY = 'Water leaks through my bedroom ceiling and the wall is black with mould. ' + 'It has been like this for a year. ' * 5
CONFIG = {'configurable': {'thread_id': 'test'}}


def start():
    """A workflow whose LLM finds the report date only if the message names it, and whose letter repeats its instructions."""
    def read_case(inputs):
        reported = date(2026, 11, 3) if '3 November' in inputs['message'] else None
        return Case(issues=['handling of a leak'], hazard='damp and mould', hazard_reported=reported)

    index = build_index(pd.DataFrame({
        'facts': ['The leak came through the ceiling.', 'The leak came from the roof.', 'The ceiling was black with mould.'],
        'url': ['a', 'b', 'c'], 'level': [2, 0, 1], 'compensation': [100.0, None, 300.0]}))
    workflow = build_workflow(RunnableLambda(read_case), RunnableLambda(lambda inputs: f'{inputs["missed"]} {inputs["changes"]}'),
                              lambda issues, story, year: [0.7 if '3 November' in story else 0.1], index)
    first = workflow.invoke(
        {'message': STORY, 'story': STORY, 'stage': 'no complaint yet', 'today': date(2026, 12, 14)}, CONFIG)
    return workflow, first['__interrupt__'][0].value


def test_a_missing_date_is_asked_for_and_the_answer_is_read():
    workflow, stop = start()
    assert stop['questions'] == [QUESTIONS['hazard_reported'], QUESTIONS['hazard_investigated']]
    stop = workflow.invoke(Command(resume='On 3 November. Nobody came.'), CONFIG)['__interrupt__'][0].value
    assert stop['case']['hazard_reported'] == date(2026, 11, 3) and stop['questions'] == []


def test_the_letter_names_the_missed_deadline_and_waits_for_approval():
    workflow, _ = start()
    workflow.invoke(Command(resume='On 3 November'), CONFIG)
    result = workflow.invoke(Command(resume=''), CONFIG)
    assert result['report']['chances'] == {'handling of a leak': 0.7}
    assert "investigate the hazard by 17 November 2026, under Awaab's Law: still not done" in result['letter']
    result = workflow.invoke(Command(resume='Make it shorter'), CONFIG)
    assert 'Change this: Make it shorter' in result['letter'] and '__interrupt__' in result
    assert '__interrupt__' not in workflow.invoke(Command(resume=''), CONFIG)


def test_an_unknown_date_is_not_called_a_missed_deadline():
    events = {'complaint_made': date(2026, 6, 1), 'stage_2_requested': date(2026, 8, 3)}
    lines = find_deadlines(events, today=date(2026, 12, 14))
    assert [line['status'] for line in lines] == ['missed'] * 4
    assert proven(lines, events, 'final answer received') == []
    waiting = proven(lines, events, 'waiting for the final answer')
    assert [line['duty'] for line in waiting] == ['give the final answer (stage 2)']
    hazard = find_deadlines({'hazard_reported': date(2026, 11, 3)}, 'damp and mould', date(2026, 12, 14))
    assert len(proven(hazard, {}, 'no complaint yet')) == 1
    assert proven(hazard, {'made_safe': date(2026, 11, 5)}, 'no complaint yet') == []


def test_each_stage_asks_for_its_own_dates():
    assert questions({'hazard': 'none'}, 'no complaint yet', STORY, STORY) == []
    asked = questions({'hazard': 'none'}, 'waiting for the final answer', STORY, STORY)
    assert asked == [QUESTIONS['complaint_made'], QUESTIONS['stage_2_requested']]
    assert {stage.waiting_for for stage in STAGES.values()} - {''} <= {rule.duty for rule in COMPLAINT_RULES}


def test_only_dates_that_the_tenant_named_are_kept():
    def kept(message, day):
        case = Case(issues=[], hazard='none', complaint_made=day)
        return drop_guesses({'case': case, 'message': message, 'today': date(2026, 12, 14)}).complaint_made is not None

    spellings = ['3 November', 'Nov. 3rd', 'the 3rd of November', '3/11/2026', '2026-11-03']
    assert all(kept(text, date(2026, 11, 3)) for text in spellings)
    assert not any(kept(text, date(2026, 11, 3)) for text in ['in November', '13 November', '23/11/2026', 'November 2026'])
    assert kept('I rang yesterday', date(2026, 12, 13))
    assert not kept('They will come on 20 December', date(2026, 12, 20))
