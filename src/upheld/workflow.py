"""The assistant's steps, joined with LangGraph: read the message, confirm the facts, check the case, write the letter."""
from datetime import date
from typing import NamedTuple, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from upheld.deadlines import AWAAB, find_deadlines, ombudsman_deadline
from upheld.precedents import search


class Stage(NamedTuple):
    purpose: str  # what the letter must do
    dates: list  # the dates that the deadlines need
    waiting_for: str = ''  # the duty that is certainly not done yet


# How far the formal complaint is. The tenant chooses it, because the LLM couldn't tell a reply from an answer to a complaint
STAGES = {
    'no complaint yet': Stage('make a formal complaint to the landlord', []),
    'waiting for the first answer': Stage(
        'ask the landlord to answer the complaint', ['complaint_made'], 'answer the complaint (stage 1)'),
    'first answer received': Stage('ask the landlord to take the complaint to stage 2', ['complaint_made', 'stage_1_answer']),
    'waiting for the final answer': Stage(
        'ask the landlord for its final answer', ['complaint_made', 'stage_2_requested'], 'give the final answer (stage 2)'),
    'final answer received': Stage('ask the Housing Ombudsman to investigate', ['final_answer']),
}
QUESTIONS = {
    'hazard_reported': 'On which day did you first tell your landlord about the danger?',
    'hazard_investigated': 'Has anyone come to inspect the danger? If so, on which day?',
    'summary_received': 'Did you get the result of the inspection in writing? If so, on which day?',
    'made_safe': 'Has it been made safe? If so, on which day?',
    'complaint_made': 'On which day did you make your formal complaint?',
    'stage_1_answer': 'On which day did you get the first answer to your complaint?',
    'stage_2_requested': 'On which day did you ask for stage 2?',
    'final_answer': 'On which day did you get the final answer?',
}
TELL_US_MORE = 'Can you tell us more? How long has it lasted, what did your landlord do, and how does it affect you?'
MIN_WORDS = 50  # the shortest story that the model was trained on


class State(TypedDict, total=False):
    message: str  # everything said so far, with our questions
    story: str  # only the tenant's words
    stage: str  # one of STAGES
    today: date
    case: dict
    report: dict
    letter: str
    changes: str


def questions(case, stage, story, message):
    """What we still need to ask. Each question is asked only once."""
    dates = list(STAGES[stage].dates)
    if case['hazard'] == 'emergency':
        dates += ['hazard_reported', 'made_safe']
    elif case['hazard'] != 'none':
        dates += ['hazard_reported', 'hazard_investigated']
        if 'hazard_investigated' in case:
            dates += ['summary_received', 'made_safe']
    asked = [QUESTIONS[name] for name in dates if name not in case]
    if len(story.split()) < MIN_WORDS:
        asked.append(TELL_US_MORE)
    return [question for question in asked if question not in message]


def proven(deadlines, case, stage):
    """A missing date may only be unknown. Keep a deadline if we know when it was met, or if we know that it wasn't."""
    return [line for line in deadlines
            if line['done'] or line['duty'] == STAGES[stage].waiting_for
            or (line['law'] == AWAAB and 'made_safe' not in case)]


def build_workflow(read_case, write_letter, chances, index):
    """The parts are passed in, so tests can use simple stand-ins for the LLM and the model."""

    def read(state):
        case = read_case.invoke({'message': state['message'], 'today': state['today']})
        return {'case': case.model_dump(exclude_none=True)}

    def confirm(state):
        """Stop and show the facts. An answer adds to the message and is read again. No answer means the facts are right."""
        asked = questions(state['case'], state['stage'], state['story'], state['message'])
        answer = interrupt({'case': state['case'], 'questions': asked})
        if not answer:
            return Command(goto='check')
        return Command(goto='read', update={
            'message': f'{state["message"]}\n\nQuestions: {" ".join(asked)}\nMy answer: {answer}',
            'story': f'{state["story"]}\n{answer}'})

    def check(state):
        """Our own code and model. No LLM."""
        case, stage, story, today = state['case'], state['stage'], state['story'], state['today']
        similar = search(story, index, k=300)
        paid = similar[(similar['level'] > 0) & similar['compensation'].notna()].head(20)['compensation']
        enough = case['issues'] and len(story.split()) >= MIN_WORDS
        hazard = None if case['hazard'] == 'none' else case['hazard']
        report = {
            'purpose': STAGES[stage].purpose,
            'deadlines': proven(find_deadlines(case, hazard, today), case, stage),
            'chances': dict(zip(case['issues'], chances(case['issues'], story, today.year))) if enough else {},
            'payments': paid.quantile([0.25, 0.75]).round().tolist(),
            'similar': similar.head(3)[['url', 'level', 'compensation']].to_dict('records'),
        }
        if 'final_answer' in case:
            report['ombudsman_deadline'] = ombudsman_deadline(case['final_answer'])
        return {'report': report, 'changes': ''}

    def write(state):
        missed = [f'- {line["duty"]} by {line["due"]:%d %B %Y}, under {line["law"]}: '
                  + (f'done late, on {line["done"]:%d %B %Y}' if line['done'] else 'still not done')
                  for line in state['report']['deadlines'] if line['status'] in ('missed', 'met late')]
        letter = write_letter.invoke({
            'purpose': state['report']['purpose'], 'today': state['today'], 'message': state['message'],
            'missed': '\n'.join(missed) or 'none', 'changes': state['changes']})
        return {'letter': letter}

    def review(state):
        """Stop until the tenant approves the letter. An answer is a change to make."""
        answer = interrupt({'letter': state['letter']})
        if not answer:
            return Command(goto=END)
        return Command(goto='write', update={'changes': f'Your last letter:\n{state["letter"]}\n\nChange this: {answer}'})

    graph = StateGraph(State)
    graph.add_node('read', read)
    graph.add_node('confirm', confirm, destinations=('read', 'check'))
    graph.add_node('check', check)
    graph.add_node('write', write)
    graph.add_node('review', review, destinations=('write', END))
    graph.add_edge(START, 'read')
    graph.add_edge('read', 'confirm')
    graph.add_edge('check', 'write')
    graph.add_edge('write', 'review')
    return graph.compile(checkpointer=InMemorySaver())
