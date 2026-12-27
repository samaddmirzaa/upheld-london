"""Upheld: a Web Page where a Tenant describes a Problem and gets a Report and a Letter."""
from collections import Counter
from datetime import date
from uuid import uuid4

import gradio as gr
import joblib
import spaces
import torch
from huggingface_hub import hf_hub_download
from langgraph.types import Command

from upheld.assistant import case_reader, get_llm, letter_writer
from upheld.model import FindingModel, chances
from upheld.workflow import build_workflow

MODEL = 'samaddmirzaa/upheld-story-modernbert'  # on the Hugging Face Hub, with the search index
MIN_WORDS = 20  # with less than this, the AI fills the letter with things the tenant never said
DAILY_LIMIT = 200  # button clicks for all visitors together, so that nobody can run up the AWS bill
STAGES = [  # what the tenant sees, and the name that workflow.py knows. The second one must not change
    ("I haven't made a Formal Complaint", 'no complaint yet'),
    ("I Complained and I'm Waiting for the First Answer", 'waiting for the first answer'),
    ('I got the First Answer (Stage 1)', 'first answer received'),
    ("I asked for Stage 2 and I'm Waiting", 'waiting for the final answer'),
    ('I got the Final Answer (Stage 2)', 'final answer received'),
]
LEVELS = ['Not Upheld', 'Service Failure', 'Maladministration', 'Severe Maladministration']

INTRO = """# Upheld
**Has your Landlord Missed a Legal Deadline? Describe the Problem, and get a Report and a Letter to send.**

For Tenants of Councils and Housing Associations in England. This is a Demo, NOT Legal Advice.

Kindly leave out Names and Addresses. Your words are sent to an AI Model on Amazon Web Services. This Demo deletes them about
an hour after you close the page."""

EMERGENCY = """### This sounds Urgent
If anyone is in Danger, call **999**. If you smell Gas, call **0800 111 999**. Phone your Landlord's Emergency Line now.
Don't wait for a Letter."""

device = 'cuda' if torch.cuda.is_available() else 'cpu'
models = {name: FindingModel.from_pretrained(MODEL, strict=True).to(name) for name in {'cpu', device}}
index = joblib.load(hf_hub_download(MODEL, 'precedents.joblib'))
clicks = Counter()


@spaces.GPU(duration=10)  # Hugging Face lends a GPU for this function only. On other computers this line does nothing
def gpu_chances(issues, story, year):
    return chances(models[device], issues, story, year)


def case_chances(issues, story, year):
    """Visitors who aren't signed in to Hugging Face often have no GPU time left. A story this short also runs well on the CPU."""
    try:
        return gpu_chances(issues, story, year)
    except Exception:
        return chances(models['cpu'], issues, story, year)


workflow = build_workflow(case_reader(get_llm()), letter_writer(get_llm()), case_chances, index)


def capital(text):
    """Only the first letter becomes a capital: 'handling of a leak' -> 'Handling of a leak'."""
    return text[:1].upper() + text[1:]


def written(day):
    """A date without a zero in front: 2 November 2026."""
    return f'{day.day} {day:%B %Y}'


def show_facts(facts):
    """What the assistant understood, and what it still wants to know."""
    case = facts['case']
    lines = [EMERGENCY] if case['hazard'] == 'emergency' else []
    lines += ['### Is this Right?', '**Problems:** ' + '; '.join(capital(issue) for issue in case['issues'] or ['none found'])]
    lines += [f'**{name.replace("_", " ").title()}:** {written(day)}' for name, day in case.items() if isinstance(day, date)]
    if facts['questions']:
        lines += ['### Please Tell Us', '\n'.join(f'- {question}' for question in facts['questions'])]
    return '\n\n'.join(lines)


def show_report(report):
    """The deadlines, the chances and the similar cases, in plain words."""
    lines = ['### Legal Deadlines']
    if report['deadlines']:
        lines.append('\n'.join(['| Your Landlord had to | By | Result | Rule |', '|---|---|---|---|'] + [
            f'| {capital(line["duty"])} | {written(line["due"])} | '
            + (f'{line["status"].split()[0].title()}, {line["working_days_late"]} Working Days Late' if line['working_days_late']
               else line['status'].title())
            + f' | {capital(line["law"])} |'
            for line in report['deadlines']]))
        lines.append('"Missed" is only right if your Landlord did not tell you that it needed more time.')
    else:
        lines.append('We found no Deadline that we can check with these Facts.')
    if 'ombudsman_deadline' in report:
        lines.append(f'**Go to the Housing Ombudsman by {written(report["ombudsman_deadline"])}.** Later may be too late.')

    if report['chances']:
        lines += ['### If the Ombudsman Investigates', '\n'.join(
            f'- **{capital(issue)}:** about {5 * round(chance * 20)} in 100 Cases like this are decided against the Landlord'
            for issue, chance in report['chances'].items())]
        lines.append('This is an Estimate from past Decisions, NOT a Promise. It is often wrong for a single Case.')

    low, high = report['payments']
    lines += ['### Similar Cases', f'Half of the Similar Upheld Cases were paid between £{low:,.0f} and £{high:,.0f}.']
    for case in report['similar']:
        *landlord, number = case['url'].rstrip('/').split('/')[-1].split('-')
        paid = f', £{case["compensation"]:,.0f}' if case['compensation'] > 0 else ''
        lines.append(f'- [{" ".join(landlord).title()}, Case {number}]({case["url"]}): {LEVELS[case["level"]]}{paid}')
    lines.append('These are Examples. How they ended says nothing about how yours will end.')
    return '\n\n'.join(lines)


def show(result):
    """Fill the page: the facts to confirm, or the report with the letter."""
    stop = result['__interrupt__'][0].value if '__interrupt__' in result else {}
    if 'case' in stop:
        return {facts_box: gr.update(visible=True), facts: show_facts(stop), answer: '', report_box: gr.update(visible=False)}
    return {facts_box: gr.update(visible=False), report_box: gr.update(visible=True), report: show_report(result['report']),
            letter: result['letter'], change: '', change_box: gr.update(visible=bool(stop)), done: gr.update(visible=not stop)}


def run(step, thread):
    """One step of the workflow for this visitor, if today's limit isn't reached."""
    today = date.today()
    clicks[today] += 1
    if clicks[today] > DAILY_LIMIT:
        raise gr.Error('This Demo has reached its limit for today. Please come back tomorrow.')
    return show(workflow.invoke(step, {'configurable': {'thread_id': thread}}))


def begin(story, stage, old_thread):
    if len(story.split()) < MIN_WORDS:
        raise gr.Error(f'Please tell us more about the Problem, in at least {MIN_WORDS} words.')
    workflow.checkpointer.delete_thread(old_thread)
    new_thread = uuid4().hex
    return {thread: new_thread, **run({'message': story, 'story': story, 'stage': stage, 'today': date.today()}, new_thread)}


def reply(text, thread):
    """An answer to the questions, or a change to the letter."""
    if not text.strip():
        raise gr.Error('Please type something first, or use the other Button.')
    return run(Command(resume=text), thread)


def accept(thread):
    """The facts are right, or the letter is approved."""
    return run(Command(resume=''), thread)


with gr.Blocks(title='Upheld') as app:
    thread = gr.State('', delete_callback=workflow.checkpointer.delete_thread)
    gr.Markdown(INTRO)
    story = gr.Textbox(
        label='What is the Problem?', lines=7, max_length=3000,
        placeholder='What is wrong? How long has it lasted? What did your Landlord do? How does it affect you?')
    stage = gr.Radio(STAGES, value='no complaint yet', label='How far is your Formal Complaint?')
    start = gr.Button('Check my Case', variant='primary')

    with gr.Column(visible=False) as facts_box:
        facts = gr.Markdown()
        answer = gr.Textbox(label='Add or Correct Something', max_length=1000)
        with gr.Row():
            send = gr.Button('Send')
            right = gr.Button('The Facts are Right', variant='primary')

    with gr.Column(visible=False) as report_box:
        report = gr.Markdown()
        letter = gr.Textbox(label='Your Letter', lines=18, buttons=['copy'], interactive=False)
        gr.Markdown('**Check every Sentence before you Send it.** An AI wrote it from your words, and it can make Mistakes.')
        with gr.Column() as change_box:
            change = gr.Textbox(label='What should Change?', max_length=1000)
            with gr.Row():
                rewrite = gr.Button('Change the Letter')
                approve = gr.Button('The Letter is Right', variant='primary')
        done = gr.Markdown('### Done. Copy your Letter, fill in the [Brackets] and Send it.', visible=False)

    page = [thread, facts_box, facts, answer, report_box, report, letter, change, change_box, done]
    start.click(begin, [story, stage, thread], page)
    send.click(reply, [answer, thread], page)
    rewrite.click(reply, [change, thread], page)
    gr.on([right.click, approve.click], accept, thread, page)

if __name__ == '__main__':
    app.launch(theme=gr.themes.Soft(font=['system-ui', 'sans-serif']), footer_links=[], run_history=False)