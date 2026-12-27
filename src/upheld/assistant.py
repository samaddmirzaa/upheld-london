"""The assistant that helps a tenant with a case"""
import re
from datetime import date
from typing import Annotated, Literal

from langchain_aws import ChatBedrockConverse
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, BeforeValidator, Field


def full_date(value):
    """An answer such as 'unknown' or '2026-03' counts as no date."""
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


FullDate = Annotated[date | None, BeforeValidator(full_date)]


# The dates have the same names as in deadlines.py
class Case(BaseModel):
    """The facts of a tenant's case."""
    issues: list[str] = Field(description='each separate problem in 4 to 12 words, starting with "handling of" or "response to"')
    hazard: Literal['none', 'emergency', 'damp and mould', 'other hazard']
    stage: Literal['no complaint yet', 'waiting for the first answer', 'first answer received', 'waiting for the final answer',
                   'final answer received'] = Field(description='how far the formal complaint is')
    hazard_reported: FullDate = Field(None, description='the landlord was first told about the hazard')
    hazard_investigated: FullDate = Field(None, description='the landlord, a surveyor or an inspector looked at the hazard')
    summary_received: FullDate = Field(None, description='the tenant received the written result of that inspection')
    made_safe: FullDate = Field(None, description='the hazard was made safe')
    complaint_made: FullDate = Field(None, description='the tenant made a formal complaint, not just a report')
    complaint_acknowledged: FullDate = Field(None, description='the landlord confirmed that it had received the complaint')
    stage_1_answer: FullDate = Field(None, description='the first answer to the complaint')
    stage_2_requested: FullDate = Field(None, description='the tenant asked for stage 2, a second look at the complaint')
    stage_2_acknowledged: FullDate = Field(None, description='the landlord confirmed that it had received the stage 2 request')
    final_answer: FullDate = Field(None, description='the final answer, at stage 2')


CASE_PROMPT = ChatPromptTemplate([
    ('system', '''You fill in a form from the message of a tenant of a social landlord in England. Today is {today:%A %d %B %Y}.
Only use what the tenant says.

Issues: describe each separate problem in 4 to 12 words, the way the Housing Ombudsman does, such as "handling of a leak from the
roof and repairs to the bathroom ceiling" or "response to reports of asb by a neighbour". Leave out how the landlord dealt with
the complaint itself, because that is checked separately.

Hazard:
- emergency: a danger that can't wait a day, such as a gas leak, bare wires, no water or a front door that won't lock
- damp and mould
- other hazard: a danger from cold, heat, falls, fire, electrics, a weak structure, pests or poor hygiene
- none: anything else

Stage: reporting a problem is not a complaint. A complaint starts when the tenant says they complained formally or in writing.
"First answer" means stage 1. "Waiting for the final answer" means that the tenant has asked for stage 2.

Dates:
- Fill in a date only if the tenant gives the exact day, or if you can work it out from today, as with "yesterday".
- Leave it empty if you only know the month, the year or how long ago it was. Never guess.
- Only fill in what has already happened, not what is planned.
- 3/11/2026 is 3 November. If the year is missing, take the latest one that is not in the future.'''),
    ('human', '{message}')])


def get_llm():
    """Amazon Nova 2 Lite on AWS Bedrock. Change the model here."""
    return ChatBedrockConverse(model='global.amazon.nova-2-lite-v1:0', region_name='eu-west-2', temperature=0)


def said(day, message):
    """Whether the message names this day, such as 3 November, November 3rd or 3/11."""
    number, month = rf'\b0?{day.day}(?:st|nd|rd|th)?', f'{day:%b}'
    return re.search(rf'{number}(?: of)? {month}|{month}[a-z]* {number}\b|{number}[/.-]0?{day.month}\b', message, re.IGNORECASE)


def drop_guesses(filled):
    """LLMs turn "in March" into 1 March. Keep a date only if the tenant named it or if it is from the last week."""
    case, message, today = filled['case'], filled['message'], filled['today']
    dates = {name: value for name, value in case if isinstance(value, date)}
    guesses = {name: None for name, day in dates.items() if not said(day, message) and not 0 <= (today - day).days <= 7}
    return case.model_copy(update=guesses)


def case_reader(llm):
    """{message, today} -> a filled-in Case."""
    form = CASE_PROMPT | llm.with_structured_output(Case).with_retry(stop_after_attempt=5)
    return RunnablePassthrough.assign(case=form) | drop_guesses


LETTER_PROMPT = ChatPromptTemplate([
    ('system', '''You write a letter for a tenant in England. The letter must {purpose}. Today is {today:%d %B %Y}.

- Use only what the tenant says and the deadlines you are given. Do not add facts, dates, laws or amounts of money.
- Say what is wrong, how it affects the tenant, which deadlines were missed and under which rules, and what should happen now.
- If no deadlines are given, do not mention deadlines.
- Be polite, plain and firm. Use fewer than 250 words.
- Write [your name], [your address] and [landlord's name] where they belong.
- Answer with the letter only.'''),
    ('human', '''What the tenant says:
{message}

Deadlines the landlord missed:
{missed}

{changes}''')])


def letter_writer(llm):
    """{purpose, today, message, missed, changes} -> the text of the letter."""
    return (LETTER_PROMPT | llm | StrOutputParser()).with_retry(stop_after_attempt=5)
