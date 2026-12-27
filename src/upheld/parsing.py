"""Turn a stored report into clean fields."""
import re

from bs4 import BeautifulSoup

# HTML tags that hold one block of text
BLOCKS = ['h1', 'h2', 'h3', 'h4', 'p', 'li', 'td', 'th']

# Headings that start each section, in both layouts. 'other' is the Ombudsman's reasoning, never a model input
HEADINGS = {
    'complaint': r'the complaint|what the complaint is about',
    'background': r'background( and summary of events)?|summary of events|the complaint procedure',
    'decision': r'((our )?determinations?|our decisions?|jurisdiction(al)? (determination|decision))( \(.*\))?',
    'orders': r'orders?( and recommendations?)?|putting things right',
    'other': r'our approach|jurisdiction|scope.*|assessment.*|(summary of )?reasons|recommendations?'
             r'|our investigation|what we (found|have|did).*|learning',
}

# Day, month and year with no spaces. Only the first three letters of the month must be right ('Janurary')
DATE = re.compile(r'(3[01]|[12]\d|0?[1-9])(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*(20\d\d)')


def section_name(text):
    """The section a heading starts, or None if the text is not a heading."""
    for name, pattern in HEADINGS.items():
        if re.fullmatch(pattern, text.lower().strip(' :.')):
            return name


def split_sections(html):
    """Split a report into {section name: list of text lines}."""
    soup = BeautifulSoup(html, 'lxml')
    sections = {name: [] for name in ['header', *HEADINGS]}
    current = 'header'
    for tag in soup.find_all(BLOCKS):
        # Only the text that belongs to this tag, not to a list nested inside it
        own = [s for s in tag.find_all(string=True) if s.find_parent(BLOCKS) is tag]
        text = ' '.join(''.join(own).split())

        # Headings are never inside lists or tables
        name = None if tag.name == 'li' or tag.find_parent(['li', 'td']) else section_name(text)

        # 'The complaint' can reappear as a subheading inside the Ombudsman's assessment
        if name == 'complaint' and sections['complaint']:
            name = 'other'

        if name:
            current = name
        elif text:
            sections[current].append(text)
    return sections


def read_header(lines):
    """The layout ('old' or 'new') and the date, from the lines above the first heading."""
    header = re.sub(r'\s', '', ''.join(lines))
    layout = 'new' if 'CaseID' in header else 'old'
    match = DATE.search(header)
    return layout, ' '.join(match.groups()) if match else None

# How each finding is worded
FINDINGS = {
    'outside jurisdiction': r'jurisdiction|(may|will|can|did) ?not (be )?(consider|investigate)',
    'resolved with intervention': r'5[35] ?[.(]? ?c\b|(redress.*)?intervention',
    'reasonable redress': r'redress|reasonable remedy|5[35] ?[.(]? ?b\b',
    'no maladministration': r'\b(no|not)\b[^.]{0,30}(maladministration|service fail(ure|ing))',
    'severe maladministration': r'severe maladministration',
    'service failure': r'service fail(ure|ing)',
    'maladministration': r'maladministration',
}

# Everything around the issue: '... there was maladministration in the landlord's' [handling of the leak]
NOT_ISSUE = re.compile(
    r'^.*?(maladministration|service fail(ure|ing)|redress|reasonable remedy|satisfactorily resolve[sd])'
    r'(.*?opinion.*?resolve[sd]?)?\W*'
    r'((by|for|from|in|with|on|of|to|the|its|their|his|her|respect|relation|regards?|regarding|concerning|offered'
    r'|service failures?|(errors?|failures?|failings)(?= (in|of|identified))|identified|acknowledge|which'
    r'|resolve[sd]?|landlords?|landlord’s|complaints? (about|concerning)|satisfactorily)\s+)*'
    r'|,? satisfactorily.*$', re.I)

# The first amount after a word like 'pay'. Breakdown lines ('£50 for the delay') don't match, so nothing counts twice
PAYMENT = re.compile(r'(?:\bpays?\b|^paid|^offer|evidence.*has paid|payment of)[^£]*£ ?(\d[\d,]*(?:\.\d\d)?)', re.I)


def finding_level(line):
    """The finding a line states first, or None. Later words can belong to the issue ('... and the level of redress')."""
    starts = {level: match.start() for level, pattern in FINDINGS.items() if (match := re.search(pattern, line.lower()))}
    return min(starts, key=starts.get) if starts else None


def read_findings(lines):
    """List of (finding, issue) from the decision section."""
    findings = []
    lead = None
    for line in lines:
        # New layout: the findings end at 'We have made orders for the landlord to put things right'
        if re.match(r'we have (not )?made .{0,10}(order|recommendation)', line.lower()):
            break
        level = finding_level(line)

        # A line like 'There was maladministration in the landlord's:' applies to the lines after it
        if re.search(r'(:|landlord’s)\W*$', line):
            lead = level or lead
        elif level or lead:
            findings.append((level or lead, NOT_ISSUE.sub('', line)))
    return findings


def read_compensation(lines):
    """Total compensation ordered in £, or None if no payment is ordered."""
    amounts = [float(match[1].replace(',', '')) for line in lines if (match := PAYMENT.search(line))]
    return sum(amounts) if amounts else None