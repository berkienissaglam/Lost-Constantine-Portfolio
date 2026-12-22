"""Presentation-only formatting for FULL DESCRIPTION; no copy generation."""
import re

INSTRUCTION = (
    '\nFULL DESCRIPTION formatting only: use exactly four emoji-led main headings. '
    'The opening headline starts with ONE simple obvious emoji fitting this product\'s main visual/theme/context. '
    'Do not overthink it or seek obscure emojis; reuse is fine. '
    'The remaining heading lines must be EXACTLY "📁 WHAT\'S INCLUDED", '
    '"🖼️ HOW TO PRINT & FRAME", and "✨ THE STORY BEHIND THE PIECE", in that order. '
    'Keep readable blank lines and paragraphs. No emojis in normal paragraphs or other description lines. '
    'Preserve all existing description tone, facts, interpretation, delivery wording, DPI, sizes and story quality. '
    'This presentation rule applies only to FULL DESCRIPTION, not any other listing field.\n'
)

# Simple pictographs plus optional presentation selector/skin tone. Complex
# emoji sequences are removed as a whole; ordinary text, dates, sizes, and
# punctuation (including multiplication signs) remain unchanged.
EMOJI = re.compile(
    r'(?:[\U0001F1E6-\U0001F1FF]{2}|[0-9#*]\ufe0f?\u20e3|'
    r'[\U0001F300-\U0001FAFF\u2600-\u27BF](?:\ufe0f|\ufe0e)?[\U0001F3FB-\U0001F3FF]?'
    r'(?:\u200d[\U0001F300-\U0001FAFF\u2600-\u27BF](?:\ufe0f|\ufe0e)?[\U0001F3FB-\U0001F3FF]?)*)'
)
FIXED = (('WHAT\'S INCLUDED', '📁 WHAT\'S INCLUDED'),
         ('HOW TO PRINT & FRAME', '🖼️ HOW TO PRINT & FRAME'),
         ('THE STORY BEHIND THE PIECE', '✨ THE STORY BEHIND THE PIECE'))


def fallback_emoji(analysis):
    """Use the recognized central subject, never a routing folder or SEO tag."""
    theme=' '.join(str(analysis.get(key,'')) for key in ('product_type','central_visual_hook')).casefold()
    for words,emoji in (
        (('magazine','editorial','newspaper','cover'),'📰'),
        (('military','soldier','uniform','sailor'),'🪖'),
        (('school','classroom','study','student'),'📚'),
        (('toast','celebration','party','celebrating'),'🥂'),
        (('architecture','building','monument'),'🏛️'),
        (('woodland','forest','mountain','tree','branches','waterside','seaside','beach'),'🌿'),
        (('portrait','person','people','child','woman','man'),'👤'),
    ):
        if any(re.search(r'\b'+re.escape(word)+r'\b',theme) for word in words):
            return emoji
    return '📷'


def format_description(text,analysis):
    """Normalize only emoji/heading presentation, preserving prose and spacing."""
    if not isinstance(text,str) or not text.strip():
        raise ValueError('Empty FULL DESCRIPTION')
    lines=text.splitlines(keepends=True)
    first=next(index for index,line in enumerate(lines) if line.strip())
    opening=lines[first].rstrip('\r\n')
    newline=lines[first][len(opening):]
    existing=EMOJI.match(opening)
    # Keep the model's simple product-specific choice. A compound/decorative
    # choice or missing prefix falls back to an obvious recognized theme.
    base=existing.group().replace('\ufe0f','').replace('\ufe0e','') if existing else ''
    simple=bool(len(base)==1 and (ord(base)>=0x1F300 or base in '❄☀☁☕⚓⚔✈✨'))
    emoji=existing.group() if simple else fallback_emoji(analysis)
    lines[first]=emoji+' '+EMOJI.sub('',opening).lstrip()+newline
    found=[]
    for index in range(first+1,len(lines)):
        line=lines[index]
        content=line.rstrip('\r\n')
        ending=line[len(content):]
        plain=EMOJI.sub('',content)
        matched=False
        for key,heading in FIXED:
            # Older heading suffixes are presentation labels, not delivery copy.
            if re.fullmatch(re.escape(key)+r'(?:\?)?(?:\s*\([^\n]*\))?',plain.strip()):
                lines[index]=heading+ending
                found.append(key)
                matched=True
                break
        if not matched:
            # Remove incidental decoration only; never rewrite the prose.
            lines[index]=plain+ending
    if found!=[key for key,_ in FIXED]:
        raise ValueError('FULL DESCRIPTION must contain each main section heading once, in order')
    result=''.join(lines)
    validate_description_format(result)
    return result


def validate_description_format(text):
    nonempty=[line for line in text.splitlines() if line.strip()]
    if not nonempty:
        raise ValueError('Empty FULL DESCRIPTION')
    first=EMOJI.match(nonempty[0])
    if not first or len(EMOJI.findall(nonempty[0]))!=1:
        raise ValueError('Opening description headline needs exactly one emoji')
    expected=[heading for _,heading in FIXED]
    if any(text.splitlines().count(heading)!=1 for heading in expected):
        raise ValueError('Description fixed emoji headings must occur exactly once')
    if len(EMOJI.findall(text))!=4:
        raise ValueError('Description emojis are allowed on the four headings only')
