"""Internal emphasis metadata and the fixed, renderer-owned quality signature."""
import hashlib
import json
from pathlib import Path
import re

QUALITY_SIGNATURE = 'MASTERED AT 600 DPI • HIGH-RESOLUTION DIGITAL FILE'
EMPHASIS_WEIGHT = 600
SIGNATURE_STYLE = {'size_px':32,'weight':600,'tracking_px':2,'top_px':1662}


def validate_emphasis(body,phrases):
    normalized=' '.join(body.split())
    if not isinstance(phrases,list) or not 1<=len(phrases)<=3:
        raise ValueError('Story emphasis requires 1–3 short exact phrases')
    ranges=[]
    for phrase in phrases:
        if not isinstance(phrase,str) or not phrase.strip() or phrase!=' '.join(phrase.split()):
            raise ValueError('Emphasis phrases must be plain, normalized text')
        if len(phrase.split())>6 or '**' in phrase or '__' in phrase:
            raise ValueError('Emphasis must be a short phrase, not markup or a sentence')
        start=normalized.find(phrase)
        if start<0:
            raise ValueError(f'Emphasis is not present verbatim in the story: {phrase!r}')
        end=start+len(phrase)
        if any(start<right and end>left for left,right in ranges):
            raise ValueError('Emphasis phrases overlap or duplicate one another')
        ranges.append((start,end))
    words=sum(len(phrase.split()) for phrase in phrases)
    total=len(normalized.split())
    if words>=total or words>max(3,int(total*.25)):
        raise ValueError('Too much story text is emphasized')
    return ranges


def select_emphasis(headline,body):
    """Conservative fallback for older plain-text cards without AI metadata.

    Prefer literal dates, qualified roles, named context, and expressive visual
    phrases. No invented historical detail or generic random-noun bolding.
    """
    text=' '.join(body.split())
    candidates=[]
    patterns=(
        r'\bc\.\s+\d{4}s\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b(?:18|19|20)\d{2}(?:[–-]\d{2,4})?\b',
        r'\b(?:most likely|likely|probably)\s+(?:serving as\s+)?(?:an?\s+)?(?:instructor(?: or (?:training )?staff member)?|(?:training )?staff member|officer|soldier)\b',
        r'\b(?:quiet|shared|playful|composed|striking|warm|contrasting)\s+(?:authority|intensity|concentration|celebration|portrait|expressions|gestures|smile|discovery)\b',
        r'\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+){0,2}\b',
    )
    stop={'This','The','His','Her','Their','Behind','Beneath','Estimated','Dated','Featuring','Digitally','With','Its','One','Two','Three','Four','Five','A','An'}
    for pattern_index,pattern in enumerate(patterns):
        for match in re.finditer(pattern,text):
            phrase=match.group()
            if phrase in stop or phrase in headline.split() and len(phrase)<4:
                continue
            if pattern_index==3 and (match.start()==0 or text[:match.start()].rstrip().endswith(('.', '!', '?'))):
                continue  # capitalization alone at a sentence start is not a name
            candidates.append(phrase)
    selected=[]
    for phrase in candidates:
        try:
            validate_emphasis(text,selected+[phrase])
        except ValueError:
            continue
        selected.append(phrase)
        if len(selected)==3:
            return selected
    if selected:
        return selected
    # A short opening action/image is safer than inventing context for a sparse
    # source. Never emphasize the whole paragraph, even on unusually short copy.
    words=text.split()
    if len(words)<2:
        raise ValueError('Story too short for selective emphasis without bolding the whole body')
    start=1 if words[0].casefold() in ('a','an','the') else 0
    phrase=' '.join(words[start:start+min(3,max(1,len(words)//3))])
    validate_emphasis(text,[phrase])
    return [phrase]


def metadata_path(root,headline,body):
    key=hashlib.sha256((headline+'\n'+body).encode('utf-8')).hexdigest()
    return Path(root)/'.lc_runs'/'story-card-metadata'/(key+'.json')


def resolve_emphasis(root,headline,body,phrases=None):
    if phrases is None:
        path=metadata_path(root,headline,body)
        if path.is_file():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if saved.get('headline')==headline and saved.get('body')==body:
                phrases=saved['emphasis_phrases']
        if phrases is None:
            phrases=select_emphasis(headline,body)
    validate_emphasis(body,phrases)
    return list(phrases)


def remember_emphasis(root,headline,body,phrases):
    validate_emphasis(body,phrases)
    path=metadata_path(root,headline,body)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'headline':headline,'body':body,'emphasis_phrases':phrases},indent=2,ensure_ascii=False),encoding='utf-8')


def glyph_positions(text,tracking_px,emphasized,faces):
    from story_card_calibration.renderer import SUPERSAMPLE
    scale=SUPERSAMPLE
    positions=[]
    cursor=0.0
    previous=None
    for index,char in enumerate(text):
        weight=600 if emphasized[index] else 400
        face=faces[weight]
        if previous is not None and previous[1]==weight:
            cursor+=face.getlength(previous[0]+char)-face.getlength(previous[0])-face.getlength(char)
        positions.append((cursor,char,weight))
        cursor+=face.getlength(char)+tracking_px*scale
        previous=(char,weight)
    width=max(0,cursor-tracking_px*scale)
    return positions,width


def styled_line(text,size_px,tracking_px,emphasized):
    """Draw measured regular/semibold glyphs; return real ink and run metadata."""
    from PIL import Image,ImageDraw
    from story_card_calibration.renderer import font,SUPERSAMPLE
    scale=SUPERSAMPLE
    faces={400:font('Montserrat',size_px,400),600:font('Montserrat',size_px,600)}
    positions,width=glyph_positions(text,tracking_px,emphasized,faces)
    pad=round(size_px*scale)
    mask=Image.new('L',(round(width)+2*pad,4*pad))
    draw=ImageDraw.Draw(mask)
    for x,char,weight in positions:
        draw.text((pad+x,2*pad),char,font=faces[weight],anchor='ls',fill=255)
    bounds=mask.getbbox()
    if bounds is None:
        raise ValueError('Story line has no visible characters')
    return mask.crop(bounds),width/scale
