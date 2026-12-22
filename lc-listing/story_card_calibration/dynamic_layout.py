"""Lay out approved story fields using the frozen reference drawing primitives."""
import re
from functools import lru_cache

from PIL import Image
if __package__:
    from .renderer import (ROOT, BACKGROUND, FOREGROUND, SIZE, SUPERSAMPLE, CALIBRATION,
                           font, line_mask, logo_artwork)
else:
    from renderer import (ROOT, BACKGROUND, FOREGROUND, SIZE, SUPERSAMPLE, CALIBRATION,
                          font, line_mask, logo_artwork)

COLUMN_WIDTH = 1260
SAFE_LEFT, SAFE_RIGHT = 270, 1735
CONTENT_BOTTOM = 1606
HEAD_BODY_GAP = 144


def story_fields(text):
    """Read only the explicitly approved story-card section; never modify source."""
    normalized = text.replace('\r\n', '\n')
    if re.search(r'^SHORT STORY HEADLINE$', normalized, re.MULTILINE):
        if any(len(re.findall('^'+label+'$', normalized, re.MULTILINE)) != 1
               for label in ('SHORT STORY HEADLINE', 'SHORT STORY BODY')):
            raise ValueError('Expected one short-story headline and body')
        match = re.search(r'^SHORT STORY HEADLINE\n(.*?)\n\s*SHORT STORY BODY\n(.*?)\s*\Z', normalized, re.MULTILINE | re.DOTALL)
        if match is None or not match[1].strip() or not match[2].strip():
            raise ValueError('Malformed or empty short-story fields')
        return match[1].strip(), match[2].strip()
    section = re.search(r'(?m)^SHORT STORY CARD\r?\n', text)
    if section is None or len(re.findall(r'(?m)^SHORT STORY CARD$', text.replace('\r\n', '\n'))) != 1:
        raise ValueError('Expected exactly one SHORT STORY CARD section')
    match = re.fullmatch(r'\s*HEADLINE\r?\n(?P<headline>.*?)\r?\n\s*BODY\r?\n(?P<body>.*?)\s*',
                         text[section.end():], re.DOTALL)
    if match is None:
        raise ValueError('Story section must contain HEADLINE and BODY only')
    headline, body = match['headline'].strip(), match['body'].strip()
    if not headline or not body:
        raise ValueError('Empty approved story field')
    return headline, body


def wrap(text, family, style, headline=False, measure=None):
    """Word wrap without rewriting, splitting words, or losing source characters."""
    tokens = re.findall(r'\S+', text)
    # A short parenthetical date is a single wrapping unit, not a separate story.
    if headline:
        suffix = re.search(r'\([^()]+\)$', text)
        if suffix:
            before = text[:suffix.start()]
            tokens = re.findall(r'\S+', before) + [suffix.group()]
    face = font(family, style['size_px'], style['weight'])
    scale = SUPERSAMPLE

    @lru_cache(None)
    def width(line,start):
        if measure is not None:
            offset=len(' '.join(tokens[:start]))+(1 if start else 0)
            return measure(line,offset)
        return face.getlength(line) / scale + max(0, len(line)-1) * style['tracking_px']

    @lru_cache(None)
    def choose(start):
        if start == len(tokens):
            return 0, ()
        best = None
        for end in range(start+1, len(tokens)+1):
            line = ' '.join(tokens[start:end])
            measured = width(line,start)
            if measured > COLUMN_WIDTH:
                break
            next_cost, rest = choose(end)
            # A line-count cost discourages needless lines. Headline lines are
            # balanced; body endings retain a natural shorter final line.
            factor = 1 if headline or end < len(tokens) else 0.18
            cost = 0.8 + factor * ((COLUMN_WIDTH-measured)/COLUMN_WIDTH)**2 + next_cost
            if headline and line.endswith((',', ':', ';')):
                cost -= 0.12  # prefer a natural clause boundary when it fits
            if headline and start > 0 and len(tokens[start:end]) == 1:
                cost += 0.8  # avoid isolating a date or single word when possible
            if not headline and end == len(tokens) and len(tokens[start:end]) == 1:
                cost += 0.8
            candidate = (cost, (line,) + rest)
            if best is None or cost < best[0]:
                best = candidate
        if best is None:
            raise ValueError('Approved word/date cannot fit at the frozen typography')
        return best

    lines = choose(0)[1]
    if re.findall(r'\S+', ' '.join(lines)) != re.findall(r'\S+', text):
        raise AssertionError('Wrapped text differs from approved source')
    return lines


def render_story(headline, body, emphasis_phrases=None):
    from story_card_production.hierarchy import (QUALITY_SIGNATURE,SIGNATURE_STYLE,
        resolve_emphasis,validate_emphasis,styled_line,glyph_positions)
    if '**' in body or '__' in body or QUALITY_SIGNATURE in body or QUALITY_SIGNATURE in headline:
        raise ValueError('Story body must be plain prose; emphasis metadata and quality signature are renderer-owned')
    phrases=resolve_emphasis(ROOT,headline,body,emphasis_phrases)
    normalized=' '.join(body.split())
    ranges=validate_emphasis(normalized,phrases)
    def flags(text,offset):
        return [any(left<=offset+index<right for left,right in ranges) for index in range(len(text))]
    scale = SUPERSAMPLE
    head_style=dict(CALIBRATION['headline'])
    head_lines=wrap(headline,'Cinzel',head_style,headline=True)
    head_masks=[line_mask(line,'Cinzel',head_style['size_px'],head_style['weight'],head_style['tracking_px']) for line in head_lines]
    head_height=max(i*head_style['line_advance_px']+mask.height/scale for i,mask in enumerate(head_masks))
    chosen=None
    for factor,minimum_top,gap in ((1,270,144),(1,270,120),(1,270,96),(1,250,96),(.97,250,96)):
        style=dict(CALIBRATION['body'])
        for key in ('size_px','tracking_px','line_advance_px'):
            style[key]*=factor
        faces={400:font('Montserrat',style['size_px'],400),600:font('Montserrat',style['size_px'],600)}
        def measure(line,offset):
            return glyph_positions(line,style['tracking_px'],flags(line,offset),faces)[1]/scale
        lines=wrap(body,'Montserrat',style,measure=measure)
        masks=[]
        line_flags=[]
        offset=0
        for line in lines:
            marked=flags(line,offset)
            masks.append(styled_line(line,style['size_px'],style['tracking_px'],marked)[0])
            line_flags.append(marked)
            offset+=len(line)+1
        body_height=max(i*style['line_advance_px']+mask.height/scale for i,mask in enumerate(masks))
        height=head_height+gap+body_height
        if minimum_top+height<=CONTENT_BOTTOM:
            chosen=(style,lines,masks,line_flags,height,minimum_top,gap,factor)
            break
    if chosen is None:
        raise ValueError('Story exceeds safe space with emphasis and quality signature; tighten approved story copy rather than clipping or aggressive shrinking')
    style,lines,masks,line_flags,height,minimum_top,gap,factor=chosen
    blocks=[{'key':'headline','family':'Cinzel','style':head_style,'lines':head_lines,'masks':head_masks},
            {'key':'body','family':'Montserrat','style':style,'lines':lines,'masks':masks}]
    slack = CONTENT_BOTTOM - minimum_top - height
    # Shorter copy receives a modest downwards rebalance, not stretched leading.
    headline_top = minimum_top + min(80, int(slack * 0.35))
    body_top = round(headline_top + head_height + gap)
    canvas = Image.new('RGB', (SIZE*scale, SIZE*scale), BACKGROUND)
    bounds = []
    report = {'column_width_px': COLUMN_WIDTH, 'headline_body_gap_px': gap,
              'headline_top_px': headline_top, 'body_top_px': body_top,
              'type_size_adjustment': 'none' if factor==1 else 'body reduced 3% maximum', 'blocks': {},
              'emphasis_phrases':phrases,'emphasis_weight':600,'normal_body_weight':400,
              'body_emphasis_character_flags':line_flags}
    for block, top in zip(blocks, (headline_top, body_top)):
        block_bounds = []
        for index, mask in enumerate(block['masks']):
            left = round(1000*scale-mask.width/2)
            y = round((top + index*block['style']['line_advance_px'])*scale)
            box = (left/scale, y/scale, (left+mask.width)/scale, (y+mask.height)/scale)
            if box[0] < SAFE_LEFT or box[2] > SAFE_RIGHT or box[1] < 250 or box[3] > CONTENT_BOTTOM:
                raise ValueError(f'Text outside safe content bounds: {box}')
            canvas.paste(FOREGROUND, (left,y), mask)
            block_bounds.append(box)
            bounds.append(box)
        report['blocks'][block['key']] = {
            'font': block['family'], 'font_weight': block['style']['weight'],
            'size_px': block['style']['size_px'], 'tracking_px': block['style']['tracking_px'],
            'line_advance_px': block['style']['line_advance_px'],
            'lines': list(block['lines']), 'ink_bounds_px': block_bounds}
    logo, source_crop = logo_artwork()
    spec = CALIBRATION['logo']
    width = round(spec['visible_width_px']*scale)
    height = round(width*logo.height/logo.width)
    logo_box = (spec['visible_left_px'], spec['visible_top_px'],
                spec['visible_left_px']+width/scale, spec['visible_top_px']+height/scale)
    signature=line_mask(QUALITY_SIGNATURE,'Montserrat',SIGNATURE_STYLE['size_px'],SIGNATURE_STYLE['weight'],SIGNATURE_STYLE['tracking_px'])
    signature_left=round(1000*scale-signature.width/2)
    signature_top=round(SIGNATURE_STYLE['top_px']*scale)
    signature_box=(signature_left/scale,signature_top/scale,(signature_left+signature.width)/scale,(signature_top+signature.height)/scale)
    if signature_box[0]<SAFE_LEFT or signature_box[2]>SAFE_RIGHT or signature_box[3]>logo_box[1]-35:
        raise ValueError('Quality signature exceeds its reserved margin/logo zone')
    if signature_box[1]-max(box[3] for box in bounds)<48:
        raise ValueError('Story and quality signature are too close')
    canvas.paste(FOREGROUND,(signature_left,signature_top),signature)
    report['quality_signature']={'text':QUALITY_SIGNATURE,'occurrences':1,**SIGNATURE_STYLE,'ink_bounds_px':signature_box}
    report['story_signature_clearance_px']=signature_box[1]-max(box[3] for box in bounds)
    report['signature_logo_clearance_px']=logo_box[1]-signature_box[3]
    if min(logo_box[1]-box[3] for box in bounds) < 35:
        raise ValueError('Text intrudes on the logo clearance zone')
    logo = logo.resize((width,height), Image.Resampling.LANCZOS)
    canvas.paste(logo, (round(logo_box[0]*scale),round(logo_box[1]*scale)))
    report['logo_bounds_px'] = logo_box
    report['logo_source_crop_bounds'] = source_crop
    report['body_logo_clearance_px'] = logo_box[1] - max(box[3] for box in bounds)
    report['source_headline'] = headline
    report['source_body'] = body
    report['complete_text_verified'] = True
    report['no_clipping_overflow_or_logo_collision'] = True
    result = canvas.resize((SIZE,SIZE), Image.Resampling.LANCZOS)
    if result.size != (2000,2000) or result.getpixel((0,0)) != (100,83,63):
        raise AssertionError('Invalid output size or background color')
    return result, report
