"""Fixed Canva-reference renderer only; no listing parser or product layout engine."""
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = Path(__file__).resolve().parent / 'fonts'
BACKGROUND = '#64533f'
FOREGROUND = '#f9f7f2'
SIZE = 2000
SUPERSAMPLE = 4
_ASSETS = ContextVar('story_card_assets', default={})


@contextmanager
def asset_overrides(logo=None, fonts=None):
    """Optional production asset locations; no visual-token changes."""
    token = _ASSETS.set({'logo': logo, 'fonts': fonts or {}})
    try:
        yield
    finally:
        _ASSETS.reset(token)

# Explicit reference wrapping is intentional for this isolated calibration.
# Cinzel's lowercase decade suffix is a small-cap glyph in the Canva original.
HEADLINE = ('1950s SUMMER BLISS: HAYAT', 'MAGAZINE (1957)')
BODY = (
    "This rare June 1957 cover of Turkey's",
    "'Hayat' magazine perfectly captures",
    'the carefree joy of a mid-century',
    'summer. Featuring a dynamic,',
    'beautiful shot of a woman splashing',
    'in the ocean waves, it reflects the',
    'classic beachside aesthetic of the',
    'era. Digitally mastered at 600 DPI,',
    'every original halftone texture and',
    'authentic page aging has been',
    'meticulously preserved from our',
    'private archive. A refreshing',
    'editorial piece for your vintage-',
    'inspired space.',
)

# Effective raster units, separately calibrated from the approved Canva tokens.
CALIBRATION = {
    'headline': {'size_px': 80.5, 'weight': 400, 'tracking_px': 7.7,
                 'first_ink_y': 270, 'line_advance_px': 112, 'center_x': 1000},
    'body': {'size_px': 57.5, 'weight': 400, 'tracking_px': 6.1,
             'first_ink_y': 592, 'line_advance_px': 82, 'center_x': 1000},
    'logo': {'visible_width_px': 98, 'visible_left_px': 1635,
             'visible_top_px': 1749},
}


def font(family, size_px, weight, scale=SUPERSAMPLE):
    path = _ASSETS.get().get('fonts', {}).get(family) or FONTS / f'{family}[wght].ttf'
    face = ImageFont.truetype(str(path), round(size_px * scale))
    face.set_variation_by_axes([weight])
    return face


def line_mask(text, family, size_px, weight, tracking_px, scale=SUPERSAMPLE):
    """Render actual font glyphs with fractional tracking; retain natural kerning."""
    face = font(family, size_px, weight, scale)
    tracking = tracking_px * scale
    width = face.getlength(text) + max(0, len(text) - 1) * tracking
    pad = round(size_px * scale)
    mask = Image.new('L', (round(width) + 2 * pad, 4 * pad))
    draw = ImageDraw.Draw(mask)
    for index, character in enumerate(text):
        x = face.getlength(text[:index+1]) - face.getlength(character) + index * tracking
        draw.text((pad + x, 2 * pad), character, font=face, fill=255, anchor='ls')
    return mask.crop(mask.getbbox())


def logo_artwork():
    """Crop redundant padding in memory only; canonical source remains untouched."""
    source = Image.open(_ASSETS.get().get('logo') or ROOT / 'LC LOGO.png').convert('RGB')
    # Every non-background pixel is retained, including antialiasing.
    from PIL import ImageChops
    difference = ImageChops.difference(source, Image.new('RGB', source.size, BACKGROUND))
    bounds = difference.getbbox()
    if bounds is None:
        raise ValueError('Canonical logo contains no visible artwork')
    return source.crop(bounds), bounds


def render_reference():
    scale = SUPERSAMPLE
    canvas = Image.new('RGB', (SIZE * scale, SIZE * scale), BACKGROUND)
    for key, family, lines in [('headline', 'Cinzel', HEADLINE), ('body', 'Montserrat', BODY)]:
        style = CALIBRATION[key]
        for index, text in enumerate(lines):
            mask = line_mask(text, family, style['size_px'], style['weight'], style['tracking_px'])
            # Position by glyph ink, not a library-dependent font ascent box.
            x = round(style['center_x'] * scale - mask.width / 2)
            y = round((style['first_ink_y'] + index * style['line_advance_px']) * scale)
            canvas.paste(FOREGROUND, (x, y), mask)
    logo, _ = logo_artwork()
    spec = CALIBRATION['logo']
    width = round(spec['visible_width_px'] * scale)
    height = round(width * logo.height / logo.width)
    logo = logo.resize((width, height), Image.Resampling.LANCZOS)
    canvas.paste(logo, (round(spec['visible_left_px'] * scale), round(spec['visible_top_px'] * scale)))
    return canvas.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
