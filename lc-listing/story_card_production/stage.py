"""Read-only text extraction, frozen rendering, and validated atomic PNG saves."""
import hashlib
import io
import re
import tempfile
from pathlib import Path

from PIL import Image
from story_card_calibration.dynamic_layout import render_story, story_fields
from story_card_calibration.renderer import ROOT

DEFAULT_OUTPUT_ROOT = ROOT.parent / 'LC listing output'


def extract_story(raw):
    text = raw.decode('utf-8-sig')
    normalized = text.replace('\r\n', '\n')
    if re.search(r'^SHORT STORY HEADLINE$', normalized, re.MULTILINE):
        headline, body = story_fields(text)
        if len(headline)+len(body)>10000 or len((headline+' '+body).split())>400:
            raise ValueError('Story exceeds the approved layout capacity')
        return headline, body
    if len(re.findall(r'^SHORT STORY CARD$', normalized, re.MULTILINE)) != 1:
        raise ValueError('Expected exactly one SHORT STORY CARD section')
    section = normalized.split('\nSHORT STORY CARD\n', 1)[-1] if not normalized.startswith('SHORT STORY CARD\n') else normalized[len('SHORT STORY CARD\n'):]
    if not re.search(r'^HEADLINE\n', section, re.MULTILINE):
        raise ValueError('Missing HEADLINE field')
    if not re.search(r'^BODY\n', section, re.MULTILINE):
        raise ValueError('Missing BODY field')
    parts = re.fullmatch(r'HEADLINE\n(.*?)\n\s*BODY\n(.*?)\s*', section, re.DOTALL)
    if parts is None:
        raise ValueError('Malformed story-card section; expected HEADLINE then BODY')
    if not parts[1].strip():
        raise ValueError('Empty headline')
    if not parts[2].strip():
        raise ValueError('Empty body')
    headline, body = story_fields(text)
    # Far beyond the safe typography capacity; avoid deep recursive wrapping on
    # accidental bulk input. Normal near-capacity stories still use real layout.
    if len(headline) + len(body) > 10000 or len((headline+' '+body).split()) > 400:
        raise ValueError('Story exceeds the approved layout capacity; copy was not shortened')
    return headline, body


def validate_png(payload, expected):
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        if image.format != 'PNG' or image.size != (2000, 2000) or image.mode != 'RGB':
            raise ValueError('Invalid production PNG format, mode, or dimensions')
        if image.getpixel((0,0)) != (100,83,63) or image.tobytes() != expected.tobytes():
            raise ValueError('PNG pixel/color verification failed')


def process_product(folder, output_root=DEFAULT_OUTPUT_ROOT):
    """Return a per-product result; an invalid product never stops its neighbors."""
    root = Path(output_root).resolve()
    folder = Path(folder)
    target = None
    result = {'product_folder': str(folder), 'status': 'failed'}
    try:
        resolved = folder.resolve()
        relative = resolved.relative_to(root)
        if len(relative.parts) != 2:
            raise ValueError('Product folder must be <output root>/<Category>/<Product ID>')
        if not resolved.is_dir():
            raise ValueError('Product folder does not exist')
        source = resolved/'LISTING.txt'
        target = resolved/f'{resolved.name} Story Card.png'
        # Refuse linked source/destination files that could redirect operations.
        if source.is_symlink() or target.is_symlink():
            raise ValueError('Linked listing/card files are not supported')
        if not source.is_file():
            raise ValueError('Missing LISTING.txt')
        raw = source.read_bytes()
        headline, body = extract_story(raw)
        image, layout = render_story(headline, body)
        buffer = io.BytesIO()
        image.save(buffer, format='PNG', optimize=True, dpi=(600,600))
        payload = buffer.getvalue()
        validate_png(payload, image)
        if source.read_bytes() != raw:
            raise ValueError('LISTING.txt changed during rendering; card was not saved')
        if target.is_file() and target.read_bytes() == payload:
            status = 'reused'
        else:
            existed = target.exists()
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=resolved, prefix='.story-card-', suffix='.png', delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(payload)
                    stream.flush()
                # Check disk bytes before replacing the only user-facing card.
                validate_png(temporary.read_bytes(), image)
                if source.read_bytes() != raw:
                    raise ValueError('LISTING.txt changed before save; card was not replaced')
                temporary.replace(target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            status = 'updated' if existed else 'created'
        result.update({'product_folder':str(resolved), 'status':status, 'output_path':str(target),
                       'listing_sha256':hashlib.sha256(raw).hexdigest(),
                       'png_sha256':hashlib.sha256(payload).hexdigest(),
                       'story_sha256':hashlib.sha256((headline+'\n'+body).encode('utf-8')).hexdigest(),
                       'headline_lines':layout['blocks']['headline']['lines'],
                       'body_lines':layout['blocks']['body']['lines'],
                       'body_logo_clearance_px':layout['body_logo_clearance_px'],
                       'emphasis_phrases':layout['emphasis_phrases'],
                       'quality_signature':layout['quality_signature'],
                       'validated':True})
    except (OSError, ValueError, UnicodeError, AssertionError, RecursionError) as error:
        result['reason'] = str(error)
        result['existing_card_retained'] = bool(target and target.is_file())
    return result


def run_stage(output_root=DEFAULT_OUTPUT_ROOT, selections=None):
    root = Path(output_root).resolve()
    if not root.is_dir():
        raise ValueError(f'Output root does not exist: {root}')
    if selections is None:
        # Category names only route files. Include missing-listing folders so
        # incomplete products receive a clear error rather than disappearing.
        folders = sorted((product for category in root.iterdir() if category.is_dir()
                          for product in category.iterdir() if product.is_dir()), key=lambda path: str(path).casefold())
    else:
        folders = []
        for selection in selections:
            path = Path(selection)
            if not path.is_absolute():
                path = root/path
            if path.name == 'LISTING.txt':
                path = path.parent
            if path not in folders:
                folders.append(path)
    return [process_product(folder, root) for folder in folders]
