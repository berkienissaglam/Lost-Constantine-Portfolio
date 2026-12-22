"""Read-only listing lookup and final-package product naming."""
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class NamedProduct:
    input_path: Path
    matching_id: str
    category: str
    processing_id: str
    product_name: str
    basename: str
    listing_path: Path


def validate_component(value):
    if (not isinstance(value, str) or not value or value in ('.', '..')
            or value[-1] in ' .'
            or any(c in '<>:"/\\|?*' or unicodedata.category(c).startswith('C') for c in value)
            or len(value.encode('utf-16-le')) // 2 > 255):
        raise ValueError(f'Invalid Windows filename component: {value!r}')
    reserved = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'}
    reserved.update(f'{prefix}{number}' for prefix in ('COM', 'LPT')
                    for number in '123456789¹²³')
    if value.split('.')[0].rstrip(' ').upper() in reserved:
        raise ValueError(f'Reserved Windows filename: {value!r}')
    return value


def safe_basename(product_name):
    text = product_name.translate(str.maketrans({'ı': 'i', 'İ': 'I'}))
    text = re.sub(r'\s+', '_', text)
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode().lower()
    text = re.sub(r'\s+', '_', text)
    text = re.sub(r'[^a-z0-9_]', '', text)
    text = re.sub(r'_+', '_', text).strip('_')
    if not text:
        raise ValueError('PRODUCT NAME produces an empty safe basename')
    return validate_component(text)


def parse_product_name(text):
    """Accept one explicit standalone heading and its single-line value."""
    lines = text.lstrip('\ufeff').splitlines()
    headings = [i for i, line in enumerate(lines) if line.strip() in ('PRODUCT NAME', 'PRODUCT NAME:')]
    if len(headings) != 1:
        raise ValueError(f'Expected exactly one PRODUCT NAME heading; found {len(headings)}')
    section_headings = {'ETSY TITLE', 'TITLE', 'DESCRIPTION', 'STORY', 'STORY CARD',
                        'STORY CARD HEADLINE', 'STORY-CARD HEADLINE', 'TAGS',
                        'MATERIALS', 'CATEGORY', 'PRICE', 'SEO TITLE'}
    index = headings[0] + 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index == len(lines) or lines[index].strip().rstrip(':') in section_headings:
        raise ValueError('PRODUCT NAME is empty')
    name = unicodedata.normalize('NFC', lines[index].strip())
    if (index + 1 < len(lines) and lines[index + 1].strip()
            and lines[index + 1].strip().rstrip(':') not in section_headings):
        raise ValueError('Ambiguous multiline PRODUCT NAME; expected a single-line value')
    validate_component(name)
    safe_basename(name)
    return name


def resolve_product(input_path, category, processing_id, listing_root):
    """Prefer the input category and stem when locating listing metadata."""
    input_path, root = Path(input_path), Path(listing_root).absolute()
    validate_component(category)
    validate_component(processing_id)
    matching_id = input_path.stem
    if not root.is_dir() or root.resolve() != root:
        raise ValueError(f'Listing root missing or unsafe: {root}')
    matches = [p for p in root.rglob('*') if p.is_dir() and p.name == matching_id
               and len(p.relative_to(root).parts) >= 2]
    category_matches = [p for p in matches if p.relative_to(root).parts[0] == category]
    matches = category_matches or matches
    if len(matches) != 1:
        raise ValueError(f'Listing ID {matching_id!r}: expected exactly one folder; found {len(matches)}')
    folder = matches[0]
    listing = folder / 'LISTING.txt'
    if folder.resolve() != folder or listing.is_symlink() or listing.resolve() != listing:
        raise ValueError(f'Unsafe listing path: {listing}')
    if not listing.is_file():
        raise ValueError(f'Missing LISTING.txt: {listing}')
    try:
        name = parse_product_name(listing.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f'{listing}: {error}') from error
    return NamedProduct(input_path, matching_id, category, processing_id,
                        name, safe_basename(name), listing)
