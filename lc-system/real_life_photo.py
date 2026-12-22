"""Display-only physical-photo showcase; explicit FRONT/BACK sources, no guessing."""
from io import BytesIO
from pathlib import Path
import tempfile

from PIL import Image, ImageOps

import mockup_stage
from product_names import validate_component

EXTENSIONS = {'.jpg', '.jpeg', '.png'}
CANVAS = 2000
GAP = 24


def plain_path(path):
    path = Path(path).absolute()
    if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
        raise ValueError(f'Unsafe symlink/junction path: {path}')
    return path


def sources(desktop, category, matching_id):
    """Only direct FRONT/BACK children of the category-scoped matching folder."""
    for value in (category, matching_id):
        validate_component(value)
    parent = plain_path(Path(desktop) / 'LC listing input' / category)
    if not parent.is_dir():
        raise FileNotFoundError(f'Missing listing-input category: {parent}')
    matches = [p for p in parent.iterdir()
               if p.name.casefold() == matching_id.casefold() and p.is_dir()]
    if len(matches) != 1:
        raise ValueError(f'Listing input {category}/{matching_id}: expected one matching '
                         f'product folder; found {len(matches)}')
    folder = plain_path(matches[0])
    roles = {'front': [], 'back': []}
    for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
        role = path.stem.casefold()
        if role not in roles:
            continue
        path = plain_path(path)
        if not path.is_file() or path.suffix.casefold() not in EXTENSIONS:
            raise ValueError(f'Unsupported {role.upper()} source: {path.name}; '
                             'expected a JPG, JPEG or PNG file')
        roles[role].append(path)
    for role, minimum in (('front', 1), ('back', 0)):
        count = len(roles[role])
        if count < minimum or count > 1:
            names = ', '.join(p.name for p in roles[role]) or 'none'
            raise ValueError(f'{folder}: expected {"exactly one" if minimum else "at most one"} '
                             f'{role.upper()} image; found {count} ({names})')
    return roles['front'] + roles['back']


def load_source(path):
    data = plain_path(path).read_bytes()
    with Image.open(BytesIO(data)) as original:
        if original.format not in ('JPEG', 'PNG') or getattr(original, 'n_frames', 1) != 1:
            raise ValueError(f'Unsupported or animated source image: {path}')
        original.load()
        oriented = ImageOps.exif_transpose(original)
        # Composite transparency on the display canvas, never discard it to black RGB.
        rgba = oriented.convert('RGBA')
        image = Image.new('RGBA', rgba.size, '#151515')
        image.alpha_composite(rgba)
        return image.convert('RGB'), data


def layout(sizes):
    """Maximize the smaller contained panel area, then combined visible area."""
    if len(sizes) == 1:
        return 'single', [(0, 0, *sizes[0])]
    edge = CANVAS
    half = (edge - GAP) // 2
    choices = [
        ('side-by-side', [(0, 0, half, edge), (half + GAP, 0, half, edge)]),
        ('stacked', [(0, 0, edge, half), (0, half + GAP, edge, half)])]
    def score(choice):
        areas = []
        for (width, height), (_, _, box_w, box_h) in zip(sizes, choice[1]):
            scale = min(box_w / width, box_h / height)
            areas.append(width * height * scale ** 2)
        return min(areas), sum(areas)
    return max(choices, key=score)  # Stable order makes ties side-by-side.


def compose(images):
    if len(images) == 1:
        # Export the oriented source bounds directly: no resize, canvas or padding.
        return mockup_stage.watermark(images[0]), 'single'
    mode, boxes = layout([image.size for image in images])
    panels = []
    for image, (_, _, width, height) in zip(images, boxes):
        panel = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
        # Same approved helper for each complete source view, before assembly.
        panel = mockup_stage.watermark(panel)
        panels.append(panel)
    # Pack actual panel bounds with only the gutter between them. Never trim by
    # pixel color: captured dark tabletop and shadows are part of each source.
    horizontal = mode == 'side-by-side'
    width = sum(p.width for p in panels) + GAP if horizontal else max(p.width for p in panels)
    height = max(p.height for p in panels) if horizontal else sum(p.height for p in panels) + GAP
    canvas = Image.new('RGB', (width, height), '#151515')
    offset = 0
    for panel in panels:
        position = (offset, (height - panel.height) // 2) if horizontal else ((width - panel.width) // 2, offset)
        canvas.paste(panel, position)
        offset += (panel.width if horizontal else panel.height) + GAP
    return canvas, mode


def create_photo(desktop, category, matching_id, processing_id):
    validate_component(processing_id)
    selected = sources(desktop, category, matching_id)
    target = plain_path(Path(desktop) / 'LC OUTPUT' / category / processing_id /
                        f'{processing_id}_real_life.jpg')
    if not target.parent.is_dir():
        raise FileNotFoundError(f'Missing registry product output folder: {target.parent}')
    if target.exists() and (not target.is_file() or target.stat().st_nlink > 1):
        raise ValueError(f'Unsafe output file: {target}')
    loaded = []
    for path in selected:
        try:
            loaded.append(load_source(path))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f'Cannot load showcase source {path}: {error}') from error
    canvas, mode = compose([image for image, _ in loaded])
    # Reuse the existing display JPEG exporter; no changes to print export settings.
    data = mockup_stage.encode(canvas, 'environment')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.real-life-',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        with Image.open(temporary) as check:
            check.load()
            if check.format != 'JPEG' or check.size != canvas.size:
                raise ValueError('Invalid showcase JPEG; no output published')
        for path, (_, original_bytes) in zip(selected, loaded):
            if plain_path(path).read_bytes() != original_bytes:
                raise ValueError(f'Source changed during showcase generation: {path}')
        plain_path(target)
        if target.exists() and (not target.is_file() or target.stat().st_nlink > 1):
            raise ValueError(f'Unsafe output file: {target}')
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f'Real-life: {category}/{matching_id} -> {processing_id}; {mode}; '
          f'sources: {", ".join(p.name for p in selected)} -> {target}', flush=True)
    return target


def create_photos(desktop, products, *, generated=None):
    """Use mapped startup inputs, independently of PRODUCT NAME resolution."""
    failed = False
    for product in products:
        matching_id = product.captured_input.matching_id
        try:
            target = create_photo(desktop, product.category, matching_id, product.processing_id)
            if generated is not None:
                generated.add(target)
        except Exception as error:
            print(f'WARNING: Real-life showcase incomplete: {product.category}/{matching_id} '
                  f'(processing ID {product.processing_id}): {error}. '
                  'Any previous showcase is not current-run success.', flush=True)
            failed = True
    return failed
