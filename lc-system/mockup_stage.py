"""Independent, repeatable LC OUTPUT -> LC MOCKUP OUTPUT presentation stage."""
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import json
import os
import shutil
import traceback
import uuid

from mockup_vision import Analyzer, choose_crop, fit
from mockup_composition import crop_decision
import mockup_storage as storage
from mockup_storage import run_lock

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFile

SYSTEM = Path(__file__).resolve().parent
DESKTOP = SYSTEM.parent
VERSION = 2
# Bump only when intentionally changing rendering/crop/export behavior.
RENDER_VERSION = 10
MAX_BYTES = 15_000_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plain_path(path):
    path = Path(path).absolute()
    if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
        raise ValueError(f'Symlink/junction paths are unsupported: {path}')
    return path.resolve()


def disjoint(a, b):
    return a != b and a not in b.parents and b not in a.parents


def validate_roots(source, assets, destination):
    source, assets, destination = map(plain_path, (source, assets, destination))
    protected = [source, assets, DESKTOP / 'LC INPUT',
                 DESKTOP / 'LC OUTPUT', DESKTOP / 'LC RATIO OUTPUT']
    if (not disjoint(destination, SYSTEM) and SYSTEM / 'tests' / 'mockup' / 'outputs' not in destination.parents):
        raise ValueError('Only tests/mockup/outputs may be used for internal validation')
    if any(not disjoint(destination, plain_path(p)) for p in protected):
        raise ValueError('Destination must be separate from inputs, assets and working stages')
    if not source.is_dir() or not assets.is_dir():
        raise FileNotFoundError('Source and asset directories must already exist')
    return source, assets, destination


def load_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if config['schema_version'] != VERSION:
        raise ValueError('Unsupported placement configuration version')
    return config


def select_assets(config, category, orientation):
    try:
        selection = config['categories'][category]
        return selection.get('all') or selection[orientation]
    except KeyError as exc:
        raise ValueError(f'No reviewed assets for {category} / {orientation}') from exc


def asset_path(root, relative):
    root = plain_path(root)
    p = plain_path(root / relative)
    if root not in p.parents:
        raise ValueError('Asset path escapes asset root')
    return p


def load_asset(root, entry):
    path = asset_path(root, entry['file'])
    data = path.read_bytes()
    if digest(data) != entry['sha256']:
        raise ValueError(f'Asset changed; review placement and update config: {path}')
    with Image.open(BytesIO(data)) as im:
        im.load()
        if list(im.size) != entry['size'] or im.getexif().get(274, 1) != 1:
            raise ValueError(f'Asset dimensions/orientation changed: {path}')
        image = im.convert('RGB')
    rect = entry['box']
    if (len(rect) != 4 or not 0 <= rect[0] < rect[2] <= 1
            or not 0 <= rect[1] < rect[3] <= 1
            or entry['kind'] not in ('environment', 'close')):
        raise ValueError(f'Invalid placement: {path}')
    if entry.get('placement_mode') not in ('fill_frame_with_crop', 'fit_inside_with_visible_margin'):
        raise ValueError('Missing/invalid template placement mode')
    anchor = entry.get('crop_anchor', (.5, .5))
    if len(anchor) != 2 or any(not 0 <= v <= 1 for v in anchor):
        raise ValueError('Invalid mechanical crop anchor')
    a,b,c,d = entry['scene_crop']
    if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
        raise ValueError('Invalid scene crop')
    if entry['placement_mode'] == 'fit_inside_with_visible_margin':
        if len(entry['mat_color']) != 3 or any(not 0 <= v <= 255 for v in entry['mat_color']):
            raise ValueError('Invalid mat color')
    placement_box(image.size, entry)
    return image


def watermark(image):
    result = image.convert('RGBA')
    size = max(10, round(image.width*.032))
    font_path = Path(os.environ.get('WINDIR', 'Windows')) / 'Fonts' / 'arialbd.ttf'
    font = ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default(size=size)
    text = 'PORTFOLIO SAMPLE'
    bounds = font.getbbox(text)
    stamp = Image.new('RGBA', (bounds[2]+size, bounds[3]-bounds[1]+size), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    # Adaptive dark/light ink avoids disappearing on dark images.
    luminance = np.asarray(image.convert('L')).mean()
    ink = (255, 255, 255, 58) if luminance < 110 else (15, 15, 15, 64)
    d.text((size//2, size//2-bounds[1]), text, font=font, fill=ink)
    # Replace lettering only, inside the exact previous ink rectangle.
    # Keep the original stamp canvas, rotation and position.
    target = stamp.getchannel('A').getbbox()
    maze = ImageFont.truetype(str(SYSTEM / 'fonts' / 'rubik-maze' / 'RubikMaze-Regular.ttf'), size)
    maze_bounds = maze.getbbox(text)
    glyphs = Image.new('L', (maze_bounds[2]-maze_bounds[0], maze_bounds[3]-maze_bounds[1]))
    ImageDraw.Draw(glyphs).text((-maze_bounds[0], -maze_bounds[1]), text, font=maze, fill=255)
    glyphs = glyphs.crop(glyphs.getbbox()).resize((target[2]-target[0], target[3]-target[1]), Image.Resampling.LANCZOS)
    lettering = Image.new('RGBA', glyphs.size, ink[:3] + (0,))
    lettering.putalpha(glyphs)  # Full-opacity ink; mask retains normal edge antialiasing.
    stamp = Image.new('RGBA', stamp.size, (0, 0, 0, 0))
    stamp.paste(lettering, target[:2])
    stamp = stamp.rotate(-12, Image.Resampling.BICUBIC, expand=True)
    if stamp.width > image.width*.7:
        stamp = ImageOps.contain(stamp, (round(image.width*.7), stamp.height))
    result.alpha_composite(stamp, ((image.width-stamp.width)//2, round(image.height*.68)))
    return result.convert('RGB')


def proportional_fill(image, size, anchor=(.5, .5)):
    """Maximal source rectangle, one uniform scale, mechanical template anchor."""
    if min(size) <= 0 or len(anchor) != 2 or any(not 0 <= v <= 1 for v in anchor):
        raise ValueError('Invalid proportional fill geometry')
    width, height = image.size
    ratio = size[0] / size[1]
    crop_width = min(width, height * ratio)
    crop_height = min(height, width / ratio)
    left = (width - crop_width) * anchor[0]
    top = (height - crop_height) * anchor[1]
    crop = (left, top, left + crop_width, top + crop_height)
    return image.resize(size, Image.Resampling.LANCZOS, box=crop), crop


def placement_box(template_size, entry):
    """Keep the aperture fixed; add only reviewed native-pixel seam coverage."""
    width, height = template_size
    box = tuple(round(v * template_size[i % 2]) for i, v in enumerate(entry['box']))
    padding = entry.get('seam_overscan_pixels', (0, 0, 0, 0))
    if (len(padding) != 4 or any(type(v) is not int or v < 0 for v in padding)):
        raise ValueError('Invalid per-edge seam overscan')
    if entry['placement_mode'] != 'fill_frame_with_crop' and any(padding):
        raise ValueError('Seam overscan is only allowed on full-fill templates')
    opening = (box[2] - box[0], box[3] - box[1])
    if min(opening) <= 0 or any(v > min(32, opening[i % 2] * .02)
                              for i, v in enumerate(padding)):
        raise ValueError('Seam overscan exceeds conservative coverage limit')
    left, top, right, bottom = padding
    expanded = (box[0] - left, box[1] - top, box[2] + right, box[3] + bottom)
    if not (0 <= expanded[0] < expanded[2] <= width
            and 0 <= expanded[1] < expanded[3] <= height):
        raise ValueError('Seam coverage escapes template bounds')
    return expanded


def render(image, template, entry, regions=None):
    mode = entry['placement_mode']
    box = placement_box(template.size, entry)
    size = (box[2]-box[0], box[3]-box[1])
    if mode == 'fill_frame_with_crop':
        anchor = crop_decision(image, size, regions, entry.get('crop_anchor', (.5, .5)))['anchor']
        placed, crop = proportional_fill(image, size, anchor)
    elif mode == 'fit_inside_with_visible_margin':
        placed = Image.new('RGB', size, tuple(entry['mat_color']))
        artwork = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
        if entry.get('watermark', entry['kind'] == 'close'): artwork = watermark(artwork)
        placed.paste(artwork, ((size[0]-artwork.width)//2, (size[1]-artwork.height)//2))
        crop = (0, 0, image.width, image.height)
    else:
        raise ValueError(f'Unknown placement mode: {mode}')
    if entry.get('watermark', entry['kind'] == 'close') and mode == 'fill_frame_with_crop':
        placed = watermark(placed)
    canvas = template.copy()
    canvas.paste(placed, box[:2])
    scene = tuple(round(v * template.size[i % 2]) for i, v in enumerate(entry['scene_crop']))
    canvas = canvas.crop(scene)
    canvas.thumbnail((2700, 2700), Image.Resampling.LANCZOS)
    return canvas, crop


def encode(image, kind, return_quality=False):
    dpi, quality = (600, 98) if kind == 'detail' else (96, 92 if kind == 'environment' else 90)
    exif = Image.Exif()
    exif[282] = exif[283] = dpi
    exif[296] = 2
    # Pillow underestimates optimized JPEG workspace for noisy 4:4:4 images.
    # This process-local setting is restored even on failure; no other stage's
    # encoder defaults or source files are modified.
    previous_block = ImageFile.MAXBLOCK
    try:
        ImageFile.MAXBLOCK = max(previous_block, image.width * image.height * 4)
        for selected_quality in range(quality, 59, -1):
            buffer = BytesIO()
            image.convert('RGB').save(buffer, 'JPEG', quality=selected_quality, subsampling=0,
                                     optimize=True, dpi=(dpi, dpi), exif=exif)
            data = buffer.getvalue()
            if len(data) < MAX_BYTES:
                break
        else:
            raise ValueError('Native detail cannot meet size cap at quality 60 or higher; no resizing performed')
    finally:
        ImageFile.MAXBLOCK = previous_block
    with Image.open(BytesIO(data)) as check:
        check.load()
        if check.info['dpi'] != (dpi, dpi) or check.size != image.size:
            raise ValueError('JPEG export validation failed')
    return (data, selected_quality) if return_quality else data


def discover(source, active_categories=None):
    for category in sorted(source.iterdir()):
        if not category.is_dir() or (active_categories is not None and category.name not in active_categories):
            continue
        plain_path(category)
        for product in sorted(category.iterdir()):
            if not product.is_dir():
                continue
            plain_path(product)
            p = product / f'{product.name}_original_ratio.jpg'
            if p.is_file():
                plain_path(p)
                yield p


def process(path, source, assets, destination, config, analyzer, refresh=False):
    category, product_id, _ = path.relative_to(source).parts
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as im:
        im.load()
        if im.getexif().get(274, 1) != 1:
            raise ValueError('Source has unapplied EXIF orientation')
        image = im.convert('RGB')
    orientation = 'horizontal' if image.width > image.height else 'vertical'
    entries = select_assets(config, category, orientation)
    templates = [load_asset(assets, entry) for entry in entries]
    signature = digest(data + json.dumps(entries, sort_keys=True).encode() +
                       str(RENDER_VERSION).encode())
    folder = plain_path(destination / category / product_id)
    expected_names = [f'{product_id} mockup {i:02d}.jpg' for i in range(1, len(entries)+1)] + [f'{product_id} Detail.jpg']
    storage.recover(destination, category, product_id, folder, expected_names)
    record = storage.record_path(destination, category, product_id)
    old = None
    if folder.exists():
        if not record.is_file():
            raise FileExistsError(f'Existing untracked product folder; preserved: {folder}')
        old = json.loads(record.read_text(encoding='utf-8'))
        storage.verify(folder, old, expected_names)
        if old['signature'] == signature:
            return dict(product=f'{category}/{product_id}', status='reused', files=expected_names)
        if not refresh:
            raise FileExistsError(f'Inputs/config changed; use --refresh to archive and replace verified outputs: {folder}')
    regions = analyzer.analyze(image)
    parent = plain_path(destination / category)
    parent.mkdir(parents=True, exist_ok=True)
    storage.STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    stage = storage.STAGE_ROOT / uuid.uuid4().hex
    stage.mkdir(mode=0o777)
    files, crops = {}, []
    try:
        for i, (entry, template) in enumerate(zip(entries, templates), 1):
            canvas, crop = render(image, template, entry, regions)
            name = f'{product_id} mockup {i:02d}.jpg'
            encoded, quality = encode(canvas, entry['kind'], return_quality=True)
            (stage / name).write_bytes(encoded)
            files[name] = digest(encoded)
            crops.append(dict(file=name, asset=entry['file'], kind=entry['kind'],
                              source_crop=crop, watermark=entry.get('watermark', entry['kind']=='close'), jpeg_quality=quality, placement_mode=entry['placement_mode']))
        crop = choose_crop(image, (1, 1), regions, detail=True)
        detail = image.crop(tuple(round(v) for v in crop))
        name = f'{product_id} Detail.jpg'
        encoded, detail_quality = encode(detail, 'detail', return_quality=True)
        (stage / name).write_bytes(encoded)
        files[name] = digest(encoded)
        if digest(path.read_bytes()) != digest(data):
            raise RuntimeError('Source changed during generation; no output published')
        manifest = dict(signature=signature, source_sha256=digest(data), files=files,
                        orientation=orientation, crops=crops, detail_crop=crop,
                        protected_regions=regions, version=VERSION, detail_quality=detail_quality, render_version=RENDER_VERSION)
        backup = storage.publish(stage, folder, destination, category, product_id, manifest, old)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return dict(product=f'{category}/{product_id}', status='refreshed' if old else 'generated', files=list(files), crops=crops, backup=backup)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DESKTOP / 'LC OUTPUT')
    parser.add_argument('--assets', type=Path, default=DESKTOP / 'LC MOCKUP ASSETS')
    parser.add_argument('--destination', type=Path, default=DESKTOP / 'LC MOCKUP OUTPUT')
    parser.add_argument('--config', type=Path, default=SYSTEM / 'mockup_assets.json')
    parser.add_argument('--validate-assets', action='store_true')
    parser.add_argument('--normalize-output', action='store_true', help='Archive legacy/inactive/orphan output folders safely under LC SYSTEM')
    parser.add_argument('--refresh', action='store_true', help='Archive and replace only verified stage-owned outputs')
    args = parser.parse_args(argv)
    try:
        source, assets, destination = validate_roots(args.source, args.assets, args.destination)
        config = load_config(args.config)
        if args.validate_assets:
            for selection in config['categories'].values():
                for entries in selection.values():
                    for entry in entries:
                        load_asset(assets, entry)
            print('All configured assets verified.', flush=True)
            return 0
        paths = list(discover(source, config['categories']))
        destination.mkdir(parents=True, exist_ok=True)
        with run_lock(destination):
            normalized = storage.normalize_output(destination, set(config['categories']), {(p.relative_to(source).parts[0], p.parent.name) for p in paths}) if args.normalize_output else []
            relocated = storage.migrate_legacy(destination)
            analyzer = Analyzer() if paths else None
            report = []
            for p in paths:
                try:
                    record = process(p, source, assets, destination, config, analyzer, refresh=args.refresh)
                except Exception as exc:
                    record = dict(product=p.parent.name, source=str(p), status='failed', error=str(exc))
                    traceback.print_exc()
                report.append(record)
                print(f"{record['status']}: {record['product']}", flush=True)
            report_path = storage.state_dir(destination) / 'latest-run.json'
            storage.atomic_json(report_path, dict(source=str(source), destination=str(destination),
                                                 relocated=relocated, normalized=normalized, products=report))
            print(f'Finished: {len(paths)} products. Report: {report_path}', flush=True)
            return 1 if any(r['status']=='failed' for r in report) else 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
