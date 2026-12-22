"""Independent LC OUTPUT -> LC RATIO OUTPUT print layout stage."""
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import json
from PIL import Image

DESKTOP = Path(__file__).resolve().parent.parent
SOURCE = DESKTOP / 'LC OUTPUT'
DESTINATION = DESKTOP / 'LC RATIO OUTPUT'
LIMIT = 13_000_000
LANDSCAPE = [('3x2', (6000, 4000)), ('4x3', (6000, 4500)),
             ('5x4', (5000, 4000)), ('iso_paper', (7016, 4961))]

def geometry(size, canvas):
    scale = min(canvas[0] * .88 / size[0], canvas[1] * .88 / size[1])
    width, height = (max(1, round(v * scale)) for v in size)
    # Even remaining width gives exactly equal integer left/right margins.
    if (canvas[0] - width) % 2:
        width -= 1
    width = max(1, width)
    return (width, height), ((canvas[0] - width) // 2,
                             round((canvas[1] - height) * 3 / 7)), scale

def encode(canvas, profile):
    exif = Image.Exif()
    exif[282] = 600
    exif[283] = 600
    exif[296] = 2
    for quality in range(100, 0, -1):
        buffer = BytesIO()
        canvas.save(buffer, 'JPEG', quality=quality, subsampling=0,
                    optimize=True, dpi=(600, 600), exif=exif,
                    **({'icc_profile': profile} if profile else {}))
        data = buffer.getvalue()
        if len(data) <= LIMIT:
            with Image.open(BytesIO(data)) as check:
                check.load()
                assert check.format == 'JPEG' and check.size == canvas.size
                assert check.info['dpi'] == (600, 600)
                assert check.getexif()[282] == check.getexif()[283] == 600
            return data, quality
    raise ValueError('Cannot meet 13 MB cap without resizing; no output published')

def process(path, orientation=None):
    source_bytes = path.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    from product_identity import safe_folder
    relative = path.absolute().relative_to(SOURCE.absolute())
    if path.resolve() != path.absolute():
        raise ValueError('Source must not be a symlink/junction')
    if len(relative.parts) == 3:
        category, product_id, filename = relative.parts
        if filename != f'{product_id}_original_ratio.jpg':
            raise ValueError('Expected product original-ratio filename')
        folder = safe_folder(DESTINATION, category, product_id)
        stem = product_id
    elif len(relative.parts) == 1:
        folder = safe_folder(DESTINATION)
        stem = path.stem
    else:
        raise ValueError('Expected category/product/original-ratio source')
    records = []
    with Image.open(BytesIO(source_bytes)) as original:
        original.load()
        if original.mode not in ('RGB', 'L'):
            raise ValueError(f'Unsupported mode {original.mode}; expected cleaned RGB/L product')
        if original.getexif().get(274, 1) != 1:
            raise ValueError('Source has unapplied EXIF orientation; review source first')
        portrait = orientation == 'portrait' or (orientation is None and original.height > original.width)
        ratios = [('2x3', (4000, 6000)), ('3x4', (4500, 6000)),
                  ('4x5', (4000, 5000)), ('iso_paper', (4961, 7016))] if portrait else LANDSCAPE
        # Grayscale requires RGB solely to represent the requested warm canvas.
        product = original if original.mode == 'RGB' else original.convert('RGB')
        for suffix, dimensions in ratios:
            output = folder / f'{stem}_{suffix}.jpg'
            if output.is_symlink():
                raise ValueError(f'Output must not be a symlink: {output}')
            if output.exists() and len(relative.parts) == 3:
                print(f'Already exported: {output}', flush=True)
                continue
            if output.exists():
                raise FileExistsError(f'Refusing to overwrite {output}')
            target, position, scale = geometry(product.size, dimensions)
            canvas = Image.new('RGB', dimensions, '#f8f7f2')
            resized = product.resize(target, Image.Resampling.LANCZOS)
            canvas.paste(resized, position)
            data, quality = encode(canvas, original.info.get('icc_profile'))
            # Exclusive publication also protects existing files from concurrent runs.
            with output.open('xb') as stream:
                stream.write(data)
            records.append(dict(source=relative.as_posix(), output=output.relative_to(DESTINATION.resolve()).as_posix(), canvas=dimensions,
                                placed=target, position=position, scale=scale,
                                bytes=len(data), quality=quality, dpi=600,
                                source_sha256=digest))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Source changed during processing')
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help='Optional filenames in LC OUTPUT')
    parser.add_argument('--orientation', choices=['landscape', 'portrait'],
                        help='Reviewed visual orientation for nearly square products; no rotation')
    args = parser.parse_args()
    if DESTINATION.resolve() != DESTINATION.absolute():
        raise ValueError('Output folder must not be a junction/symlink')
    paths = [SOURCE / n for n in args.names] if args.names else sorted(
        p for p in SOURCE.rglob('*') if p.is_file() and (len(p.relative_to(SOURCE).parts) == 1 or (len(p.relative_to(SOURCE).parts) == 3 and p.name == f'{p.parent.name}_original_ratio.jpg')) and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'})
    if not args.names:
        structured = [p for p in paths if len(p.relative_to(SOURCE).parts) == 3]
        if structured:
            paths = structured
    if not paths:
        raise ValueError('No cleaned products found in LC OUTPUT')
    for p in paths:
        if not p.resolve().is_relative_to(SOURCE.resolve()) or p.resolve() != p.absolute() or not p.is_file():
            raise ValueError(f'Expected a top-level LC OUTPUT file: {p}')
    outputs = [str(p.relative_to(SOURCE).parent / p.stem).casefold() for p in paths]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Duplicate stems would collide in flat output folder')
    DESTINATION.mkdir(exist_ok=True)
    report = []
    for p in paths:
        report.extend(process(p, args.orientation))
        print(f'Completed {p.name}', flush=True)
    print(json.dumps(report, indent=2))
    (Path(__file__).parent / 'ratio_validation.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
