"""Deterministic customer ZIPs built from this invocation's final artwork copies."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from PIL import Image
from product_names import safe_basename, validate_component

VERTICAL = ('2x3', '3x4', '4x5')
HORIZONTAL = ('3x2', '4x3', '5x4')
COMMON = ('iso paper.zip', 'original ratio and thank you.zip')
ARCHIVE_NAMES = frozenset(ratio + '.zip' for ratio in VERTICAL + HORIZONTAL) | frozenset(COMMON)


def plain_path(path):
    path = Path(path).absolute()
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Unsafe delivery path: {path}')
    return path


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def thank_you_members(source):
    source = plain_path(source)
    if not source.is_dir():
        raise ValueError(f'Missing/unreadable canonical thank-you source: {source}')
    members = [('thank you/', None)]
    count = 0
    def walk_error(error):
        raise error
    for root, directories, files in os.walk(source, onerror=walk_error):
        root = plain_path(root)
        for name in sorted(directories):
            directory = plain_path(root / name)
            members.append(('thank you/' + directory.relative_to(source).as_posix() + '/', None))
        for name in sorted(files):
            path = plain_path(root / name)
            if not path.is_file():
                raise ValueError(f'Invalid canonical thank-you entry: {path}')
            members.append(('thank you/' + path.relative_to(source).as_posix(), path))
            count += 1
    if count == 0:
        raise ValueError('Canonical thank-you source contains no files')
    return members


def build_zip(path, members):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name, source in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = ((0o40755 << 16) | 0x10) if source is None else ((0o100644 << 16) | 0x20)
            if source is None:
                archive.writestr(info, b'')
            else:
                info.file_size = source.stat().st_size
                with source.open('rb') as incoming, archive.open(info, 'w') as outgoing:
                    shutil.copyfileobj(incoming, outgoing)


def validate_zip(path, members, hashes):
    expected = sorted(name for name, _ in members)
    if len(expected) != len(set(expected)):
        raise ValueError('Duplicate delivery archive members')
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != expected or archive.testzip() is not None:
            raise ValueError(f'Delivery archive member/CRC validation failed: {path.name}')
        for name, source in members:
            if source is not None:
                with archive.open(name) as stream:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                if actual != hashes[source] or fingerprint(source) != hashes[source]:
                    raise ValueError(f'Delivery source/member bytes changed: {name}')


def save_record(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='delivery-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_record(path, destination, identity):
    if not path.exists():
        return {}
    record = json.loads(path.read_text(encoding='utf-8'))
    if (record.get('version') != 1 or Path(record.get('destination', '')) != destination
            or record.get('identity') != identity or not isinstance(record.get('files'), dict)):
        raise ValueError('Invalid or conflicting delivery ownership record')
    for name, hashes in record['files'].items():
        if (name not in ARCHIVE_NAMES or not isinstance(hashes, list) or not hashes
                or any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in hashes)):
            raise ValueError('Invalid delivery ownership fingerprints')
    return record['files']


def existing_archives(destination, owned):
    if not destination.exists():
        return {}
    if not destination.is_dir():
        raise ValueError(f'Product destination is not a folder: {destination}')
    found = {}
    for path in destination.iterdir():
        path = plain_path(path)
        if not path.is_file() or path.name not in owned or path.stat().st_nlink > 1:
            raise ValueError(f'Unknown/untracked delivery contents preserved: {path}')
        digest = fingerprint(path)
        if digest not in owned[path.name]:
            raise ValueError(f'Manually edited delivery archive preserved: {path}')
        found[path.name] = digest
    return found


def cleanup_artwork(target, artwork, hashes, destination, generated):
    """Remove only the five archived loose files after complete publication."""
    target = plain_path(target)
    paths = [plain_path(path) for path in artwork.values()]
    if len(paths) != 5 or len(set(paths)) != 5:
        raise ValueError('Loose artwork cleanup requires exactly five controlled files')
    for name, digest in generated.items():
        if fingerprint(plain_path(destination / name)) != digest:
            raise ValueError('Published ZIP changed before loose artwork cleanup; artwork preserved')
    # Preflight the complete cleanup list before deleting any file. Canonical
    # sources, previews, extras and other orientations are never cleanup targets.
    for path in paths:
        if (path.parent != target or not path.is_file() or path.stat().st_nlink > 1
                or fingerprint(path) != hashes[path]):
            raise ValueError(f'Loose artwork changed/unsafe; cleanup refused: {path}')
    for path in paths:
        path.unlink()


def create_delivery(desktop, item, canonical_original, target, current_artwork):
    """Return True on failure. Existing archives never imply current-run success."""
    label = f'{item.category}/{item.processing_id}'
    try:
        _create_delivery(Path(desktop), item, canonical_original, target, current_artwork)
        print(f'Delivery ZIPs completed: {label}/Product (5 archives)', flush=True)
        return False
    except Exception as error:
        print(f'WARNING: {label}: delivery package incomplete: {error}. '
              'Existing archives are not current success until publication and '
              'loose-artwork cleanup both complete.', flush=True)
        return True


def _create_delivery(desktop, item, canonical_original, target, current_artwork):
    desktop = plain_path(desktop)
    for value in (item.category, item.processing_id, item.product_name, item.basename):
        validate_component(value)
    if item.basename != safe_basename(item.product_name):
        raise ValueError('Missing/invalid PRODUCT NAME basename')
    target, canonical_original = plain_path(target), plain_path(canonical_original)
    expected_target = desktop / 'LC TOTAL OUTPUT' / item.category / item.product_name
    expected_original = desktop / 'LC OUTPUT' / item.category / item.processing_id / (item.processing_id + '_original_ratio.jpg')
    if target != expected_target or canonical_original != expected_original:
        raise ValueError('Delivery paths do not match the resolved product')
    with Image.open(canonical_original) as image:
        image.load()
        width, height = image.size
    if width == height:
        raise ValueError(f'Square/ambiguous canonical original_ratio ({width}x{height}); no ZIPs generated')
    ratios = HORIZONTAL if width > height else VERTICAL
    current = {Path(path).absolute() for path in current_artwork}
    artwork = {}
    for suffix in (*ratios, 'iso_paper', 'original_ratio'):
        path = plain_path(target / (item.basename + '_' + suffix + '.jpg'))
        if path not in current:
            raise ValueError(f'Required artwork was not copied successfully in this invocation: {path.name}')
        if not path.is_file():
            raise ValueError(f'Missing current final artwork: {path}')
        artwork[suffix] = path
    if fingerprint(canonical_original) != fingerprint(artwork['original_ratio']):
        raise ValueError('Canonical original_ratio differs from its current final copy')
    members = {ratio + '.zip': [(artwork[ratio].name, artwork[ratio])] for ratio in ratios}
    members['iso paper.zip'] = [(artwork['iso_paper'].name, artwork['iso_paper'])]
    members['original ratio and thank you.zip'] = [
        (artwork['original_ratio'].name, artwork['original_ratio']),
        *thank_you_members(desktop / 'Additional assets' / 'thank you')]
    destination = plain_path(target / 'Product')
    if any(len(str(destination / name).encode('utf-16-le')) // 2 >= 260 for name in members):
        raise ValueError('Delivery destination path is too long')
    system = plain_path(desktop / 'LC SYSTEM')
    key = hashlib.sha256(str(destination).casefold().encode('utf-8')).hexdigest()
    record_path = plain_path(system / 'product_delivery_state' / (key + '.json'))
    identity = [item.category.casefold(), item.processing_id.casefold()]
    owned = load_record(record_path, destination, identity)
    before = existing_archives(destination, owned)
    hashes = {source: fingerprint(source) for entries in members.values() for _, source in entries if source is not None}
    staging_root = plain_path(system / 'tmp' / 'product-delivery')
    if staging_root.drive.casefold() != destination.drive.casefold():
        raise ValueError('Delivery staging and Product must be on the same volume')
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='delivery-', dir=staging_root) as temporary:
        stage = Path(temporary)
        for name, entries in sorted(members.items()):
            build_zip(stage / name, entries)
            validate_zip(stage / name, entries, hashes)
        if {p.name for p in stage.iterdir()} != set(members):
            raise ValueError('Unexpected delivery archive names in staging')
        generated = {name: fingerprint(stage / name) for name in members}
        if any(fingerprint(source) != digest for source, digest in hashes.items()):
            raise ValueError('Delivery source changed before publication')
        if existing_archives(plain_path(destination), owned) != before:
            raise ValueError('Product contents changed during ZIP creation; preserved')
        # Record only verified old/new fingerprints. A retry can recognize a partial
        # publication without trusting arbitrary pre-existing or edited archives.
        planned = {name: [digest] for name, digest in before.items()}
        for name, digest in generated.items():
            planned[name] = sorted({digest, *([before[name]] if name in before else [])})
        record = dict(version=1, destination=str(destination), identity=identity,
                      complete=False, files=planned)
        destination.mkdir(parents=True, exist_ok=True)
        save_record(record_path, record)
        for name in sorted(members):
            path = plain_path(destination / name)
            if path.exists() and fingerprint(path) not in planned[name]:
                raise ValueError(f'Delivery archive changed before publication: {path}')
            os.replace(stage / name, path)
            if fingerprint(path) != generated[name]:
                raise ValueError(f'Delivery archive publication verification failed: {path}')
        found = existing_archives(destination, planned)
        for name in sorted(set(before) - set(members)):
            path = plain_path(destination / name)
            if (path.parent != destination or found.get(name) != before[name]
                    or not path.is_file() or path.stat().st_nlink > 1
                    or fingerprint(path) != before[name]):
                raise ValueError(f'Obsolete delivery archive changed; preserved: {path}')
            path.unlink()
        record.update(complete=True, files={name: [digest] for name, digest in generated.items()})
        save_record(record_path, record)
        cleanup_artwork(target, artwork, hashes, destination, generated)
