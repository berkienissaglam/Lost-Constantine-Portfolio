"""Convenient copies of selected LC products; canonical outputs stay unchanged."""
from pathlib import Path
import json
import hashlib
import os
import re
import shutil
import tempfile
import unicodedata

from PIL import Image
from product_names import NamedProduct, safe_basename, validate_component
from product_delivery import create_delivery

PORTRAIT_RATIOS = ('2x3', '3x4', '4x5', 'iso_paper')
LANDSCAPE_RATIOS = ('3x2', '4x3', '5x4', 'iso_paper')
ALL_RATIOS = tuple(dict.fromkeys(PORTRAIT_RATIOS + LANDSCAPE_RATIOS))


def plain_path(path):
    path = Path(path).absolute()
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f'Refusing symlink/junction path: {path}')
    return path


def name_key(value):
    return unicodedata.normalize('NFC', value).casefold()


def save_owners(record, owners):
    """Keep the previous ownership list intact if a metadata write fails."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=record.parent,
                                     prefix='total-names-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(owners, stream, indent=2, ensure_ascii=False)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(record)
    finally:
        temporary.unlink(missing_ok=True)


def naming_plans(total, products, owners):
    """Reject conflicting names before any current product is copied."""
    plans, failed = [], False
    groups = {}
    for item in products:
        try:
            if not isinstance(item, NamedProduct):
                raise ValueError('Final copies require resolved PRODUCT NAME metadata')
            for value in (item.category, item.processing_id, item.product_name):
                validate_component(value)
            if item.basename != safe_basename(item.product_name):
                raise ValueError('PRODUCT NAME basename mismatch')
            target = plain_path(total / item.category / item.product_name)
            validate_component(item.basename + '_original_ratio.jpg')
            longest = target / 'Showcase' / (item.basename + '_story_card.png')
            validate_component(longest.name)
            if len(str(longest).encode('utf-16-le')) // 2 >= 260:
                raise ValueError(f'Final destination path is too long: {longest}')
            index = len(plans)
            plans.append((item, target))
            for role, value in (('folder', item.product_name), ('basename', item.basename)):
                groups.setdefault((name_key(item.category), role, name_key(value)), []).append(index)
        except (OSError, ValueError) as error:
            print(f'WARNING: {item}: {error}', flush=True)
            failed = True
    blocked = set()
    for key, indexes in groups.items():
        if len(indexes) > 1:
            blocked.update(indexes)
            labels = ', '.join(str(plans[i][0].input_path) for i in indexes)
            print(f'WARNING: Naming collision ({key[1]}): {labels}', flush=True)
            failed = True
    valid = []
    for index, (item, target) in enumerate(plans):
        if index in blocked:
            continue
        identity = (name_key(item.category), name_key(item.processing_id))
        matching_owner = False
        conflict = False
        for owner in owners:
            same_category = name_key(owner['category']) == name_key(item.category)
            same_folder = same_category and name_key(owner['product_name']) == name_key(item.product_name)
            same_base = same_category and owner['basename'] == item.basename
            if same_folder or same_base:
                owner_id = (name_key(owner['category']), name_key(owner['processing_id']))
                if owner_id != identity:
                    conflict = True
                elif same_folder:
                    matching_owner = True
        if conflict or (target.exists() and not matching_owner):
            print(f'WARNING: {item.input_path}: final destination/name is already '
                  f'in use or untracked; preserved: {target}', flush=True)
            failed = True
            continue
        valid.append((item, target))
    return valid, failed


def fingerprint(path):
    with plain_path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_display(source, destination, published=None):
    source, destination = plain_path(source), plain_path(destination)
    if not source.is_file():
        raise FileNotFoundError(f'Missing display asset: {source}')
    if destination.exists() and (not destination.is_file() or destination.stat().st_nlink > 1):
        raise ValueError(f'Refusing hard-linked destination or non-regular file: {destination}')
    expected = fingerprint(source)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.lc-',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        shutil.copy2(source, temporary)
        if fingerprint(temporary) != expected or fingerprint(source) != expected:
            raise ValueError(f'Display copy validation failed: {destination}')
        plain_path(destination)
        if destination.exists() and (not destination.is_file() or destination.stat().st_nlink > 1):
            raise ValueError(f'Unsafe display destination: {destination}')
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if published is not None:
        published[destination] = expected


def tree_inventory(folder):
    """Include empty directories and reject redirects before any legacy removal."""
    folder = plain_path(folder)
    if not folder.is_dir():
        raise ValueError(f'Expected a regular legacy/canonical folder: {folder}')
    result = {}
    def walk_error(error):
        raise error
    for root, directories, files in os.walk(folder, onerror=walk_error):
        for name in directories + files:
            path = plain_path(Path(root) / name)
            relative = path.relative_to(folder)
            if path.is_dir():
                result[relative] = ('dir', None)
            elif path.is_file() and path.stat().st_nlink == 1:
                result[relative] = ('file', fingerprint(path))
            else:
                raise ValueError(f'Unrecognized or linked legacy content: {path}')
    return result


def cleanup_legacy(desktop, target, published, owned_before):
    """Only delete verified duplicates in an already-owned final product folder."""
    legacy = []
    for destination, expected in published.items():
        old = plain_path(target / destination.name)
        if not old.exists():
            continue
        if (not owned_before or not old.is_file() or old.stat().st_nlink != 1
                or fingerprint(old) != expected or fingerprint(destination) != expected):
            raise ValueError(f'Legacy root display asset changed/unknown; preserved: {old}')
        legacy.append((old, expected))
    thanks = plain_path(target / 'thank you')
    tree = None
    if thanks.exists():
        if not owned_before or thanks.parent != target:
            raise ValueError(f'Unowned root thank-you folder preserved: {thanks}')
        tree = tree_inventory(thanks)
        if tree != tree_inventory(desktop / 'Additional assets' / 'thank you'):
            raise ValueError(f'Root thank-you folder contains changed/unknown files; preserved: {thanks}')
    # All comparisons complete before deleting any root display/support copy.
    for old, expected in legacy:
        if fingerprint(old) != expected:
            raise ValueError(f'Legacy root display changed before cleanup: {old}')
        old.unlink()
    if tree is not None:
        if tree_inventory(thanks) != tree:
            raise ValueError(f'Root thank-you folder changed before cleanup: {thanks}')
        for relative, (kind, _) in sorted(tree.items(), key=lambda pair: len(pair[0].parts), reverse=True):
            path = plain_path(thanks / relative)
            if kind == 'dir':
                path.rmdir()
            else:
                path.unlink()
        thanks.rmdir()


def copy_supplemental(desktop, original, target, label, published=None):
    """Copy shared bytes; only the canonical original decides collection artwork."""
    failed = False
    orientation = None
    try:
        with Image.open(plain_path(original)) as image:
            image.load()
            width, height = image.size
        if width == height:
            raise ValueError(f'Square/ambiguous original_ratio ({width}x{height}); '
                             'no collection graphic selected')
        orientation = 'horizontal' if width > height else 'vertical'
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        print(f'WARNING: {label}: supplemental package incomplete: {error}; '
              'any previous collection_includes.png is not current success.', flush=True)
        failed = True
    try:
        assets = plain_path(desktop / 'Additional assets')
        if not assets.is_dir():
            raise FileNotFoundError(f'Additional assets folder missing: {assets}')
    except (OSError, ValueError) as error:
        print(f'WARNING: {label}: supplemental package incomplete: {error}', flush=True)
        return True
    sources = [('video for all of them.mp4', 'video for all of them.mp4')]
    if orientation:
        sources.append((orientation + '.png', 'collection_includes.png'))
        print(f'Supplemental orientation: {label}: {orientation} '
              f'from canonical original_ratio ({width}x{height})', flush=True)
    copied = 0
    for source_name, destination_name in sources:
        try:
            source = plain_path(assets / source_name)
            if not source.is_file():
                raise FileNotFoundError(f'Missing supplemental asset: {source}')
            destination = plain_path(target / destination_name)
            if destination.exists() and destination.stat().st_nlink > 1:
                raise ValueError(f'Refusing hard-linked destination: {destination}')
            copy_display(source, destination, published)
            copied += 1
        except (OSError, ValueError) as error:
            print(f'WARNING: {label}: supplemental package incomplete '
                  f'({destination_name}): {error}; previous copies do not count as current success.',
                  flush=True)
            failed = True
    print(f'Copied {copied} supplemental file(s) for {label}', flush=True)
    return failed


def copy_story_card(desktop, item, target, published=None):
    """Use the already-resolved listing folder; never search or render a card."""
    validate_component(item.matching_id)
    root = plain_path(desktop / 'LC listing output')
    listing = plain_path(item.listing_path)
    folder = listing.parent
    if (root not in folder.parents or len(folder.relative_to(root).parts) < 2
            or listing.name != 'LISTING.txt' or folder.name != item.matching_id):
        raise ValueError(f'Invalid resolved Story Card listing folder: {folder}')
    source = plain_path(folder / f'{item.matching_id} Story Card.png')
    if not source.is_file():
        raise FileNotFoundError(f'Missing/non-regular Story Card source: {source}')
    destination = plain_path(target / f'{item.basename}_story_card.png')
    if destination.exists() and (not destination.is_file() or destination.stat().st_nlink > 1):
        raise ValueError(f'Unsafe Story Card destination: {destination}')
    copy_display(source, destination, published)


def copy_products(desktop, products, *, generated_real_life=None):
    """Return True if any requested product has a missing or uncopyable asset."""
    desktop = Path(desktop).resolve()
    total = plain_path(desktop / 'LC TOTAL OUTPUT')
    products = list(products)
    if not products:
        return False
    # A small ownership list prevents cross-run name collisions. No output migration.
    try:
        record = plain_path(desktop / 'LC SYSTEM' / 'total_output_names.json')
        owners = json.loads(record.read_text(encoding='utf-8')) if record.exists() else []
        if not isinstance(owners, list):
            raise ValueError('Invalid total-output naming record')
        for owner in owners:
            for field in ('category', 'processing_id', 'product_name', 'basename'):
                validate_component(owner[field])
            if owner['basename'] != safe_basename(owner['product_name']):
                raise ValueError('Invalid basename in naming record')
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'WARNING: Cannot safely read final-output naming ownership: {error}', flush=True)
        return True
    plans, failed = naming_plans(total, products, owners)
    for item, target in plans:
        product_failed = False
        category, product = item.category, item.processing_id
        label = f'{category}/{product}'
        try:
            for name in (category, product):
                if not name or name in ('.', '..') or Path(name).name != name:
                    raise ValueError('Unsafe Category/Product ID')
            original = plain_path(desktop / 'LC OUTPUT' / category / product /
                                  f'{product}_original_ratio.jpg')
            ratios = plain_path(desktop / 'LC RATIO OUTPUT' / category / product)
            mockups = plain_path(desktop / 'LC MOCKUP OUTPUT' / category / product)
            sources = [(original, '_original_ratio')]
            # A full run supplies only successful current-run publications. Never
            # infer generation success from a retained file left by an older run.
            if generated_real_life is not None:
                showcase = original.parent / f'{product}_real_life.jpg'
                if showcase in generated_real_life:
                    sources.append((showcase, '_real_life'))
                else:
                    print(f'WARNING: {label}: showcase asset unavailable for copying; '
                          'not generated successfully in this run. Any previous '
                          'showcase is not current-run success.', flush=True)
                    failed = True
                    product_failed = True
            expected_ratios = ()
            try:
                with Image.open(original) as image:
                    expected_ratios = PORTRAIT_RATIOS if image.height > image.width else LANDSCAPE_RATIOS
            except (OSError, ValueError) as error:
                print(f'WARNING: {label}: Cannot read original-ratio image: {error}', flush=True)
                failed = True
                product_failed = True
            # Copy every recognized ratio export, and report missing required ratios.
            sources.extend((ratios / f'{product}_{suffix}.jpg', '_' + suffix) for suffix in ALL_RATIOS
                           if suffix in expected_ratios or (ratios / f'{product}_{suffix}.jpg').exists())
            sources.extend((mockups / f'{product} mockup {i:02d}.jpg', f'_mockup_{i:02d}') for i in range(1, 5))
            for extra in sorted(mockups.glob(f'{product} mockup *.jpg')):
                match = re.fullmatch(re.escape(product) + r' mockup (\d{2,})\.jpg', extra.name)
                if match and int(match[1]) > 4:
                    sources.append((extra, f'_mockup_{match[1]}'))
            sources.append((mockups / f'{product} Detail.jpg', '_detail'))
            ownership = dict(category=category, processing_id=product,
                             product_name=item.product_name, basename=item.basename)
            owned_before = ownership in owners
            if ownership not in owners:
                owners.append(ownership)
                record.parent.mkdir(parents=True, exist_ok=True)
                save_owners(record, owners)
            target.mkdir(parents=True, exist_ok=True)
            showcase_dir = plain_path(target / 'Showcase')
            showcase_dir.mkdir(exist_ok=True)
            published = {}
            copied = 0
            current_artwork = set()
            for source, suffix in sources:
                try:
                    source = plain_path(source)
                    if not source.is_file():
                        raise FileNotFoundError(f'Missing required deliverable: {source}')
                    delivery = suffix in ('_original_ratio', *('_' + ratio for ratio in ALL_RATIOS))
                    destination = plain_path((target if delivery else showcase_dir) / (item.basename + suffix + '.jpg'))
                    if destination.exists() and destination.stat().st_nlink > 1:
                        raise ValueError(f'Refusing hard-linked destination: {destination}')
                    if delivery:
                        shutil.copy2(source, destination)
                        current_artwork.add(destination)
                    else:
                        copy_display(source, destination, published)
                    copied += 1
                except (OSError, ValueError) as error:
                    print(f'WARNING: {label}: {error}', flush=True)
                    failed = True
                    product_failed = True
            try:
                copy_story_card(desktop, item, showcase_dir, published)
                copied += 1
            except (OSError, ValueError) as error:
                print(f'WARNING: {label} (listing ID {item.matching_id}): Story Card '
                      f'unavailable for copying: {error}. Any retained final Story Card '
                      'is not current-run success.', flush=True)
                failed = True
                product_failed = True
            print(f'Copied {copied} file(s) to LC TOTAL OUTPUT/{category}/{item.product_name}', flush=True)
            if copy_supplemental(desktop, original, showcase_dir, label, published):
                failed = True
                product_failed = True
            if create_delivery(desktop, item, original, target, current_artwork):
                failed = True
                product_failed = True
            if not product_failed:
                cleanup_legacy(desktop, target, published, owned_before)
        except (OSError, ValueError) as error:
            print(f'WARNING: {label}: {error}', flush=True)
            failed = True
    return failed
