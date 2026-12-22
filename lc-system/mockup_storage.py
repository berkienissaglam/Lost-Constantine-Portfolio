"""Mockup metadata, locks, staging and backups live exclusively in LC SYSTEM."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import uuid

SYSTEM = Path(__file__).resolve().parent
STATE_ROOT = SYSTEM / 'mockup_state'
STAGE_ROOT = SYSTEM / 'tmp' / 'mockup-stage'
ARCHIVE_ROOT = SYSTEM / 'archive' / 'mockup-revisions'


def destination_key(destination):
    return hashlib.sha256(str(Path(destination).resolve()).casefold().encode()).hexdigest()[:16]


def state_dir(destination):
    path = STATE_ROOT / destination_key(destination)
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def record_path(destination, category, product):
    for name in (category, product):
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Invalid product identity')
    return state_dir(destination) / 'products' / category / (product + '.json')


def verify(folder, record, names):
    if set(record.get('files', {})) != set(names):
        raise ValueError(f'Unrecognized product record; preserved: {folder}')
    if {p.name for p in folder.iterdir()} != set(names):
        raise ValueError(f'Unexpected product contents; preserved: {folder}')
    for name in names:
        p = folder / name
        if p.is_symlink() or p.is_junction() or not p.is_file():
            raise ValueError(f'Unsafe product entry: {p}')
        if hashlib.sha256(p.read_bytes()).hexdigest() != record['files'][name]:
            raise ValueError(f'Existing output changed; preserved: {p}')


@contextmanager
def run_lock(destination):
    import msvcrt
    with (state_dir(destination) / 'run.lock').open('a+b') as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another mockup run is active') from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def migrate_legacy(destination):
    """Archive legacy helpers without discarding data; import old product records."""
    relocated = []
    if not destination.exists(): return relocated
    old_lock = destination / '.mockup.lock'
    if old_lock.exists():
        import msvcrt
        with old_lock.open('r+b') as f:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Legacy mockup run is active; migration deferred') from exc
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    archive = ARCHIVE_ROOT / destination_key(destination) / ('legacy-' + uuid.uuid4().hex)
    for p in sorted(destination.rglob('*')):
        if p.is_symlink() or p.is_junction():
            raise ValueError(f'Unsafe output entry; preserved: {p}')
        if not p.is_file(): continue
        rel = p.relative_to(destination)
        parts = rel.parts
        if len(parts) == 3 and (p.name == f'{parts[1]} Detail.jpg' or p.name in [f'{parts[1]} mockup {i:02d}.jpg' for i in range(1,5)]):
            continue
        if p.name == '.mockup-manifest.json' and len(parts) == 3:
            record = record_path(destination, parts[0], parts[1])
            if not record.exists():
                atomic_json(record, json.loads(p.read_text(encoding='utf-8')))
        target = archive / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        if hashlib.sha256(p.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
            raise RuntimeError('Legacy archive verification failed')
        p.unlink()
        relocated.append({'from':str(p), 'to':str(target)})
    # Empty abandoned staging directories are operational clutter, not categories.
    for p in sorted(destination.rglob('.mockup-pending-*'), reverse=True):
        if p.is_dir() and not any(p.iterdir()): p.rmdir()
    return relocated


def recover(destination, category, product, folder, names):
    record = record_path(destination, category, product)
    pending = record.with_suffix('.pending.json')
    if not pending.exists(): return
    transaction = json.loads(pending.read_text(encoding='utf-8'))
    if folder.exists():
        try:
            verify(folder, transaction['new'], names)
        except ValueError:
            # If the old folder is still present, publication never began.
            if not record.exists(): raise
            verify(folder, json.loads(record.read_text(encoding='utf-8')), names)
        else:
            atomic_json(record, transaction['new'])
    elif transaction.get('backup'):
        backup = Path(transaction['backup']).resolve()
        if ARCHIVE_ROOT.resolve() not in backup.parents or backup.is_symlink():
            raise ValueError('Invalid recovery backup')
        if not record.exists(): raise ValueError('Missing recovery record')
        verify(backup, json.loads(record.read_text(encoding='utf-8')), names)
        backup.rename(folder)
    pending.unlink()


def publish(stage, folder, destination, category, product, new, old):
    record = record_path(destination, category, product)
    backup = ARCHIVE_ROOT / destination_key(destination) / category / product / uuid.uuid4().hex if old else None
    if folder.drive.casefold() != stage.drive.casefold():
        raise ValueError('Atomic publication requires output and LC SYSTEM on the same drive')
    pending = record.with_suffix('.pending.json')
    atomic_json(pending, {'new':new, 'backup':str(backup) if backup else None})
    if folder.exists():
        if old is None: raise FileExistsError('Product appeared concurrently; preserved')
        verify(folder, old, new['files'])
        backup.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(backup)
    try:
        stage.rename(folder)
    except Exception:
        if backup and backup.exists() and not folder.exists(): backup.rename(folder)
        raise
    atomic_json(record, new)
    pending.unlink()
    return str(backup) if backup else None


def normalize_output(destination, active_categories, current_products):
    """Explicit archive-only normalization; preserve default rerun semantics."""
    destination = Path(destination).resolve()
    archive = ARCHIVE_ROOT.resolve() / destination_key(destination) / ('normalization-' + uuid.uuid4().hex)
    if destination == archive or destination in archive.parents or archive in destination.parents:
        raise ValueError('Normalization archive must be separate from output')
    planned = []
    for category in sorted(destination.iterdir()):
        if category.is_symlink() or category.is_junction():
            raise ValueError('Unsafe output entry; normalization refused')
        if not category.is_dir():
            continue  # Existing helper migration handles root files.
        if category.name not in active_categories:
            planned.append(category)
        else:
            for product in sorted(category.iterdir()):
                if product.is_symlink() or product.is_junction():
                    raise ValueError('Unsafe product entry; normalization refused')
                if product.is_dir() and (category.name, product.name) not in current_products:
                    planned.append(product)
    # Preflight all targets before moving anything; retain each original relative path.
    fingerprints = {}
    for folder in planned:
        if destination not in folder.resolve().parents:
            raise ValueError('Archive source escapes destination')
        for p in folder.rglob('*'):
            if p.is_symlink() or p.is_junction():
                raise ValueError('Unsafe archived entry; normalization refused')
        fingerprints[str(folder)] = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in folder.rglob('*') if p.is_file()}
    moved = []
    for folder in planned:
        target = archive / folder.relative_to(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(target)
        actual = {str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in target.rglob('*') if p.is_file()}
        if actual != fingerprints[str(folder)]:
            target.rename(folder)
            raise RuntimeError('Normalization archive verification failed; source restored')
        moved.append(dict(source=str(folder), archive=str(target), files=actual))
    if moved:
        atomic_json(archive / 'normalization-manifest.json', {'moves': moved})
    return moved
