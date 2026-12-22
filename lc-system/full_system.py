"""Run the existing LC stages, then copy this run's product deliverables."""
from dataclasses import dataclass
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import subprocess
import sys
import traceback

from run import SUPPORTED_EXTENSIONS
from total_output import copy_products
from product_names import resolve_product
from real_life_photo import create_photos

SYSTEM = Path(__file__).resolve().parent
STAGES = ('run.py', 'ratio_layout.py', 'mockup_stage.py')


@dataclass(frozen=True)
class CapturedInput:
    path: Path
    category: str | None
    source: str
    digest: str

    @property
    def matching_id(self):
        return self.path.stem


@dataclass(frozen=True)
class MappedProduct:
    captured_input: CapturedInput
    category: str
    processing_id: str


def capture_inputs(input_dir):
    """Capture paths and content identities before any stage is launched."""
    input_dir = Path(input_dir).resolve(strict=True)
    captured = []
    for path in sorted(input_dir.rglob('*'), key=lambda p: str(p).casefold()):
        if not path.is_file() or path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
            continue
        if path.resolve() != path.absolute():
            raise ValueError(f'Input must not use symlinks/junctions: {path}')
        relative = path.relative_to(input_dir)
        category = relative.parts[0] if len(relative.parts) > 1 else None
        source = Path(*relative.parts[1:]).as_posix() if category else path.name
        captured.append(CapturedInput(path, category, source,
                                      hashlib.sha256(path.read_bytes()).hexdigest()))
    return captured


def map_products(captured, database):
    """Read existing reservations only; never create or allocate identities."""
    products, failed = [], False
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro',
                                uri=True)) as registry:
        for item in captured:
            if item.category is None:
                print(f'WARNING: Uncategorized input has no product identity: {item.path}', flush=True)
                failed = True
                continue
            try:
                if hashlib.sha256(item.path.read_bytes()).hexdigest() != item.digest:
                    raise ValueError('Input changed since the full run started')
                row = registry.execute(
                    'SELECT product FROM products WHERE category=? AND source=? AND digest=?',
                    (item.category, item.source, item.digest)).fetchone()
                if row is None:
                    raise ValueError('No matching product identity in the existing registry')
                products.append(MappedProduct(item, item.category, row[0]))
            except (OSError, ValueError) as error:
                print(f'WARNING: {item.path}: {error}', flush=True)
                failed = True
    return products, failed


def run_full_system(system_dir=SYSTEM):
    system_dir = Path(system_dir).resolve()
    desktop = system_dir.parent
    captured = capture_inputs(desktop / 'LC INPUT')
    print(f'Captured {len(captured)} input image(s).', flush=True)
    if not captured:
        print('No input images; nothing to run or copy.', flush=True)
        return 0
    for name in STAGES:
        print(f'\nStarting {name}', flush=True)
        result = subprocess.run([sys.executable, '-B', '-u', str(system_dir / name)],
                                cwd=system_dir)
        if result.returncode:
            print(f'ERROR: {name} stopped with exit code {result.returncode}; '
                  'later stages and aggregation were not run.', flush=True)
            return result.returncode
    products, mapping_failed = map_products(
        captured, desktop / 'LC OUTPUT' / '.product_identity.sqlite3')
    generated_real_life = set()
    display_failed = create_photos(desktop, products, generated=generated_real_life)
    named_products, metadata_failed = [], False
    for product in products:
        item = product.captured_input
        try:
            named = resolve_product(item.path, product.category, product.processing_id,
                                    desktop / 'LC listing output')
            named_products.append(named)
            print(f'Naming: {item.path} -> listing ID {item.matching_id} -> '
                  f'{product.category}/{product.processing_id} -> {named.product_name}', flush=True)
        except (OSError, ValueError) as error:
            print(f'WARNING: {item.path} (listing ID {item.matching_id}, '
                  f'processing ID {product.processing_id}): {error}', flush=True)
            metadata_failed = True
    copy_failed = copy_products(desktop, named_products, generated_real_life=generated_real_life)
    code = 1 if mapping_failed or metadata_failed or copy_failed or display_failed else 0
    print('Full system completed.' if code == 0 else
          'WARNING: Full system finished with incomplete display or total output; see warnings above.',
          flush=True)
    return code


def main():
    try:
        return run_full_system()
    except KeyboardInterrupt:
        print('\nERROR: Full system cancelled; later stages will not run.', flush=True)
        return 130
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
