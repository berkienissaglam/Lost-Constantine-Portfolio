"""Stable daily entrypoint: LC INPUT -> existing processing -> LC OUTPUT."""
from collections import Counter
import gc
import os
from pathlib import Path
import tempfile
import threading
import time
import faulthandler
import sys
import traceback
from PIL import Image

SYSTEM_DIR = Path(__file__).resolve().parent
INPUT_DIR = SYSTEM_DIR.parent / "LC INPUT"
OUTPUT_DIR = SYSTEM_DIR.parent / "LC OUTPUT"
SUPPORTED_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".dib", ".tif", ".tiff",
    ".webp", ".jp2", ".j2k", ".gif", ".hdr", ".pic", ".pbm", ".pgm",
    ".ppm", ".pnm", ".pfm", ".sr", ".ras",
})


def discover_images(input_dir):
    return sorted((path for path in input_dir.iterdir()
                   if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS),
                  key=lambda path: path.name.casefold())


def output_names(images):
    counts = Counter(path.stem.casefold() for path in images)
    used = set()
    names = []
    for path in images:
        stem = path.stem if counts[path.stem.casefold()] == 1 else path.name
        name = stem + "_final.jpg"
        index = 2
        while name.casefold() in used:
            name = stem + "_" + str(index) + "_final.jpg"
            index += 1
        used.add(name.casefold())
        names.append(name)
    return names


def validate_output(path, result):
    size = path.stat().st_size
    if not 0 < size < 15_000_000:
        raise ValueError(f"Invalid JPEG size: {size} bytes")
    with Image.open(path) as image:
        if image.format != "JPEG":
            raise ValueError("Output is not JPEG")
        image.verify()
    with Image.open(path) as image:
        image.load()
        expected = tuple(result["processed_dimensions"])
        if image.size != expected or min(expected) <= 0:
            raise ValueError(f"Unexpected dimensions: {image.size}; expected {expected}")
        exif = image.getexif()
        if (image.info.get("jfif_unit") != 1 or
                tuple(image.info.get("jfif_density", ())) != (600, 600) or
                float(exif.get(282, 0)) != 600 or float(exif.get(283, 0)) != 600 or
                exif.get(296) != 2):
            raise ValueError("Missing 600 DPI JPEG/EXIF metadata")
        print(f"Validated: {size} bytes; JPEG decode OK; {image.size}; 600 DPI", flush=True)


def legacy_batch(input_dir, output_dir, process_image):
    """Dispatch files without changing any processing parameters."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError("LC INPUT folder is missing.")
    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("LC INPUT and LC OUTPUT must be separate folders.")
    images = discover_images(input_dir)
    if not images:
        print("No supported images found in LC INPUT.", flush=True)
        return 0
    originals = [path for path in input_dir.iterdir() if path.is_file()]
    output_dir.mkdir(parents=True, exist_ok=True)
    saved, failed = 0, 0
    for index, (source, name) in enumerate(zip(images, output_names(images)), 1):
        target = output_dir / name
        temporary = None
        staging_dir = None
        print("[" + str(index) + "/" + str(len(images)) + "] " + source.name, flush=True)
        try:
            if target.is_symlink() or target.resolve().parent != output_dir:
                raise ValueError("Output must stay inside LC OUTPUT.")
            if target.exists() and any(target.samefile(original) for original in originals):
                raise ValueError("Output aliases an original input; writing was refused.")
            # Private same-volume staging; no placeholder is ever created in LC OUTPUT.
            staging_root = output_dir.parent / "LC SYSTEM" / "tmp"
            staging_root.mkdir(parents=True, exist_ok=True)
            staging_dir = tempfile.TemporaryDirectory(prefix="lc-", dir=staging_root)
            temporary = Path(staging_dir.name) / "encoded.jpg"
            # Same public pipeline, default automatic orientation, one final JPEG encode.
            started = time.monotonic()
            stop = threading.Event()
            def show_progress():
                while not stop.wait(15):
                    print("Still processing: " + source.name + " (" + str(int(time.monotonic() - started)) + " s). Please keep this window open.", flush=True)
            progress = threading.Thread(target=show_progress, daemon=True)
            progress.start()
            try:
                result = process_image(str(source), str(temporary))
            finally:
                stop.set()
                progress.join()
            validate_output(temporary, result)
            os.replace(temporary, target)
            saved += 1
        except Exception as error:
            message = " ".join(str(error).split())[:200] or type(error).__name__
            print("ERROR: " + source.name + ": " + message, flush=True)
            traceback.print_exc()
            failed += 1
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            if staging_dir is not None:
                staging_dir.cleanup()
            gc.collect()
    if failed:
        print("Finished: " + str(saved) + " saved, " + str(failed) + " failed.", flush=True)
        return 1
    print("Completed: " + str(saved) + " image(s) saved to LC OUTPUT.", flush=True)
    return 0



def run_batch(input_dir, output_dir, process_image):
    """Category dispatcher; image processing uses the unchanged public pipeline."""
    import hashlib
    from product_identity import ProductIdentity, safe_folder
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).absolute()
    if not input_dir.is_dir():
        raise FileNotFoundError("LC INPUT folder is missing.")
    if output_dir.resolve().is_relative_to(input_dir) or input_dir.is_relative_to(output_dir.resolve()):
        raise ValueError("LC INPUT and LC OUTPUT must be separate folders.")
    # Retain the former explicit top-level workflow for legacy callers.
    categories = [p for p in input_dir.iterdir() if p.is_dir()]
    if discover_images(input_dir) and not any(
            p.is_file() and p.suffix.casefold() in SUPPORTED_EXTENSIONS
            for category in categories for p in category.rglob("*")):
        return legacy_batch(input_dir, output_dir, process_image)
    legacy_failed = legacy_batch(input_dir, output_dir, process_image) if discover_images(input_dir) else 0
    output_dir = safe_folder(output_dir)
    identity = ProductIdentity(output_dir, output_dir.parent / "LC RATIO OUTPUT")
    failed = legacy_failed
    try:
        for category in sorted(input_dir.iterdir(), key=lambda p: p.name.casefold()):
            if not category.is_dir():
                continue
            if category.resolve() != category.absolute():
                raise ValueError("Input category must not be a symlink/junction")
            for source in sorted(category.rglob("*"), key=lambda p: str(p).casefold()):
                if not source.is_file() or source.suffix.casefold() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    if source.resolve() != source.absolute():
                        raise ValueError("Input must not be a symlink/junction")
                    product, digest = identity.reserve(category.name, source, source.relative_to(category).as_posix())
                    folder = safe_folder(output_dir, category.name, product)
                    target = folder / (product + "_original_ratio.jpg")
                    if target.is_symlink():
                        raise ValueError("Output must not be a symlink")
                    if target.exists():
                        print(f"Already processed: {category.name}/{product}", flush=True)
                        continue
                    staging = output_dir.parent / "LC SYSTEM" / "tmp"
                    staging.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(prefix="lc-", dir=staging) as temporary_dir:
                        temporary = Path(temporary_dir) / "encoded.jpg"
                        print(f"Processing: {category.name}/{product}: {source.name}", flush=True)
                        started = time.monotonic()
                        stop = threading.Event()
                        def show_progress():
                            while not stop.wait(15):
                                print(f"Still processing: {source.name} ({int(time.monotonic()-started)} s). Please keep this window open.", flush=True)
                        progress = threading.Thread(target=show_progress, daemon=True)
                        progress.start()
                        try:
                            result = process_image(str(source), str(temporary))
                        finally:
                            stop.set()
                            progress.join()
                        validate_output(temporary, result)
                        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                            raise RuntimeError("Source changed during processing")
                        # Same-volume exclusive publication never overwrites existing data.
                        os.link(temporary, target)
                except Exception:
                    failed += 1
                    traceback.print_exc()
                finally:
                    gc.collect()
    finally:
        identity.close()
    print(f"Completed category batch; {failed} failure(s).", flush=True)
    return 1 if failed else 0


def main():
    try:
        faulthandler.enable()
        print("LC INPUT: " + str(INPUT_DIR), flush=True)
        print("LC OUTPUT: " + str(OUTPUT_DIR), flush=True)
        print("Processing can take several minutes. Please keep this window open.", flush=True)
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        from auto_crop import auto_crop
        return run_batch(INPUT_DIR, OUTPUT_DIR, auto_crop)
    except Exception as error:
        message = " ".join(str(error).split())[:200] or type(error).__name__
        print("ERROR: " + message, flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    # Lock is released by Windows even after a crash or closing the console.
    import msvcrt
    class Tee:
        def __init__(self, console, log):
            self.console, self.log = console, log
        def write(self, text):
            self.console.write(text)
            self.log.write(text)
            self.log.flush()
        def flush(self):
            self.console.flush()
            self.log.flush()
        def fileno(self):
            return self.log.fileno()
    with (SYSTEM_DIR / "launcher.lock").open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("ERROR: LC Automation is already running. Keep its window open.", flush=True)
            raise SystemExit(1)
        with (SYSTEM_DIR / "launcher.log").open("a", encoding="utf-8", buffering=1) as log:
            sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
            print("\nLauncher session: " + time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
            print(f"Python: {sys.executable}; cwd: {Path.cwd()}", flush=True)
            code = main()
            print(f"Launcher exit: {code}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = sys.stdout.console, sys.stderr.console
        raise SystemExit(code)
