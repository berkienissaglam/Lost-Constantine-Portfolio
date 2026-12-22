"""Exercise all three portfolio components using fictional, offline fixtures."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "lc-system"), str(ROOT / "lc-listing")]
from product_names import resolve_product
from lc_listing_system.description_formatting import format_description


class PortfolioSmokeTest(unittest.TestCase):
    def test_category_precedes_global_fallback(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for category, name in [("Portfolio Prints", "Example Artwork"), ("Examples", "Second Artwork")]:
                listing = root / category / "A" / "LISTING.txt"
                listing.parent.mkdir(parents=True)
                listing.write_text(f"PRODUCT NAME\n{name}\n", encoding="utf-8")
            result = resolve_product(Path("A.jpg"), "Portfolio Prints", "DEMO", root)
            self.assertEqual(result.product_name, "Example Artwork")
            with self.assertRaises(ValueError):
                resolve_product(Path("A.jpg"), "Missing Category", "DEMO", root)
            (root / "Examples" / "A").rename(root / "Examples" / "B")
            result = resolve_product(Path("B.jpg"), "Missing Category", "DEMO", root)
            self.assertEqual(result.product_name, "Second Artwork")

    def test_listing_formatter(self):
        description = "Example print\n\nA fictional print.\n\nWHAT'S INCLUDED\n\nOne sample.\n\nHOW TO PRINT & FRAME\n\nPrint locally.\n\nTHE STORY BEHIND THE PIECE\n\nMade for testing."
        formatted = format_description(description, {"product_type": "portrait"})
        self.assertIn("A fictional print.", formatted)
        self.assertIn("📁 WHAT'S INCLUDED", formatted)

    def test_pinterest_collection_plan(self):
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if shell is None or sys.platform != "win32":
            self.skipTest("Requires Windows PowerShell and Windows SQLite")
        with TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            example = ROOT / "lc-pinterest" / "sources.example.json"
            config = {key: str(base / value) for key, value in json.loads(example.read_text()).items()}
            category, title, processing_id = "Portfolio Prints", "Example Artwork", "DEMO"
            source = Path(config["original_input"]) / category / "A.jpg"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"synthetic fixture; only its hash is read")
            listing = Path(config["listing_output"]) / category / "A" / "LISTING.txt"
            listing.parent.mkdir(parents=True)
            listing.write_text(f"PRODUCT NAME\n{title}\n", encoding="utf-8")
            showcase = Path(config["total_output"]) / category / title / "Showcase"
            showcase.mkdir(parents=True)
            for role in ("mockup_01", "mockup_02", "mockup_03", "detail", "collection_includes", "real_life", "story_card"):
                (showcase / f"example_{role}.jpg").write_bytes(f"synthetic {role}".encode())
            Path(config["identity_registry"]).write_text(json.dumps([
                dict(category=category, product_name=title, processing_id=processing_id, basename="example_artwork")
            ]), encoding="utf-8")
            with sqlite3.connect(config["identity_database"]) as connection:
                connection.execute("CREATE TABLE products (category TEXT, source TEXT, digest TEXT, product TEXT)")
                connection.execute("INSERT INTO products VALUES (?, ?, ?, ?)",
                                   (category, source.name, sha256(source.read_bytes()).hexdigest(), processing_id))
            connection.close()
            config_file = base / "sources.json"
            config_file.write_text(json.dumps(config), encoding="utf-8")
            result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                     "-File", str(ROOT / "lc-pinterest" / "collect-product.ps1"),
                                     "-ProductName", title, "-ConfigPath", str(config_file)],
                                    capture_output=True, text=True, check=False, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)["plan"]
            self.assertEqual(plan["matching_id"], "A")
            self.assertEqual(len(plan["files"]), 8)
            self.assertFalse(Path(config["destination"]).exists())


if __name__ == "__main__":
    unittest.main()
