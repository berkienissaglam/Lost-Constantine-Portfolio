"""Durable per-category reservations; replace TemporaryNames for future naming."""
import hashlib
from pathlib import Path
import sqlite3


class TemporaryNames:
    def name(self, index):
        cycle, letter = divmod(index, 26)
        return chr(65 + letter) + (str(cycle + 1) if cycle else '')


class ProductIdentity:
    def __init__(self, output, ratio_output, naming=None):
        self.output = Path(output).resolve()
        self.ratio_output = Path(ratio_output).resolve()
        self.naming = naming or TemporaryNames()
        self.output.mkdir(parents=True, exist_ok=True)
        database = self.output / '.product_identity.sqlite3'
        if database.is_symlink():
            raise ValueError('Identity database must not be a symlink')
        self.db = sqlite3.connect(database, timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS products (category TEXT COLLATE NOCASE, source TEXT COLLATE NOCASE, digest TEXT, product TEXT COLLATE NOCASE, PRIMARY KEY(category,source,digest), UNIQUE(category,product))')
        self.db.commit()

    def close(self):
        self.db.close()

    def reserve(self, category, source, relative):
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row = self.db.execute('SELECT product FROM products WHERE category=? AND source=? AND digest=?', (category, relative, digest)).fetchone()
            if row:
                self.db.commit()
                return row[0], digest
            used = {r[0].casefold() for r in self.db.execute('SELECT product FROM products WHERE category=?', (category,))}
            for root in (self.output, self.ratio_output):
                folder = root / category
                if folder.exists():
                    used.update(p.name.casefold() for p in folder.iterdir())
            index = 0
            while self.naming.name(index).casefold() in used:
                index += 1
            product = self.naming.name(index)
            if Path(product).name != product or product in ('', '.', '..'):
                raise ValueError('Naming provider must return a safe folder name')
            self.db.execute('INSERT INTO products VALUES (?,?,?,?)', (category, relative, digest, product))
            self.db.commit()
            return product, digest
        except BaseException:
            self.db.rollback()
            raise


def safe_folder(root, *parts):
    root = Path(root).absolute()
    if any(p.is_symlink() or p.is_junction() for p in (root, *root.parents)):
        raise ValueError('Output root must not be a symlink/junction')
    root = root.resolve()
    current = root
    for part in parts:
        current = current / part
        if current.resolve() != current:
            raise ValueError('Output folder must not be a symlink/junction')
    current.mkdir(parents=True, exist_ok=True)
    return current
