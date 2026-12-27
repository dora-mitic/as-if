"""Everything personal lives in one local SQLite file inside data/."""
import json
import sqlite3
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

SCHEMA = """
CREATE TABLE IF NOT EXISTS pins(id TEXT PRIMARY KEY, board TEXT, image TEXT, title TEXT,
    used INTEGER, odd REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS items(key TEXT PRIMARY KEY, shop TEXT, title TEXT, url TEXT, image TEXT,
    price TEXT, composition TEXT, kind TEXT, flags TEXT DEFAULT '[]');
CREATE TABLE IF NOT EXISTS ratings(key TEXT PRIMARY KEY, value REAL, note TEXT DEFAULT '',
    at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value TEXT);
"""


ADDED = [("pins", "season"), ("items", "season"), ("ratings", "choice"), ("pins", "rejected"), ("items", "special"), ("ratings", "fancy")]  # columns newer than the first version


def connect(path=None):
    path = Path(path or DATA / "taste.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    for table, column in ADDED:
        if column not in [r["name"] for r in db.execute(f"PRAGMA table_info({table})")]:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {'REAL' if column == 'special' else 'TEXT'}")
    reword(db)
    db.commit()
    return db


def reword(db):
    """Answers from the first version. "Casual" and "every day" turned out to be one answer, and nobody can
    tell which of them only meant "eh, I could wear it", so those are asked again."""
    if get_setting(db, "answers_version", 1) < 2:
        db.execute("UPDATE ratings SET choice=NULL WHERE choice IN ('casual', 'everyday')")
        db.execute("UPDATE ratings SET choice='pass' WHERE choice='maybe'")
        set_setting(db, "answers_version", 2)


def rows(db, sql, *args):
    return [dict(r) for r in db.execute(sql, args)]


def get_setting(db, name, default=None):
    r = db.execute("SELECT value FROM settings WHERE name=?", (name,)).fetchone()
    return json.loads(r[0]) if r else default


def set_setting(db, name, value):
    db.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (name, json.dumps(value)))
    db.commit()
