"""Hand-written SQL migrations, numbered, tracked in PRAGMA user_version.

A migration is a file `NNNN_name.sql` in db/migrations. The database records
the number of the last one applied in `user_version`, which SQLite keeps in the
file header, so no bookkeeping table is needed and no SQLAlchemy either.

Every schema change is a new file. A file that has been applied anywhere is
never edited: its number is already in someone's user_version and it would
never run again.
"""

import re
import sqlite3
from pathlib import Path

from .. import config

_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


def migrations(directory: Path = config.MIGRATIONS_DIR) -> list[tuple[int, Path]]:
    """All migration files, in order. Raises if the numbering has a gap or a twin."""
    found = []
    for path in directory.iterdir():
        match = _NAME.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    found.sort()
    numbers = [number for number, _ in found]
    if numbers != list(range(1, len(numbers) + 1)):
        raise RuntimeError(f"migrations must be numbered 0001, 0002, ... without gaps: {numbers}")
    return found


def version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def apply(connection: sqlite3.Connection, directory: Path = config.MIGRATIONS_DIR) -> int:
    """Applies every migration newer than the database. Returns the new version.

    Each file runs in its own transaction together with the user_version bump,
    so a failing migration leaves the database at the previous version rather
    than half-changed.
    """
    current = version(connection)
    for number, path in migrations(directory):
        if number <= current:
            continue
        script = path.read_text(encoding="utf-8")
        try:
            connection.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
        except sqlite3.Error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        current = number
    return current
