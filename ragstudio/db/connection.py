"""Opening the database, with the three settings SQLite gets wrong by default.

They are per connection, not stored in the file, so every connection has to
come from here. One opened anywhere else silently loses its foreign keys.
"""

import sqlite3
from pathlib import Path

from .. import config


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """A connection with WAL, a busy timeout and foreign keys on.

    WAL lets readers carry on while the writer thread writes; the busy timeout
    covers the moments they still overlap. Foreign keys are off by default in
    SQLite, and without this line the REFERENCES clauses are decoration.
    """
    connection = sqlite3.connect(str(path or config.db_path()))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=5000")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection
