-- Settings: one row per key, the value as JSON text.
-- Keys and their allowed values are defined in core/settings.py.
CREATE TABLE settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
