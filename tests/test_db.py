import json
import shutil
import sqlite3
import threading

import pytest

from ragstudio import config
from ragstudio.core.settings import InvalidSetting, UnknownSetting
from ragstudio.db import migrate
from ragstudio.db.connection import connect


class TestConfig:
    def test_home_override(self, home):
        assert config.home() == home
        assert config.db_path().parent == home

    def test_default_home_is_outside_the_project(self, monkeypatch, tmp_path):
        monkeypatch.delenv("RAGSTUDIO_HOME")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        assert config.home() == tmp_path / "RagStudio"
        assert config.PACKAGE.parent not in config.home().parents


class TestConnection:
    def test_pragmas(self, home):
        connection = connect(home / "x.db")
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


class TestMigrations:
    def test_numbering_has_no_gaps(self):
        assert [number for number, _ in migrate.migrations()] == list(range(1, len(migrate.migrations()) + 1))

    def test_applies_all_then_nothing(self, home):
        connection = connect(home / "x.db")
        latest = len(migrate.migrations())
        assert migrate.apply(connection) == latest
        assert migrate.version(connection) == latest
        assert migrate.apply(connection) == latest
        assert connection.execute("SELECT count(*) FROM settings").fetchone()[0] == 0

    def test_failing_migration_leaves_previous_version(self, home, tmp_path):
        folder = tmp_path / "migrations"
        folder.mkdir()
        (folder / "0001_ok.sql").write_text("CREATE TABLE a (x INTEGER);")
        (folder / "0002_broken.sql").write_text("CREATE TABLE b (x INTEGER); CREATE TABLE a (y);")
        connection = connect(home / "x.db")
        with pytest.raises(sqlite3.Error):
            migrate.apply(connection, folder)
        assert migrate.version(connection) == 1
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert "b" not in tables

    def test_document_ids_start_above_ids_stored_json_still_names(self, home, tmp_path):
        # A database from before 0011 whose newest document (7) was deleted, but a message still cites it.
        older = tmp_path / "older"
        older.mkdir()
        for number, path in migrate.migrations()[:10]:
            shutil.copy(path, older / path.name)
        connection = connect(home / "x.db")
        migrate.apply(connection, older)
        with connection:
            connection.execute("INSERT INTO documents (id, sha256, filename, stored_name, kind, page_count, "
                               "char_count, added_at) VALUES (3, 'a', 'a.txt', 'a.txt', 'txt', 1, 1, 'now')")
            connection.execute("INSERT INTO conversations (id, title, config, label, created_at, updated_at) "
                               "VALUES (1, 't', '{}', 'l', 'now', 'now')")
            connection.execute("INSERT INTO messages (conversation_id, seq, role, text, sources, citations, created_at) "
                               "VALUES (1, 1, 'assistant', 'x', ?, ?, 'now')",
                               (json.dumps([{"n": 1, "doc_id": 7}]), json.dumps([{"n": 1, "doc_id": 5}])))
        migrate.apply(connection)
        assert connection.execute("SELECT last_id FROM id_watermarks WHERE name = 'documents'").fetchone()[0] == 7

    def test_gap_in_numbering_is_refused(self, tmp_path):
        (tmp_path / "0001_a.sql").write_text("")
        (tmp_path / "0003_c.sql").write_text("")
        with pytest.raises(RuntimeError):
            migrate.migrations(tmp_path)


class TestWriter:
    def test_returns_results_and_raises_errors(self, writer):
        assert writer.write(lambda c: c.execute("SELECT 41 + 1").fetchone()[0]) == 42
        with pytest.raises(sqlite3.OperationalError):
            writer.write(lambda c: c.execute("SELECT * FROM missing"))

    def test_failed_write_is_rolled_back(self, writer, repo):
        def half_then_fail(connection):
            connection.execute("INSERT INTO settings VALUES ('ui.zoom', '115', 'now')")
            raise ValueError("boom")

        with pytest.raises(ValueError):
            writer.write(half_then_fail)
        assert repo.setting("ui.zoom") == 100

    def test_writes_from_many_threads_all_land(self, writer):
        writer.write(lambda c: c.execute("CREATE TABLE n (i INTEGER)"))
        threads = [threading.Thread(target=lambda i=i: writer.write(lambda c: c.execute("INSERT INTO n VALUES (?)", (i,))))
                   for i in range(50)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert writer.write(lambda c: c.execute("SELECT count(*) FROM n").fetchone()[0]) == 50

    def test_a_timed_out_write_either_never_happens_or_is_waited_for(self, writer):
        writer.write(lambda c: c.execute("CREATE TABLE n (i INTEGER)"))
        release = threading.Event()
        started = threading.Event()

        def long_write(connection):                 # a VACUUM, say
            started.set()
            release.wait(5)
            connection.execute("INSERT INTO n VALUES (1)")

        busy = writer.submit(long_write)
        started.wait(5)
        # Queued behind it: cancelled, and a TimeoutError means nothing was written.
        with pytest.raises(TimeoutError):
            writer.write(lambda c: c.execute("INSERT INTO n VALUES (2)"), timeout=0.05)
        release.set()
        busy.result(5)

        # Already running when the time is up: waited for, not reported as failed.
        release.clear()
        threading.Timer(1.0, release.set).start()
        writer.write(lambda c: release.wait(5) and c.execute("INSERT INTO n VALUES (3)"), timeout=0.3)
        assert sorted(r[0] for r in writer.write(lambda c: c.execute("SELECT i FROM n").fetchall())) == [1, 3]

    def test_runs_on_its_own_thread(self, writer):
        assert writer.write(lambda c: threading.current_thread().name) == "db-writer"


class TestSettings:
    def test_defaults(self, repo):
        assert repo.settings() == {"ui.language": None, "ui.zoom": 100, "window.geometry": None, "ui.collapsed": {},
                                   "models.answer": None, "models.embedding": None,
                                   "models.generator": None, "models.condense": None,
                                   "models.summaries": None, "models.judge": None,
                                   "pipeline.active": None}

    def test_round_trip(self, repo):
        repo.set_setting("ui.language", "cs")
        repo.set_setting("ui.zoom", 115)
        geometry = {"width": 1300, "height": 800, "x": 10, "y": None}
        repo.set_setting("window.geometry", geometry)
        assert repo.settings() == {"ui.language": "cs", "ui.zoom": 115, "window.geometry": geometry, "ui.collapsed": {},
                                   "models.answer": None, "models.embedding": None,
                                   "models.generator": None, "models.condense": None,
                                   "models.summaries": None, "models.judge": None,
                                   "pipeline.active": None}

    @pytest.mark.parametrize("key, value", [
        ("ui.language", "de"), ("ui.zoom", 101), ("ui.zoom", True), ("ui.zoom", "100"),
        ("window.geometry", {"width": 800, "height": 800, "x": 0, "y": 0}),
        ("window.geometry", {"width": 1300, "height": 800}),
        ("ui.collapsed", []), ("ui.collapsed", {"evals.score": 1}),
    ])
    def test_invalid_values_are_refused(self, repo, key, value):
        with pytest.raises(InvalidSetting):
            repo.set_setting(key, value)

    def test_unknown_key_is_refused(self, repo):
        with pytest.raises(UnknownSetting):
            repo.set_setting("anything", 1)
