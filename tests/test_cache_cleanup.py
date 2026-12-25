import importlib.util
import sqlite3

import pytest

from umaocr.core import ROOT

spec = importlib.util.spec_from_file_location(
    "clear_translation_cache", ROOT / "scripts/clear_translation_cache.py"
)
cleanup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleanup)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "translations.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE translations(key TEXT PRIMARY KEY, original TEXT, translated TEXT);
            CREATE TABLE corrections(original TEXT PRIMARY KEY, translated TEXT);
            INSERT INTO translations VALUES('key', '本文', '自动正文');
            INSERT INTO corrections VALUES('本文', '人工正文');
        """)
    return path


def test_clear_only_automatic_translations_and_can_run_twice(database):
    assert cleanup.clear_database(database)["deleted"] == 1
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT count(*) FROM translations").fetchone()[0] == 0
        )
        assert connection.execute("SELECT * FROM corrections").fetchall() == [
            ("本文", "人工正文")
        ]
    assert cleanup.clear_database(database)["deleted"] == 0


def test_preview_does_not_change_database(database):
    assert cleanup.clear_database(database, dry_run=True) == {
        "deleted": 0,
        "automatic": 1,
        "corrections": 1,
        "exists": True,
    }
    with sqlite3.connect(database) as connection:
        assert (
            connection.execute("SELECT count(*) FROM translations").fetchone()[0] == 1
        )


def test_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.sqlite3"
    assert not cleanup.clear_database(path)["exists"]
    assert not path.exists()


def test_locked_database_fails_without_deleting_records(database):
    with sqlite3.connect(database) as connection:
        connection.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            cleanup.clear_database(database)
        assert (
            connection.execute("SELECT count(*) FROM translations").fetchone()[0] == 1
        )


def test_running_app_refuses_cleanup(monkeypatch):
    monkeypatch.setattr(cleanup, "active_app_processes", lambda: [123])
    monkeypatch.setattr(cleanup.sys, "argv", ["clear_translation_cache.py"])
    monkeypatch.setattr(
        cleanup,
        "clear_database",
        lambda *args, **kwargs: pytest.fail("must not clear while UmaOCR is running"),
    )
    assert cleanup.main() == 1


def test_process_detection_matches_entry_path_and_relative_working_directory():
    assert cleanup.is_app_command(["python", str(ROOT / "main.py")], None, ROOT)
    assert cleanup.is_app_command(["pythonw", "main.py"], str(ROOT), ROOT)
    assert not cleanup.is_app_command(["python", "main.py"], str(ROOT.parent), ROOT)
    assert not cleanup.is_app_command(["python", "other.py"], str(ROOT), ROOT)
