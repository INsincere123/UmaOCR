"""Reset a closed application's explicit user-data files, never model assets."""

import shutil
import tempfile
from pathlib import Path

SETTINGS = ("user-settings.json", "model-presets.json", "api-credentials.bin")
USER_DATA = ("models.json", "local-models.json", "model-info.json", "term-overrides.json",
             "menu-overrides.json", "translations.sqlite3", "translations.sqlite3-wal", "translations.sqlite3-shm")


def reset_user_data(root, *, all_data=False):
    directory = (Path(root) / "data").resolve()
    paths = [directory / name for name in (*SETTINGS, *(USER_DATA if all_data else ()))]
    existing = [path for path in paths if path.exists()]
    for path in existing:
        if path.is_symlink() or path.resolve().parent != directory or not path.is_file():
            raise ValueError(f"重置目标不是普通用户数据文件：{path}")
    # Keep rollback copies until every deletion succeeds. No directory recursion.
    backup = Path(tempfile.mkdtemp(prefix="umaocr-reset-"))
    cleanup = True
    try:
        for path in existing:
            shutil.copy2(path, backup / path.name)
        removed = []
        try:
            for path in existing:
                path.unlink()
                removed.append(path)
        except OSError:
            try:
                for path in removed:
                    shutil.copy2(backup / path.name, path)
            except OSError as error:
                cleanup = False
                raise RuntimeError(f"重置回滚未完成，原始文件备份保留在：{backup}") from error
            raise
    finally:
        if cleanup:
            for path in backup.iterdir():
                path.unlink()
            backup.rmdir()
