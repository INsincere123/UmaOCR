"""Clear disposable translation records after UmaOCR exits, preserving corrections."""

import argparse
import os
import sqlite3
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]


def is_app_command(command, cwd, root):
    entry = os.path.normcase(str((root / "main.py").resolve()))
    for argument in command[1:]:
        if Path(argument).name.lower() != "main.py":
            continue
        path = Path(argument)
        if not path.is_absolute():
            if cwd is None:
                continue
            path = Path(cwd) / path
        if os.path.normcase(str(path.resolve())) == entry:
            return True
    return (
        any(
            command[index] == "-m" and command[index + 1] in ("umaocr", "umaocr.app")
            for index in range(len(command) - 1)
        )
        and cwd is not None
        and Path(cwd).resolve() == root.resolve()
    )


def active_app_processes(root=ROOT):
    active = []
    for process in psutil.process_iter(["pid", "name"]):
        if process.pid == os.getpid() or not (process.info["name"] or "").lower().startswith(
            "python"
        ):
            continue
        try:
            command = process.cmdline()
            cwd = process.cwd()
            if is_app_command(command, cwd, root):
                active.append(process.pid)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied as error:
            # Do not claim the RAM cache is gone when a Python process cannot
            # be inspected. The user can close that process and rerun.
            raise RuntimeError(
                f"无法检查 Python 进程 {process.pid}，请关闭 UmaOCR 后重试"
            ) from error
    return active


def clear_database(path, *, dry_run=False):
    """Open only an existing database; never delete the file, WAL, or corrections."""
    path = Path(path).resolve()
    if not path.exists():
        return {"deleted": 0, "automatic": 0, "corrections": 0, "exists": False}
    connection = sqlite3.connect(
        path.as_uri() + ("?mode=ro" if dry_run else "?mode=rw"), uri=True, timeout=2
    )
    try:
        if not dry_run:
            connection.execute("BEGIN IMMEDIATE")
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if not {"translations", "corrections"}.issubset(tables):
            raise RuntimeError("数据库缺少 translations／corrections 表，已停止清理")
        automatic = connection.execute("SELECT count(*) FROM translations").fetchone()[
            0
        ]
        corrections = connection.execute("SELECT count(*) FROM corrections").fetchone()[
            0
        ]
        if not dry_run:
            if "translation_dependencies" in tables:
                connection.execute("DELETE FROM translation_dependencies")
            if "translation_metadata" in tables:
                connection.execute("DELETE FROM translation_metadata")
            connection.execute("DELETE FROM translations")
            connection.commit()
        return {
            "deleted": 0 if dry_run else automatic,
            "automatic": automatic,
            "corrections": corrections,
            "exists": True,
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(
        description="清空自动翻译缓存，保留人工修正、菜单词典和术语表。请先正常退出 UmaOCR。"
    )
    parser.add_argument("--dry-run", action="store_true", help="仅查看数量，不删除缓存")
    args = parser.parse_args()
    try:
        if not args.dry_run:
            active = active_app_processes()
            if active:
                raise RuntimeError(
                    "UmaOCR 仍在运行（PID："
                    + ", ".join(map(str, active))
                    + "）。请正常关闭窗口，等待程序退出后再运行本脚本；本次没有清理缓存。"
                )
        result = clear_database(
            ROOT / "data/translations.sqlite3", dry_run=args.dry_run
        )
        if args.dry_run:
            print(
                f"仅查看：自动译文 {result['automatic']} 条，人工修正 {result['corrections']} 条。未清理缓存。"
            )
        else:
            print(f"已清空 SQLite 自动译文：{result['deleted']} 条。")
            print(
                "UmaOCR 已退出，进程内翻译缓存已随退出释放；下次启动从空自动缓存开始。"
            )
            print(
                f"保留人工修正 {result['corrections']} 条，以及菜单词典、游戏术语和个人术语。"
            )
            print("这些词典和人工修正仍会直接返回译文，不属于自动缓存。")
        if not result["exists"]:
            print("数据库尚不存在，无需清理，也未创建数据库。")
        return 0
    except Exception as error:
        print(f"缓存清理失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
