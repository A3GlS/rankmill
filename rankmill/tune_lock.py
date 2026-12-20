"""Serialize CLI tune sessions targeting the same output directory."""

import sqlite3
from contextlib import closing, contextmanager


@contextmanager
def tune_lock(out):
    """Hold a SQLite write lock until the tuning command exits."""
    out.mkdir(parents=True, exist_ok=True)
    # Keep the database file in place. Removing it could give another process
    # a new inode and a different lock while the first one is still active.
    try:
        database = sqlite3.connect(out / ".tune-lock.sqlite", timeout=0)
    except sqlite3.Error as exc:
        raise ValueError(f"cannot lock tuning directory {out}: {exc}") from exc
    with closing(database) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise ValueError(f"cannot lock tuning directory {out}: {exc}") from exc
            raise ValueError(f"a tune command is already using {out}") from None
        yield
