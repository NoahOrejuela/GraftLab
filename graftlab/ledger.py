"""An append-only record store in one SQLite file. Each record stores the hash of the one before it.

What the chain proves: changing, removing or reordering a past record is detected. What it cannot prove alone: someone
who can write the file could cut records off the end or rebuild the whole chain. To catch that, keep `head()` somewhere
else and pass it to `verify`.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from . import canonical
from .errors import LedgerError

GENESIS = "0" * 64
FIELDS = ("seq", "kind", "time", "parents", "base", "edit", "env", "body", "prev")
SETUP = """
CREATE TABLE IF NOT EXISTS records (
  seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, time TEXT NOT NULL, parents TEXT NOT NULL, base TEXT, edit TEXT,
  env TEXT NOT NULL, body TEXT NOT NULL, prev TEXT NOT NULL, hash TEXT NOT NULL UNIQUE);
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON records
  BEGIN SELECT RAISE(ABORT, 'ledger records cannot be changed'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON records
  BEGIN SELECT RAISE(ABORT, 'ledger records cannot be deleted'); END;
"""


class Ledger:
    def __init__(self, path: str | Path):
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(SETUP)
        except sqlite3.DatabaseError as error:
            self._db.close()
            raise LedgerError(f"{path} cannot be read as a ledger: {error}") from error

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def together(self) -> Iterator[None]:
        """Records appended inside are written all at once or, if anything fails or the process dies, not at all."""
        if self._db.in_transaction:
            yield
            return
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def append(self, kind: str, body: dict, *, parents: list[str] = (), base: str | None = None,
               edit: str | None = None, env: dict | None = None) -> dict:
        """Add one record and return it. Parents must already exist."""
        with self.together():
            last = self._db.execute("SELECT seq, hash FROM records ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, GENESIS)
            for parent in parents:
                if not 0 < _number(parent) < seq:
                    raise LedgerError(f"parent {parent} is not in the ledger")
            row = {"seq": seq, "kind": kind, "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
                   "parents": canonical.dumps(list(parents)), "base": base, "edit": edit,
                   "env": canonical.dumps(env or {}), "body": canonical.dumps(body), "prev": prev}
            row["hash"] = canonical.digest(row)
            self._db.execute(f"INSERT INTO records ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                             tuple(row.values()))
        return self.get(f"R{seq}")

    def get(self, record_id: str) -> dict:
        row = self._db.execute("SELECT * FROM records WHERE seq = ?", (_number(record_id),)).fetchone()
        if row is None:
            raise LedgerError(f"there is no record {record_id}")
        return _open(row)

    def find(self, kind: str, edit: str | None = None, **body) -> list[dict]:
        """Records of a kind, oldest first, whose edit and body fields match."""
        rows = self._db.execute("SELECT * FROM records WHERE kind = ? ORDER BY seq", (kind,))
        return [r for r in map(_open, rows)
                if (edit is None or r["edit"] == edit) and all(r["body"].get(k) == v for k, v in body.items())]

    def all(self) -> list[dict]:
        return [_open(r) for r in self._db.execute("SELECT * FROM records ORDER BY seq")]

    def head(self) -> str:
        row = self._db.execute("SELECT hash FROM records ORDER BY seq DESC LIMIT 1").fetchone()
        return row["hash"] if row else GENESIS

    def verify(self, expected_head: str | None = None) -> int:
        """Check every record against its hash and its neighbor. Returns how many were checked."""
        try:
            return _check_chain(self._db.execute("SELECT * FROM records ORDER BY seq"), expected_head)
        except sqlite3.DatabaseError as error:
            raise LedgerError(f"the ledger file is damaged: {error}") from error


def verify_copy(records: list[dict], expected_head: str | None = None) -> int:
    """The same check on records as `all` returns them, such as the copy that travels with an exported model."""
    def rows():
        prev = GENESIS
        for r in records:
            yield {"seq": _number(r["id"]), "prev": prev, **{k: r[k] for k in ("kind", "time", "base", "edit", "hash")},
                   **{k: canonical.dumps(r[k]) for k in ("parents", "env", "body")}}
            prev = r["hash"]
    try:
        return _check_chain(rows(), expected_head)
    except (KeyError, TypeError, ValueError) as error:
        raise LedgerError(f"the copy of the ledger is not readable: {type(error).__name__} {error}") from None


def _check_chain(rows: Iterable[Mapping], expected_head: str | None) -> int:
    prev, count = GENESIS, 0
    for count, row in enumerate(rows, 1):
        if row["seq"] != count or row["prev"] != prev:
            raise LedgerError(f"the chain breaks at R{row['seq']}: a record was removed, added or moved")
        if canonical.digest({k: row[k] for k in FIELDS}) != row["hash"]:
            raise LedgerError(f"R{count} was changed after it was written")
        prev = row["hash"]
    if expected_head is not None and prev != expected_head:
        raise LedgerError("the ledger does not end at the expected record")
    return count


def _number(record_id: str) -> int:
    if not isinstance(record_id, str) or not record_id[:1] == "R" or not record_id[1:].isascii() or \
            not record_id[1:].isdigit():
        raise LedgerError(f"{record_id!r} is not a record id")
    return int(record_id[1:])


def _open(row: sqlite3.Row) -> dict:
    return {"id": f"R{row['seq']}", "kind": row["kind"], "time": row["time"], "parents": json.loads(row["parents"]),
            "base": row["base"], "edit": row["edit"], "env": json.loads(row["env"]), "body": json.loads(row["body"]),
            "hash": row["hash"]}
