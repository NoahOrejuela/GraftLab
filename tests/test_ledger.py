import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from graftlab.errors import LedgerError
from graftlab.ledger import Ledger, verify_copy


class LedgerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "ledger.sqlite"
        self.ledger = Ledger(self.path)
        self.addCleanup(self.ledger.close)
        for i in range(5):
            self.ledger.append("eval", {"score": i / 10}, parents=[f"R{i}"] if i else [], edit="e-1")

    def tamper(self, *statements):
        """What someone with write access to the file could do, triggers included."""
        db = sqlite3.connect(self.path)
        db.executescript("DROP TRIGGER no_update; DROP TRIGGER no_delete;" + ";".join(statements))
        db.close()

    def test_records_read_back(self):
        self.assertEqual(self.ledger.verify(), 5)
        self.assertEqual(self.ledger.get("R3")["body"], {"score": 0.2})
        self.assertEqual([r["id"] for r in self.ledger.find("eval", score=0.4)], ["R5"])

    def test_the_database_refuses_changes(self):
        for sql in ("UPDATE records SET body = '{}' WHERE seq = 2", "DELETE FROM records WHERE seq = 5"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.ledger._db.execute(sql)

    def test_a_change_to_any_field_of_any_record_is_detected(self):
        columns = ("kind", "time", "parents", "base", "edit", "env", "body", "prev", "hash")
        for seq in range(1, 6):
            for column in columns:
                with self.subTest(seq=seq, column=column):
                    self.setUp()
                    self.tamper(f"UPDATE records SET {column} = 'x' WHERE seq = {seq}")
                    with self.assertRaises(LedgerError):
                        self.ledger.verify()

    def test_a_damaged_file_is_named(self):
        self.ledger.close()
        raw = self.path.read_bytes()
        for broken in (b"not a database" * 99, raw[:4096] + b"\xff" * (len(raw) - 4096)):
            self.path.write_bytes(broken)
            with self.assertRaises(LedgerError):
                with closing(Ledger(self.path)) as ledger:
                    ledger.verify()

    def test_removing_or_swapping_records_is_detected(self):
        for sql in ("DELETE FROM records WHERE seq = 1", "DELETE FROM records WHERE seq = 3",
                    "UPDATE records SET seq = 9 WHERE seq = 2; UPDATE records SET seq = 2 WHERE seq = 3;"
                    "UPDATE records SET seq = 3 WHERE seq = 9"):
            with self.subTest(sql):
                self.setUp()
                self.tamper(sql)
                with self.assertRaises(LedgerError):
                    self.ledger.verify()

    def test_cutting_the_end_needs_the_remembered_head(self):
        head = self.ledger.head()
        self.tamper("DELETE FROM records WHERE seq = 5")
        self.assertEqual(self.ledger.verify(), 4)   # the documented limit of a bare chain
        with self.assertRaises(LedgerError):
            self.ledger.verify(head)

    def test_bad_records_are_refused_and_leave_nothing_behind(self):
        with self.assertRaises(LedgerError):
            self.ledger.append("eval", {}, parents=["R6"])
        with self.assertRaises(ValueError):
            self.ledger.append("eval", {"score": float("nan")})
        for bad in ("R0", "R99", "3", "R-1", "R1 "):
            with self.assertRaises(LedgerError):
                self.ledger.get(bad)
        self.assertEqual(self.ledger.verify(), 5)

    def test_records_written_together_are_all_there_or_none(self):
        with self.assertRaises(KeyboardInterrupt), self.ledger.together():
            self.ledger.append("heal", {})
            raise KeyboardInterrupt
        self.assertEqual(self.ledger.verify(), 5)
        with self.ledger.together():
            self.ledger.append("heal", {})
            self.ledger.append("edit", {}, parents=["R6"])
        self.assertEqual(self.ledger.verify(), 7)

    def test_a_copy_can_be_checked_without_the_database(self):
        copy = json.loads(json.dumps(self.ledger.all()))
        self.assertEqual(verify_copy(copy, self.ledger.head()), 5)
        for key in ("id", "kind", "time", "parents", "base", "edit", "env", "body", "hash"):
            changed = json.loads(json.dumps(copy))
            changed[2][key] = {"x": 1} if key in ("env", "body") else "R9"
            with self.subTest(key), self.assertRaises(LedgerError):
                verify_copy(changed, self.ledger.head())
        for bad in ([], copy[1:], copy[:-1], [None], [{}]):
            with self.assertRaises(LedgerError):
                verify_copy(bad, self.ledger.head())


if __name__ == "__main__":
    unittest.main()
