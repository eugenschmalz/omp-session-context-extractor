from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import BinaryIO
from unittest import mock

from omp_session_context import storage
from scripts.omp_session_context import (
    DuplicateEntryIdError,
    MissingParentError,
    MultipleRootsError,
    ParentOrderError,
    SessionAccessError,
    SessionCycleError,
    SessionFormatError,
    SessionIdMismatchError,
    SessionSnapshot,
    UnsupportedSessionVersionError,
    build_active_branch,
    read_session_snapshot,
)
from tests._support import OTHER_SESSION_ID, SESSION_ID, entry, session_header, write_jsonl


class SnapshotParsingTests(unittest.TestCase):
    def test_reads_header_entries_and_active_branch(self) -> None:
        entries = [
            entry("aaaaaaaa", None),
            entry("bbbbbbbb", "aaaaaaaa", entry_type="message"),
            entry("cccccccc", "bbbbbbbb"),
            entry("dddddddd", "bbbbbbbb"),
            entry("eeeeeeee", "dddddddd"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_jsonl(path, [session_header(), *entries])

            snapshot = read_session_snapshot(path, expected_session_id=SESSION_ID)
            branch = build_active_branch(snapshot.entries)
            expected_size = path.stat().st_size

        self.assertEqual(snapshot.header.session_id, SESSION_ID)
        self.assertEqual(snapshot.header.version, 3)
        self.assertEqual(snapshot.size_bytes, expected_size)
        self.assertEqual(
            [item.entry_id for item in branch],
            ["aaaaaaaa", "bbbbbbbb", "dddddddd", "eeeeeeee"],
        )
        self.assertGreater(branch[-1].byte_offset, branch[0].byte_offset)

    def test_accepts_valid_final_line_without_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_jsonl(
                path,
                [session_header(), entry("aaaaaaaa", None)],
                trailing_newline=False,
            )

            snapshot = read_session_snapshot(path)

        self.assertEqual(len(snapshot.entries), 1)
        self.assertEqual(snapshot.warnings, ())

    def test_ignores_entry_appended_after_snapshot_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_jsonl(path, [session_header(), entry("aaaaaaaa", None)])
            original_read = storage._read_snapshot_line
            call_count = 0

            def append_after_header(
                stream: BinaryIO,
                read_limit: int,
            ) -> tuple[bytes, bool]:
                nonlocal call_count
                raw_line = original_read(stream, read_limit)
                call_count += 1
                if call_count == 1:
                    payload = json.dumps(entry("bbbbbbbb", "aaaaaaaa"), separators=(",", ":"))
                    with path.open("a", encoding="utf-8") as writer:
                        writer.write(f"{payload}\n")
                return raw_line

            with mock.patch.object(storage, "_read_snapshot_line", side_effect=append_after_header):
                snapshot = read_session_snapshot(path)

        self.assertEqual([item.entry_id for item in snapshot.entries], ["aaaaaaaa"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_rejects_direct_symlink_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.jsonl"
            link = root / "link.jsonl"
            write_jsonl(target, [session_header()])
            link.symlink_to(target)

            with self.assertRaises(SessionAccessError):
                read_session_snapshot(link)

    def test_skips_only_malformed_unterminated_final_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_jsonl(path, [session_header(), entry("aaaaaaaa", None)])
            with path.open("ab") as stream:
                stream.write(b'{"type":"message","id":"partial"')

            snapshot = read_session_snapshot(path)
            branch = build_active_branch(snapshot.entries)

        self.assertEqual([item.entry_id for item in branch], ["aaaaaaaa"])
        self.assertEqual([warning.code for warning in snapshot.warnings], ["incomplete_final_line"])

    def test_rejects_malformed_complete_internal_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            header = json.dumps(session_header(), separators=(",", ":"))
            valid = json.dumps(entry("aaaaaaaa", None), separators=(",", ":"))
            path.write_text(f"{header}\n{{broken-json}}\n{valid}\n", encoding="utf-8")

            with self.assertRaises(SessionFormatError):
                read_session_snapshot(path)

    def test_rejects_non_header_first_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_jsonl(path, [entry("aaaaaaaa", None)])

            with self.assertRaises(SessionFormatError):
                read_session_snapshot(path)

    def test_rejects_oversized_header_during_full_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            header = session_header()
            header["padding"] = "x" * (1024 * 1024)
            write_jsonl(path, [header])

            with self.assertRaises(SessionFormatError):
                read_session_snapshot(path)

    def test_does_not_hide_valid_non_object_final_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            header = json.dumps(session_header(), separators=(",", ":"))
            path.write_bytes(f"{header}\n[]".encode())

            with self.assertRaises(SessionFormatError):
                read_session_snapshot(path)

    def test_rejects_unsupported_version_and_id_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            future = root / "future.jsonl"
            mismatch = root / "mismatch.jsonl"
            write_jsonl(future, [session_header(version=4)])
            write_jsonl(mismatch, [session_header(OTHER_SESSION_ID)])

            with self.assertRaises(UnsupportedSessionVersionError):
                read_session_snapshot(future)
            with self.assertRaises(SessionIdMismatchError):
                read_session_snapshot(mismatch, expected_session_id=SESSION_ID)

    def test_linearizes_legacy_version_one_in_memory(self) -> None:
        legacy_entries = [
            {
                "type": "message",
                "timestamp": "2020-01-01T00:00:01Z",
                "message": {"role": "user", "content": "legacy request"},
            },
            {
                "type": "message",
                "timestamp": "2020-01-01T00:00:02Z",
                "message": {"role": "assistant", "content": "legacy response"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.jsonl"
            write_jsonl(path, [session_header(version=None), *legacy_entries])

            snapshot = read_session_snapshot(path)
            branch = build_active_branch(snapshot.entries)

        self.assertEqual(snapshot.header.version, 1)
        self.assertEqual(len(branch), 2)
        self.assertTrue(all(item.synthetic_id for item in branch))
        self.assertIsNone(branch[0].parent_id)
        self.assertEqual(branch[1].parent_id, branch[0].entry_id)


class TreeValidationTests(unittest.TestCase):
    def _snapshot(self, entries: list[dict[str, object]]) -> SessionSnapshot:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "session.jsonl"
        write_jsonl(path, [session_header(), *entries])
        return read_session_snapshot(path)

    def test_rejects_duplicate_entry_id(self) -> None:
        snapshot = self._snapshot(
            [entry("aaaaaaaa", None), entry("aaaaaaaa", "aaaaaaaa")]
        )
        with self.assertRaises(DuplicateEntryIdError):
            build_active_branch(snapshot.entries)

    def test_rejects_missing_parent(self) -> None:
        snapshot = self._snapshot([entry("aaaaaaaa", "missing")])
        with self.assertRaises(MissingParentError):
            build_active_branch(snapshot.entries)

    def test_rejects_cycle_anywhere_in_tree(self) -> None:
        snapshot = self._snapshot(
            [
                entry("aaaaaaaa", None),
                entry("bbbbbbbb", "cccccccc"),
                entry("cccccccc", "bbbbbbbb"),
            ]
        )
        with self.assertRaises(SessionCycleError):
            build_active_branch(snapshot.entries)

    def test_rejects_multiple_roots(self) -> None:
        snapshot = self._snapshot(
            [entry("aaaaaaaa", None), entry("bbbbbbbb", None)]
        )
        with self.assertRaises(MultipleRootsError):
            build_active_branch(snapshot.entries)

    def test_rejects_parent_that_appears_after_child(self) -> None:
        snapshot = self._snapshot(
            [entry("aaaaaaaa", "bbbbbbbb"), entry("bbbbbbbb", None)]
        )
        with self.assertRaises(ParentOrderError):
            build_active_branch(snapshot.entries)

    def test_empty_session_has_empty_branch(self) -> None:
        snapshot = self._snapshot([])
        self.assertEqual(build_active_branch(snapshot.entries), ())


if __name__ == "__main__":
    unittest.main()
