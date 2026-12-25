from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import omp_session_context.storage as storage
from scripts.omp_session_context import (
    SessionFormatError,
    SessionRootError,
    read_session_snapshot,
    resolve_session_root,
)
from tests._support import session_header


def encoded_header() -> bytes:
    return json.dumps(session_header(), separators=(",", ":")).encode("utf-8") + b"\n"


def write_raw_session(path: Path, entry_line: bytes) -> None:
    path.write_bytes(encoded_header() + entry_line + b"\n")


class SessionInputSecurityTests(unittest.TestCase):
    def test_rejects_entry_line_above_configured_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            oversized_entry = json.dumps(
                {
                    "type": "message",
                    "id": "user0001",
                    "parentId": None,
                    "timestamp": "2026-01-02T03:04:06.000Z",
                    "message": {"role": "user", "content": "x" * 256},
                },
                separators=(",", ":"),
            ).encode("utf-8")
            write_raw_session(path, oversized_entry)

            with mock.patch.object(storage, "MAX_ENTRY_BYTES", 128, create=True):
                with self.assertRaises(SessionFormatError):
                    read_session_snapshot(path)

    def test_rejects_duplicate_json_object_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            duplicate_key_entry = (
                b'{"type":"message","id":"first001","id":"second01",'
                b'"parentId":null,"timestamp":"2026-01-02T03:04:06.000Z",'
                b'"message":{"role":"user","content":"safe"}}'
            )
            write_raw_session(path, duplicate_key_entry)

            with self.assertRaises(SessionFormatError):
                read_session_snapshot(path)

    def test_rejects_nonstandard_constants_and_wraps_integer_limits(self) -> None:
        standard_prefix = (
            b'{"type":"message","id":"user0001","parentId":null,'
            b'"timestamp":"2026-01-02T03:04:06.000Z",'
            b'"message":{"role":"user","content":"safe"},"ignored":'
        )
        malformed_values = (b"NaN", b"9" * 5000)

        for index, malformed in enumerate(malformed_values):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "session.jsonl"
                write_raw_session(path, standard_prefix + malformed + b"}")

                with self.assertRaises(SessionFormatError):
                    read_session_snapshot(path)

    def test_wraps_json_decoder_recursion_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.jsonl"
            write_raw_session(path, b"{}")
            decoder_results = [session_header(), RecursionError("nested JSON")]

            with mock.patch.object(storage.json, "loads", side_effect=decoder_results):
                with self.assertRaises(SessionFormatError):
                    read_session_snapshot(path)

    def test_wraps_session_root_symlink_loop_as_domain_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loop = Path(tmp) / "loop"
            loop.symlink_to(loop)

            with self.assertRaises(SessionRootError):
                resolve_session_root(loop)


if __name__ == "__main__":
    unittest.main()
