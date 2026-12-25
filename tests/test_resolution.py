from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from scripts.omp_session_context import (
    AmbiguousSessionError,
    InvalidSessionIdError,
    SessionIdMismatchError,
    SessionNotFoundError,
    SessionRootError,
    resolve_session_file,
    resolve_session_root,
)
from tests._support import OTHER_SESSION_ID, SESSION_ID, session_header, write_jsonl


class SessionRootTests(unittest.TestCase):
    def test_explicit_root_has_highest_precedence(self) -> None:
        explicit = Path("~/explicit-sessions")
        root = resolve_session_root(
            explicit,
            environ={
                "PI_CODING_AGENT_SESSION_DIR": "/ignored/session-dir",
                "PI_CODING_AGENT_DIR": "/ignored/agent-dir",
            },
            home=Path("/synthetic/home"),
        )
        self.assertEqual(root, explicit.expanduser().resolve())

    def test_session_dir_environment_overrides_agent_dir(self) -> None:
        root = resolve_session_root(
            None,
            environ={
                "PI_CODING_AGENT_SESSION_DIR": "/preferred/sessions",
                "PI_CODING_AGENT_DIR": "/ignored/agent",
            },
            home=Path("/synthetic/home"),
        )
        self.assertEqual(root, Path("/preferred/sessions"))

    def test_agent_dir_and_home_fallbacks(self) -> None:
        from_agent = resolve_session_root(
            None,
            environ={"PI_CODING_AGENT_DIR": "/custom/agent"},
            home=Path("/synthetic/home"),
        )
        from_home = resolve_session_root(
            None,
            environ={},
            home=Path("/synthetic/home"),
        )
        self.assertEqual(from_agent, Path("/custom/agent/sessions"))
        self.assertEqual(from_home, Path("/synthetic/home/.pi/agent/sessions"))


class SessionResolutionTests(unittest.TestCase):
    def test_resolves_unique_nested_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = root / "--project--" / f"stamp_{SESSION_ID}.jsonl"
            write_jsonl(expected, [session_header()])

            resolved = resolve_session_file(SESSION_ID, root)

            self.assertEqual(resolved, expected.resolve())

    def test_rejects_invalid_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(InvalidSessionIdError):
                resolve_session_file("../../not-a-session", Path(tmp))

    def test_reports_missing_root_and_missing_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SessionNotFoundError):
                resolve_session_file(SESSION_ID, root)
            with self.assertRaises(SessionRootError):
                resolve_session_file(SESSION_ID, root / "absent")

    def test_rejects_ambiguous_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dirname in ("--one--", "--two--"):
                write_jsonl(
                    root / dirname / f"stamp_{SESSION_ID}.jsonl",
                    [session_header()],
                )

            with self.assertRaises(AmbiguousSessionError):
                resolve_session_file(SESSION_ID, root)

    def test_rejects_filename_and_header_id_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / f"stamp_{SESSION_ID}.jsonl"
            write_jsonl(candidate, [session_header(OTHER_SESSION_ID)])

            with self.assertRaises(SessionIdMismatchError):
                resolve_session_file(SESSION_ID, root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_does_not_follow_symlinked_session_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "sessions"
            root.mkdir()
            target = base / "outside.jsonl"
            write_jsonl(target, [session_header()])
            (root / f"stamp_{SESSION_ID}.jsonl").symlink_to(target)

            with self.assertRaises(SessionNotFoundError):
                resolve_session_file(SESSION_ID, root)


if __name__ == "__main__":
    unittest.main()
