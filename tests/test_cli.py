from __future__ import annotations

import io
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.omp_session_context import main
from tests._support import SESSION_ID, message_entry, session_header, write_jsonl


def create_session(root: Path) -> Path:
    path = root / "--synthetic--" / f"stamp_{SESSION_ID}.jsonl"
    write_jsonl(
        path,
        [
            session_header(),
            message_entry("user0001", None, "user", "first request SECRET_ONE"),
            message_entry("asst0001", "user0001", "assistant", "first answer"),
            message_entry("user0002", "asst0001", "user", "second request needle"),
            message_entry("asst0002", "user0002", "assistant", "second answer"),
        ],
    )
    return path


def create_branched_session(root: Path) -> Path:
    path = root / "--synthetic--" / f"branches_{SESSION_ID}.jsonl"
    write_jsonl(
        path,
        [
            session_header(),
            message_entry("root-user", None, "user", "shared request"),
            message_entry("shared-answer", "root-user", "assistant", "shared answer"),
            message_entry("old-user", "shared-answer", "user", "older workflow"),
            message_entry("old-leaf", "old-user", "assistant", "OLD_ANSWER_SECRET"),
            message_entry("new-user", "shared-answer", "user", "newer workflow"),
            message_entry("new-leaf", "new-user", "assistant", "NEW_ANSWER_SECRET"),
        ],
    )
    return path


def invoke(*arguments: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        status = main(arguments)
    return status, stdout.getvalue(), stderr.getvalue()


class CliTests(unittest.TestCase):
    def test_end_to_end_query_writes_bounded_markdown_to_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_session(root)

            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--scope",
                "full-branch",
                "--query",
                "NEEDLE",
                "--match",
                "any",
                "--context-turns",
                "0",
                "--max-chars",
                "1000",
            )

        self.assertEqual(status, 0)
        self.assertEqual(stderr, "")
        self.assertIn("# Pi Session Context", stdout)
        self.assertIn("second request needle", stdout)
        self.assertIn("second answer", stdout)
        self.assertNotIn("SECRET_ONE", stdout)
        self.assertLessEqual(len(stdout), 1000)

    def test_query_cannot_match_or_reveal_tool_result_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "--synthetic--" / f"stamp_{SESSION_ID}.jsonl"
            write_jsonl(
                path,
                [
                    session_header(),
                    message_entry("user0001", None, "user", "safe request"),
                    message_entry(
                        "tool0001",
                        "user0001",
                        "toolResult",
                        "TOOL_ONLY_NEEDLE",
                    ),
                    message_entry("asst0001", "tool0001", "assistant", "safe answer"),
                ],
            )

            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--scope",
                "full-branch",
                "--query",
                "TOOL_ONLY_NEEDLE",
            )

        self.assertEqual(status, 0)
        self.assertEqual(stderr, "")
        self.assertIn("- Selected turns: 0", stdout)
        self.assertNotIn("TOOL_ONLY_NEEDLE", stdout)
        self.assertNotIn("safe request", stdout)
        self.assertNotIn("safe answer", stdout)

    def test_metadata_only_excludes_all_message_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_session(root)

            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--metadata-only",
                "--max-chars",
                "1000",
            )

        self.assertEqual(status, 0)
        self.assertEqual(stderr, "")
        self.assertIn("# Pi Session Metadata", stdout)
        self.assertIn("- Entries: 4", stdout)
        self.assertNotIn("request", stdout)
        self.assertNotIn("answer", stdout)
        self.assertNotIn("SECRET_ONE", stdout)

    def test_output_is_private_exclusive_and_not_duplicated_to_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_path = create_session(root)
            original_session = session_path.read_bytes()
            output = root / "context.md"

            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--output",
                str(output),
            )

            self.assertEqual(status, 0)
            self.assertEqual(stdout, "")
            self.assertEqual(stderr, "")
            content = output.read_text(encoding="utf-8")
            mode = stat.S_IMODE(output.stat().st_mode)
            self.assertIn("first request SECRET_ONE", content)
            self.assertEqual(mode & 0o077, 0)

            second_status, second_stdout, second_stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--output",
                str(output),
            )

            self.assertEqual(second_status, 2)
            self.assertEqual(second_stdout, "")
            self.assertIn("error:", second_stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), content)
            self.assertEqual(session_path.read_bytes(), original_session)

    def test_output_symlink_is_rejected_without_touching_its_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_session(root)
            target = root / "existing.md"
            target.write_text("KEEP", encoding="utf-8")
            output = root / "context.md"
            output.symlink_to(target)

            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--output",
                str(output),
            )

            self.assertEqual(status, 2)
            self.assertEqual(stdout, "")
            self.assertIn("error:", stderr)
            self.assertEqual(target.read_text(encoding="utf-8"), "KEEP")
            self.assertTrue(output.is_symlink())

    def test_domain_errors_are_concise_and_do_not_raise_tracebacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status, stdout, stderr = invoke(
                "--session",
                "not-a-uuid",
                "--session-dir",
                tmp,
            )

        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("error: session id must be a canonical UUID", stderr)
        self.assertNotIn("Traceback", stderr)

    def test_empty_query_and_tiny_budget_fail_without_transcript_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_session(root)

            empty_status, empty_stdout, empty_stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--query",
                "",
            )
            tiny_status, tiny_stdout, tiny_stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--max-chars",
                "1",
            )

        self.assertEqual(empty_status, 2)
        self.assertEqual(empty_stdout, "")
        self.assertIn("error:", empty_stderr)
        self.assertEqual(tiny_status, 2)
        self.assertEqual(tiny_stdout, "")
        self.assertIn("error:", tiny_stderr)

    def test_lists_branches_then_extracts_one_complete_leaf_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_branched_session(root)

            list_status, branch_list, list_stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--list-branches",
            )
            branch_status, transcript, branch_stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--branch",
                "old-leaf",
            )

        self.assertEqual(list_status, 0)
        self.assertEqual(list_stderr, "")
        self.assertIn('- Leaf ID: "old-leaf"', branch_list)
        self.assertIn('- Leaf ID: "new-leaf"', branch_list)
        self.assertIn("older workflow", branch_list)
        self.assertIn("newer workflow", branch_list)
        self.assertNotIn("ANSWER_SECRET", branch_list)

        self.assertEqual(branch_status, 0)
        self.assertEqual(branch_stderr, "")
        self.assertIn("- Scope: full-branch", transcript)
        self.assertIn('- Branch leaf: "old-leaf"', transcript)
        self.assertIn("older workflow", transcript)
        self.assertIn("OLD_ANSWER_SECRET", transcript)
        self.assertNotIn("newer workflow", transcript)
        self.assertNotIn("NEW_ANSWER_SECRET", transcript)

    def test_unknown_and_non_terminal_branch_fail_without_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_branched_session(root)

            unknown = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--branch",
                "missing-secret-id",
            )
            non_terminal = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--branch",
                "shared-answer",
            )

        for status, stdout, stderr in (unknown, non_terminal):
            self.assertEqual(status, 2)
            self.assertEqual(stdout, "")
            self.assertIn("error:", stderr)
            self.assertNotIn("SECRET", stderr)
        self.assertNotIn("missing-secret-id", unknown[2])

    def test_branch_modes_and_discovery_arguments_are_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_branched_session(root)

            with self.assertRaises(SystemExit) as conflict:
                invoke(
                    "--session",
                    SESSION_ID,
                    "--session-dir",
                    str(root),
                    "--list-branches",
                    "--branch",
                    "old-leaf",
                )
            status, stdout, stderr = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--list-branches",
                "--scope",
                "full-branch",
            )

        self.assertEqual(conflict.exception.code, 2)
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("cannot be combined", stderr)

    def test_targeted_default_budget_is_larger_but_still_overridable(self) -> None:
        large_text = "LARGE-BEGIN " + ("x" * 35_000) + " LARGE-END"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "--synthetic--" / f"large_{SESSION_ID}.jsonl"
            write_jsonl(
                path,
                [
                    session_header(),
                    message_entry("large-user", None, "user", large_text),
                    message_entry("large-leaf", "large-user", "assistant", "answer"),
                ],
            )

            targeted = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--branch",
                "large-leaf",
            )
            legacy = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
            )
            explicit = invoke(
                "--session",
                SESSION_ID,
                "--session-dir",
                str(root),
                "--branch",
                "large-leaf",
                "--max-chars",
                "30000",
            )

        self.assertEqual(targeted[0], 0)
        self.assertEqual(targeted[2], "")
        self.assertGreater(len(targeted[1]), 30_000)
        self.assertIn("LARGE-BEGIN", targeted[1])
        self.assertIn("LARGE-END", targeted[1])
        self.assertIn("- Truncated: false", targeted[1])

        for status, stdout, stderr in (legacy, explicit):
            self.assertEqual(status, 0)
            self.assertEqual(stderr, "")
            self.assertLessEqual(len(stdout), 30_000)
            self.assertNotIn("LARGE-BEGIN", stdout)
            self.assertIn("- Truncated: true", stdout)


if __name__ == "__main__":
    unittest.main()
