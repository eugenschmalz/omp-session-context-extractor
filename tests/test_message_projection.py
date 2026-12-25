from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.omp_session_context import (
    MessageFormatError,
    SessionSnapshot,
    project_transcript,
    read_session_snapshot,
    resolve_session_file,
)
from tests._support import SESSION_ID, message_entry, session_header, write_jsonl


class MessageProjectionTests(unittest.TestCase):
    def _snapshot(self, entries: list[dict[str, object]]) -> SessionSnapshot:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "session.jsonl"
        write_jsonl(path, [session_header(), *entries])
        return read_session_snapshot(path)

    def test_public_pipeline_resolves_reads_and_projects_by_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "--synthetic--" / f"stamp_{SESSION_ID}.jsonl"
            write_jsonl(
                path,
                [
                    session_header(),
                    message_entry("user0001", None, "user", "request"),
                    message_entry("asst0001", "user0001", "assistant", "answer"),
                ],
            )

            resolved = resolve_session_file(SESSION_ID, root)
            snapshot = read_session_snapshot(resolved, expected_session_id=SESSION_ID)
            projection = project_transcript(snapshot, "recent", last_turns=1)

        self.assertEqual(projection.turns[0].user.text_blocks if projection.turns[0].user else None, ("request",))
        self.assertEqual(projection.turns[0].assistant_messages[0].text_blocks, ("answer",))

    def test_preserves_verbatim_text_and_drops_disallowed_payloads(self) -> None:
        user_text = "Unicode: Привет 🌍\n[reference](https://example.test/a?x=1) `/tmp/a b.md`"
        first_answer = "First block with https://example.test/result."
        second_answer = "\nSecond block stays separate."
        legacy_answer = "Assistant string content is kept exactly."
        entries = [
            message_entry("user0001", None, "user", user_text),
            message_entry(
                "asst0001",
                "user0001",
                "assistant",
                [
                    {"type": "text", "text": first_answer},
                    {"type": "thinking", "thinking": "THINKING_SECRET"},
                    {
                        "type": "toolCall",
                        "name": "read",
                        "arguments": {"path": "TOOL_ARGUMENT_SECRET"},
                    },
                    {"type": "text", "text": second_answer},
                    {"type": "futureBlock", "text": "UNKNOWN_BLOCK_SECRET"},
                ],
            ),
            message_entry(
                "tool0001",
                "asst0001",
                "toolResult",
                [{"type": "text", "text": "TOOL_RESULT_SECRET"}],
            ),
            message_entry("asst0002", "tool0001", "assistant", legacy_answer),
            message_entry(
                "user0002",
                "asst0002",
                "user",
                [
                    {"type": "text", "text": "before-image"},
                    {"type": "image", "mimeType": "image/png", "data": "BASE64_SECRET"},
                    {"type": "text", "text": "after-image"},
                ],
            ),
            message_entry(
                "asst0003",
                "user0002",
                "assistant",
                [{"type": "text", "text": "final"}],
            ),
        ]

        snapshot = self._snapshot(entries)
        projection = project_transcript(snapshot, "full-branch")

        self.assertEqual(len(projection.turns), 2)
        first, second = projection.turns
        self.assertEqual(first.user.text_blocks if first.user else None, (user_text,))
        self.assertEqual(
            [message.text_blocks for message in first.assistant_messages],
            [(first_answer, second_answer), (legacy_answer,)],
        )
        self.assertEqual(second.user.text_blocks if second.user else None, ("before-image", "after-image"))
        self.assertEqual(second.assistant_messages[0].text_blocks, ("final",))

        stored = repr(snapshot)
        for secret in (
            "THINKING_SECRET",
            "TOOL_ARGUMENT_SECRET",
            "UNKNOWN_BLOCK_SECRET",
            "TOOL_RESULT_SECRET",
            "BASE64_SECRET",
        ):
            self.assertNotIn(secret, stored)

    def test_keeps_multiple_assistant_messages_and_user_only_turn(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("user0001", None, "user", "question"),
                message_entry("asst0001", "user0001", "assistant", [{"type": "text", "text": "one"}]),
                message_entry("asst0002", "asst0001", "assistant", [{"type": "text", "text": "two"}]),
                message_entry("user0002", "asst0002", "user", "next"),
            ]
        )

        turns = project_transcript(snapshot, "full-branch").turns

        self.assertEqual([message.text_blocks for message in turns[0].assistant_messages], [("one",), ("two",)])
        self.assertEqual(turns[1].assistant_messages, ())

    def test_excludes_messages_on_inactive_branch(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("user0001", None, "user", "root"),
                message_entry("old00001", "user0001", "assistant", [{"type": "text", "text": "OLD_BRANCH"}]),
                message_entry("new00001", "user0001", "assistant", [{"type": "text", "text": "ACTIVE_BRANCH"}]),
            ]
        )

        projection = project_transcript(snapshot, "full-branch")

        self.assertEqual(projection.turns[0].assistant_messages[0].text_blocks, ("ACTIVE_BRANCH",))
        self.assertNotIn("OLD_BRANCH", repr(projection))

    def test_rejects_malformed_allowed_message_shapes(self) -> None:
        malformed_messages: list[object] = [
            "not-an-object",
            {"role": "user", "content": 42},
            {"role": "assistant", "content": [7]},
            {"role": "assistant", "content": [{"type": "text", "text": 42}]},
        ]
        for index, malformed in enumerate(malformed_messages):
            with self.subTest(index=index):
                value = message_entry("user0001", None, "user", "placeholder")
                value["message"] = malformed
                with self.assertRaises(MessageFormatError):
                    self._snapshot([value])

    def test_does_not_validate_or_retain_excluded_role_content(self) -> None:
        value = message_entry("tool0001", None, "toolResult", "placeholder")
        value["message"] = {"role": "toolResult", "content": 42, "details": "SECRET"}

        snapshot = self._snapshot([value])
        projection = project_transcript(snapshot, "full-branch")

        self.assertEqual(projection.turns, ())
        self.assertNotIn("SECRET", repr(snapshot))

    def test_null_content_preserves_user_boundary_but_not_empty_assistant(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("user0001", None, "user", None),
                message_entry("asst0001", "user0001", "assistant", None),
            ]
        )

        turns = project_transcript(snapshot, "full-branch").turns

        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].user.text_blocks if turns[0].user else None, ())
        self.assertEqual(turns[0].assistant_messages, ())


if __name__ == "__main__":
    unittest.main()
