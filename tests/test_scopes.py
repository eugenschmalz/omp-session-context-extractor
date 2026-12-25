from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.omp_session_context import (
    CompactionBoundaryError,
    CompactionFormatError,
    ProjectionArgumentError,
    SessionSnapshot,
    project_transcript,
    read_session_snapshot,
)
from tests._support import compaction_entry, message_entry, session_header, write_jsonl


class ScopeProjectionTests(unittest.TestCase):
    def _snapshot(
        self,
        entries: list[dict[str, object]],
        *,
        version: int | None = 3,
    ) -> SessionSnapshot:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "session.jsonl"
        write_jsonl(path, [session_header(version=version), *entries])
        return read_session_snapshot(path)

    def test_recent_full_branch_and_repeated_compaction_scopes(self) -> None:
        entries = [
            message_entry("user0001", None, "user", "u1"),
            message_entry("asst0001", "user0001", "assistant", "a1"),
            message_entry("user0002", "asst0001", "user", "u2"),
            message_entry("asst0002", "user0002", "assistant", "a2"),
            compaction_entry(
                "compact1",
                "asst0002",
                "old summary",
                first_kept_entry_id="user0002",
            ),
            message_entry("user0003", "compact1", "user", "u3"),
            message_entry("asst0003", "user0003", "assistant", "a3"),
            message_entry("user0004", "asst0003", "user", "u4"),
            message_entry("asst0004", "user0004", "assistant", "a4"),
            compaction_entry(
                "compact2",
                "asst0004",
                "latest summary",
                first_kept_entry_id="user0004",
            ),
            message_entry("user0005", "compact2", "user", "u5"),
            message_entry("asst0005", "user0005", "assistant", "a5"),
        ]
        snapshot = self._snapshot(entries)

        full = project_transcript(snapshot, "full-branch")
        recent = project_transcript(snapshot, "recent", last_turns=2)
        active = project_transcript(snapshot, "active-context")

        self.assertEqual(
            [turn.user.text_blocks for turn in full.turns if turn.user],
            [("u1",), ("u2",), ("u3",), ("u4",), ("u5",)],
        )
        self.assertIsNone(full.compaction_summary)
        self.assertEqual(full.available_turns, 5)
        self.assertEqual([turn.ordinal for turn in recent.turns], [4, 5])
        self.assertEqual(recent.omitted_turns, 3)
        self.assertIsNone(recent.compaction_summary)
        self.assertEqual(
            [turn.user.text_blocks for turn in active.turns if turn.user],
            [("u4",), ("u5",)],
        )
        self.assertEqual(active.compaction_summary, "latest summary")

    def test_active_context_preserves_split_turn_as_partial(self) -> None:
        entries = [
            message_entry("user0001", None, "user", "large request"),
            message_entry("asst0001", "user0001", "assistant", "early answer"),
            message_entry("tool0001", "asst0001", "toolResult", "ignored"),
            message_entry("asst0002", "tool0001", "assistant", "kept answer"),
            compaction_entry(
                "compact1",
                "asst0002",
                "prefix summary",
                first_kept_entry_id="asst0002",
            ),
            message_entry("user0002", "compact1", "user", "next request"),
            message_entry("asst0003", "user0002", "assistant", "next answer"),
        ]

        active = project_transcript(self._snapshot(entries), "active-context")

        self.assertEqual(len(active.turns), 2)
        self.assertTrue(active.turns[0].is_partial)
        self.assertIsNone(active.turns[0].user)
        self.assertEqual(active.turns[0].assistant_messages[0].text_blocks, ("kept answer",))
        self.assertFalse(active.turns[1].is_partial)

    def test_retained_tail_is_self_contained_and_takes_precedence(self) -> None:
        retained_tail = [
            {"role": "toolResult", "content": [{"type": "text", "text": "TAIL_TOOL_SECRET"}]},
            {"role": "user", "content": "tail request"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "tail answer"},
                    {"type": "thinking", "thinking": "TAIL_THINKING_SECRET"},
                    {"type": "toolCall", "arguments": {"value": "TAIL_ARGUMENT_SECRET"}},
                ],
            },
            {"role": "custom", "content": "TAIL_CUSTOM_SECRET"},
        ]
        entries = [
            message_entry("user0001", None, "user", "original request"),
            message_entry("asst0001", "user0001", "assistant", "original answer"),
            compaction_entry(
                "compact1",
                "asst0001",
                "retained summary",
                first_kept_entry_id="missing-but-unused",
                retained_tail=retained_tail,
            ),
            message_entry("user0002", "compact1", "user", "post request"),
            message_entry("asst0002", "user0002", "assistant", "post answer"),
        ]
        snapshot = self._snapshot(entries)

        active = project_transcript(snapshot, "active-context")
        full = project_transcript(snapshot, "full-branch")

        self.assertEqual(
            [turn.user.text_blocks for turn in active.turns if turn.user],
            [("tail request",), ("post request",)],
        )
        self.assertEqual(
            active.turns[0].assistant_messages[0].text_blocks,
            ("tail answer",),
        )
        self.assertEqual(
            [turn.user.text_blocks for turn in full.turns if turn.user],
            [("original request",), ("post request",)],
        )
        stored = repr(snapshot)
        for secret in (
            "TAIL_TOOL_SECRET",
            "TAIL_THINKING_SECRET",
            "TAIL_ARGUMENT_SECRET",
            "TAIL_CUSTOM_SECRET",
        ):
            self.assertNotIn(secret, stored)

    def test_legacy_v1_compaction_index_is_mapped_in_memory(self) -> None:
        entries = [
            {
                "type": "message",
                "timestamp": "2020-01-01T00:00:01Z",
                "message": {"role": "user", "content": "legacy request"},
            },
            {
                "type": "message",
                "timestamp": "2020-01-01T00:00:02Z",
                "message": {"role": "assistant", "content": "legacy answer"},
            },
            {
                "type": "compaction",
                "timestamp": "2020-01-01T00:00:03Z",
                "summary": "legacy summary",
                "firstKeptEntryIndex": 1,
                "tokensBefore": 100,
            },
            {
                "type": "message",
                "timestamp": "2020-01-01T00:00:04Z",
                "message": {"role": "user", "content": "after compaction"},
            },
        ]

        active = project_transcript(self._snapshot(entries, version=None), "active-context")

        self.assertEqual(active.compaction_summary, "legacy summary")
        self.assertEqual(
            [turn.user.text_blocks for turn in active.turns if turn.user],
            [("legacy request",), ("after compaction",)],
        )

    def test_empty_retained_tail_is_a_valid_self_contained_checkpoint(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("user0001", None, "user", "old request"),
                compaction_entry(
                    "compact1",
                    "user0001",
                    "empty-tail summary",
                    retained_tail=[],
                ),
                message_entry("user0002", "compact1", "user", "new request"),
            ]
        )

        active = project_transcript(snapshot, "active-context")

        self.assertEqual(active.compaction_summary, "empty-tail summary")
        self.assertEqual(len(active.turns), 1)
        self.assertEqual(active.turns[0].user.text_blocks if active.turns[0].user else None, ("new request",))

    def test_rejects_invalid_compaction_payload_and_boundary(self) -> None:
        missing_boundary = compaction_entry("compact1", "user0001", "summary")
        malformed_tail = compaction_entry(
            "compact1",
            "user0001",
            "summary",
            retained_tail=[],
        )
        malformed_tail["retainedTail"] = "not-an-array"

        for compaction in (missing_boundary, malformed_tail):
            with self.subTest(compaction=compaction):
                with self.assertRaises(CompactionFormatError):
                    self._snapshot([message_entry("user0001", None, "user", "u"), compaction])

        invalid_boundary = self._snapshot(
            [
                message_entry("user0001", None, "user", "u"),
                compaction_entry("compact1", "user0001", "summary", first_kept_entry_id="missing"),
            ]
        )
        with self.assertRaises(CompactionBoundaryError):
            project_transcript(invalid_boundary, "active-context")

        off_branch_boundary = self._snapshot(
            [
                message_entry("user0001", None, "user", "root"),
                message_entry("old00001", "user0001", "assistant", "old branch"),
                message_entry("new00001", "user0001", "assistant", "active branch"),
                compaction_entry(
                    "compact1",
                    "new00001",
                    "summary",
                    first_kept_entry_id="old00001",
                ),
            ]
        )
        with self.assertRaises(CompactionBoundaryError):
            project_transcript(off_branch_boundary, "active-context")

    def test_active_context_without_compaction_matches_full_branch(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("user0001", None, "user", "request"),
                message_entry("asst0001", "user0001", "assistant", "answer"),
            ]
        )

        active = project_transcript(snapshot, "active-context")
        full = project_transcript(snapshot, "full-branch")

        self.assertEqual(active.turns, full.turns)
        self.assertIsNone(active.compaction_summary)

    def test_validates_scope_and_recent_limit(self) -> None:
        snapshot = self._snapshot([])

        for invalid in (0, -1, True):
            with self.subTest(last_turns=invalid):
                with self.assertRaises(ProjectionArgumentError):
                    project_transcript(snapshot, "recent", last_turns=invalid)
        with self.assertRaises(ProjectionArgumentError):
            project_transcript(snapshot, "unsupported")

        empty = project_transcript(snapshot, "active-context")
        self.assertEqual(empty.turns, ())
        self.assertIsNone(empty.compaction_summary)


if __name__ == "__main__":
    unittest.main()
