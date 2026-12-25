from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import omp_session_context.rendering as rendering

from scripts.omp_session_context import (
    CompactionProjection,
    MessageProjection,
    RenderArgumentError,
    RenderBudgetError,
    SessionHeader,
    SessionSnapshot,
    SnapshotWarning,
    TranscriptProjection,
    TranscriptTurn,
    VisibleMessage,
    render_markdown,
    render_metadata,
)
from tests._support import SESSION_ID


def make_snapshot(*, warning: bool = False) -> SessionSnapshot:
    warnings = (
        SnapshotWarning("incomplete_final_line", 9, "ignored synthetic tail"),
    ) if warning else ()
    return SessionSnapshot(
        path=Path("/synthetic/session.jsonl"),
        size_bytes=321,
        header=SessionHeader(
            session_id=SESSION_ID,
            version=3,
            timestamp="2026-01-02T03:04:05.000Z",
            cwd="/synthetic/project",
            parent_session=None,
        ),
        entries=(),
        warnings=warnings,
        entry_projections=(),
    )


def make_turn(ordinal: int, user: str | None, *answers: str) -> TranscriptTurn:
    user_message = VisibleMessage("user", (user,)) if user is not None else None
    assistant_messages = tuple(
        VisibleMessage("assistant", (answer,)) for answer in answers
    )
    return TranscriptTurn(ordinal, user_message, assistant_messages)


def make_projection(
    *turns: TranscriptTurn,
    available_turns: int | None = None,
    summary: str | None = None,
) -> TranscriptProjection:
    return TranscriptProjection(
        scope="active-context" if summary is not None else "full-branch",
        turns=turns,
        available_turns=len(turns) if available_turns is None else available_turns,
        compaction_summary=summary,
    )


class MarkdownRenderingTests(unittest.TestCase):
    def test_renders_verbatim_blocks_summary_warnings_and_message_boundaries(self) -> None:
        user = VisibleMessage(
            "user",
            (
                "Привет 🌍 [link](https://example.test/a?x=1)",
                "`/tmp/a b.md`",
            ),
        )
        turn = TranscriptTurn(
            ordinal=7,
            user=user,
            assistant_messages=(
                VisibleMessage("assistant", ("first answer",)),
                VisibleMessage("assistant", ("second\nanswer",)),
            ),
        )
        projection = make_projection(turn, available_turns=10, summary="exact summary")

        rendered = render_markdown(make_snapshot(warning=True), projection)

        expected = (
            "# Pi Session Context\n\n"
            f"- Session: {SESSION_ID}\n"
            "- Scope: active-context\n"
            "- Selected turns: 1\n"
            "- Omitted turns: 9\n"
            "- Truncated: false\n"
            "- Warnings: 1\n\n"
            "## Warnings\n"
            "- `incomplete_final_line` at line 9: ignored synthetic tail\n\n"
            "## Compaction summary\n"
            "exact summary\n\n"
            "## Turn 7\n"
            "### User\n"
            "Привет 🌍 [link](https://example.test/a?x=1)\n\n"
            "`/tmp/a b.md`\n\n"
            "### Assistant\n"
            "first answer\n\n"
            "### Assistant\n"
            "second\nanswer\n"
        )
        self.assertEqual(rendered.text, expected)
        self.assertEqual(rendered.character_count, len(expected))
        self.assertEqual(rendered.included_turns, 1)
        self.assertEqual(rendered.omitted_turns, 9)
        self.assertFalse(rendered.truncated)
        self.assertTrue(rendered.compaction_summary_included)

    def test_budget_drops_only_complete_oldest_turns(self) -> None:
        old_text = "OLD-BEGIN " + ("x" * 300) + " OLD-END"
        new_text = "NEW-BEGIN " + ("y" * 300) + " NEW-END"
        projection = make_projection(
            make_turn(1, old_text, "old answer"),
            make_turn(2, new_text, "new answer"),
        )
        full = render_markdown(make_snapshot(), projection)

        rendered = render_markdown(
            make_snapshot(),
            projection,
            max_chars=len(full.text) - 1,
        )

        self.assertLessEqual(len(rendered.text), len(full.text) - 1)
        self.assertNotIn("OLD-BEGIN", rendered.text)
        self.assertNotIn("OLD-END", rendered.text)
        self.assertIn(new_text, rendered.text)
        self.assertEqual(rendered.included_turns, 1)
        self.assertEqual(rendered.omitted_turns, 1)
        self.assertTrue(rendered.truncated)

    def test_renderer_materializes_only_the_budgeted_turn_suffix(self) -> None:
        projection = make_projection(
            make_turn(1, "old " * 2000),
            make_turn(2, "new request", "new answer"),
        )
        original_render_turn = rendering._render_turn

        with mock.patch.object(
            rendering,
            "_render_turn",
            wraps=original_render_turn,
        ) as render_turn:
            rendered = render_markdown(make_snapshot(), projection, max_chars=300)

        self.assertEqual(rendered.included_turns, 1)
        self.assertEqual(render_turn.call_count, 1)
        self.assertEqual(render_turn.call_args.args[0].ordinal, 2)

    def test_oversized_newest_turn_is_omitted_atomically(self) -> None:
        secret = "MESSAGE-BEGIN " + ("z" * 2000) + " MESSAGE-END"
        projection = make_projection(make_turn(1, secret))

        rendered = render_markdown(make_snapshot(), projection, max_chars=300)

        self.assertLessEqual(rendered.character_count, 300)
        self.assertNotIn("MESSAGE-BEGIN", rendered.text)
        self.assertNotIn("MESSAGE-END", rendered.text)
        self.assertEqual(rendered.included_turns, 0)
        self.assertEqual(rendered.omitted_turns, 1)
        self.assertTrue(rendered.truncated)

    def test_every_accepted_budget_is_hard_and_keeps_a_turn_suffix(self) -> None:
        markers = ("TURN-ONE", "TURN-TWO-🌍", "TURN-THREE")
        projection = make_projection(
            *(make_turn(index, marker, f"answer {index}") for index, marker in enumerate(markers, 1))
        )
        snapshot = make_snapshot()
        full = render_markdown(snapshot, projection)

        successful_budgets = 0
        for max_chars in range(1, len(full.text) + 2):
            try:
                rendered = render_markdown(snapshot, projection, max_chars=max_chars)
            except RenderBudgetError:
                continue
            successful_budgets += 1
            self.assertLessEqual(rendered.character_count, max_chars)
            included = rendered.included_turns
            for marker in markers[: len(markers) - included]:
                self.assertNotIn(marker, rendered.text)
            for marker in markers[len(markers) - included :]:
                self.assertIn(marker, rendered.text)
            self.assertEqual(rendered.truncated, included < len(markers))
        self.assertGreater(successful_budgets, 0)

    def test_summary_is_prioritized_but_omitted_atomically_when_it_cannot_fit(self) -> None:
        summary = "summary " * 20
        projection = make_projection(
            make_turn(1, "request " * 300),
            summary=summary,
        )

        summary_first = render_markdown(make_snapshot(), projection, max_chars=600)

        self.assertIn(summary, summary_first.text)
        self.assertEqual(summary_first.included_turns, 0)
        self.assertTrue(summary_first.compaction_summary_included)

        huge_summary = "SUMMARY-BEGIN " + ("s" * 2000) + " SUMMARY-END"
        with_small_turn = make_projection(
            make_turn(1, "new request", "new answer"),
            summary=huge_summary,
        )

        tail_first = render_markdown(make_snapshot(), with_small_turn, max_chars=500)

        self.assertNotIn("SUMMARY-BEGIN", tail_first.text)
        self.assertNotIn("SUMMARY-END", tail_first.text)
        self.assertIn("new request", tail_first.text)
        self.assertIn("- Compaction summary: omitted by character budget", tail_first.text)
        self.assertEqual(tail_first.included_turns, 1)
        self.assertFalse(tail_first.compaction_summary_included)
        self.assertTrue(tail_first.truncated)

    def test_rejects_invalid_or_impossibly_small_budget(self) -> None:
        snapshot = make_snapshot()
        projection = make_projection()

        for invalid in (0, -1, True):
            with self.subTest(max_chars=invalid):
                with self.assertRaises(RenderArgumentError):
                    render_markdown(snapshot, projection, max_chars=invalid)
        with self.assertRaises(RenderBudgetError):
            render_markdown(snapshot, projection, max_chars=1)

    def test_metadata_only_never_renders_projected_text(self) -> None:
        secret_snapshot = make_snapshot(warning=True)
        secret_snapshot = SessionSnapshot(
            path=secret_snapshot.path,
            size_bytes=secret_snapshot.size_bytes,
            header=secret_snapshot.header,
            entries=secret_snapshot.entries,
            warnings=secret_snapshot.warnings,
            entry_projections=(
                MessageProjection(
                    "message1",
                    VisibleMessage("user", ("MESSAGE_SECRET",)),
                ),
                CompactionProjection("compact1", "SUMMARY_SECRET", None, ()),
            ),
        )

        rendered = render_metadata(secret_snapshot, max_chars=500)

        self.assertIn("# Pi Session Metadata", rendered.text)
        self.assertIn(f"- Session: {SESSION_ID}", rendered.text)
        self.assertIn("- Version: 3", rendered.text)
        self.assertIn("- Snapshot bytes: 321", rendered.text)
        self.assertIn("- Entries: 0", rendered.text)
        self.assertIn("- Warnings: 1", rendered.text)
        self.assertNotIn("MESSAGE_SECRET", rendered.text)
        self.assertNotIn("SUMMARY_SECRET", rendered.text)
        self.assertLessEqual(rendered.character_count, 500)

        with self.assertRaises(RenderBudgetError):
            render_metadata(secret_snapshot, max_chars=1)


if __name__ == "__main__":
    unittest.main()
