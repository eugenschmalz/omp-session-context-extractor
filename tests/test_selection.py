from __future__ import annotations

import unittest

from scripts.omp_session_context import (
    SelectionArgumentError,
    TranscriptProjection,
    TranscriptTurn,
    VisibleMessage,
    select_transcript,
)


def make_turn(
    ordinal: int,
    user_text: str | None,
    *assistant_texts: str,
) -> TranscriptTurn:
    user = VisibleMessage("user", (user_text,)) if user_text is not None else None
    assistants = tuple(
        VisibleMessage("assistant", (text,)) for text in assistant_texts
    )
    return TranscriptTurn(ordinal, user, assistants)


def make_projection(*turns: TranscriptTurn) -> TranscriptProjection:
    return TranscriptProjection(
        scope="full-branch",
        turns=turns,
        available_turns=len(turns),
        compaction_summary="checkpoint",
    )


class TranscriptSelectionTests(unittest.TestCase):
    def test_without_queries_preserves_projection(self) -> None:
        projection = make_projection(
            make_turn(1, "first", "answer"),
            make_turn(2, "second", "answer"),
        )

        selected = select_transcript(projection)

        self.assertEqual(selected, projection)

    def test_any_match_uses_unicode_casefold_and_unions_adjacent_windows(self) -> None:
        projection = make_projection(
            make_turn(1, "before"),
            make_turn(2, "Die Straße"),
            make_turn(3, "between"),
            make_turn(4, "contains TOKEN"),
            make_turn(5, "after"),
        )

        exact = select_transcript(
            projection,
            queries=("STRASSE", "token"),
            match_mode="any",
        )
        adjacent = select_transcript(
            projection,
            queries=("STRASSE", "token"),
            match_mode="any",
            context_turns=1,
        )

        self.assertEqual([turn.ordinal for turn in exact.turns], [2, 4])
        self.assertEqual([turn.ordinal for turn in adjacent.turns], [1, 2, 3, 4, 5])
        self.assertEqual(adjacent.available_turns, 5)
        self.assertEqual(adjacent.compaction_summary, "checkpoint")

    def test_query_is_literal_not_a_regular_expression(self) -> None:
        projection = make_projection(
            make_turn(1, "plain abc"),
            make_turn(2, "literal a.c"),
        )

        selected = select_transcript(projection, queries=(".",))

        self.assertEqual([turn.ordinal for turn in selected.turns], [2])

    def test_all_match_can_span_user_and_multiple_assistant_messages(self) -> None:
        projection = make_projection(
            make_turn(1, "ALPHA in request", "first", "beta in response"),
            make_turn(2, "alpha only", "response"),
            make_turn(3, None, "beta only"),
        )

        selected = select_transcript(
            projection,
            queries=("alpha", "BETA"),
            match_mode="all",
        )

        self.assertEqual([turn.ordinal for turn in selected.turns], [1])
        self.assertEqual(selected.omitted_turns, 2)

    def test_no_match_returns_empty_selection(self) -> None:
        projection = make_projection(make_turn(1, "one"), make_turn(2, "two"))

        selected = select_transcript(projection, queries=("absent",), context_turns=3)

        self.assertEqual(selected.turns, ())
        self.assertEqual(selected.available_turns, 2)
        self.assertEqual(selected.omitted_turns, 2)

    def test_selection_preserves_targeted_branch_provenance(self) -> None:
        projection = TranscriptProjection(
            scope="full-branch",
            turns=(make_turn(1, "first"), make_turn(2, "target")),
            available_turns=2,
            compaction_summary=None,
            branch_leaf_id="selected-leaf",
        )

        selected = select_transcript(projection, queries=("target",))

        self.assertEqual([turn.ordinal for turn in selected.turns], [2])
        self.assertEqual(selected.branch_leaf_id, "selected-leaf")

    def test_rejects_invalid_selection_arguments(self) -> None:
        projection = make_projection(make_turn(1, "text"))
        invalid_calls = (
            lambda: select_transcript(projection, queries="text"),
            lambda: select_transcript(projection, queries=None),
            lambda: select_transcript(projection, queries=("",)),
            lambda: select_transcript(projection, queries=(7,)),
            lambda: select_transcript(projection, match_mode="neither"),
            lambda: select_transcript(projection, match_mode=[]),
            lambda: select_transcript(projection, context_turns=-1),
            lambda: select_transcript(projection, context_turns=True),
        )

        for call in invalid_calls:
            with self.subTest(call=call):
                with self.assertRaises(SelectionArgumentError):
                    call()

    def test_rejects_inconsistent_projection_counts(self) -> None:
        projection = TranscriptProjection(
            scope="recent",
            turns=(make_turn(1, "one"), make_turn(2, "two")),
            available_turns=1,
            compaction_summary=None,
        )

        with self.assertRaises(SelectionArgumentError):
            select_transcript(projection)


if __name__ == "__main__":
    unittest.main()
