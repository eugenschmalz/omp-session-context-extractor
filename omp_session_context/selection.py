from __future__ import annotations

from collections.abc import Sequence

from .domain import (
    SelectionArgumentError,
    TranscriptProjection,
    TranscriptTurn,
)

VALID_MATCH_MODES = frozenset({"any", "all"})
DEFAULT_CONTEXT_TURNS = 0


def _validate_queries(queries: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)):
        raise SelectionArgumentError("queries must be a sequence of literal strings")

    validated: list[str] = []
    for query in queries:
        if not isinstance(query, str) or not query:
            raise SelectionArgumentError("each query must be a non-empty string")
        validated.append(query.casefold())
    return tuple(validated)


def _turn_search_text(turn: TranscriptTurn) -> str:
    blocks: list[str] = []
    if turn.user is not None:
        blocks.extend(turn.user.text_blocks)
    for message in turn.assistant_messages:
        blocks.extend(message.text_blocks)
    return "\n".join(blocks).casefold()


def select_transcript(
    projection: TranscriptProjection,
    *,
    queries: Sequence[str] = (),
    match_mode: str = "any",
    context_turns: int = DEFAULT_CONTEXT_TURNS,
) -> TranscriptProjection:
    """Select literal keyword matches and neighboring turns without reordering."""
    if not isinstance(match_mode, str) or match_mode not in VALID_MATCH_MODES:
        raise SelectionArgumentError(f"unsupported match mode: {match_mode}")
    if type(context_turns) is not int or context_turns < 0:
        raise SelectionArgumentError("context_turns must be a non-negative integer")
    if (
        type(projection.available_turns) is not int
        or projection.available_turns < len(projection.turns)
    ):
        raise SelectionArgumentError("projection contains an invalid available_turns count")

    folded_queries = _validate_queries(queries)
    if not folded_queries:
        return projection

    matching_indices: list[int] = []
    for index, turn in enumerate(projection.turns):
        haystack = _turn_search_text(turn)
        matches = tuple(query in haystack for query in folded_queries)
        if (match_mode == "any" and any(matches)) or (
            match_mode == "all" and all(matches)
        ):
            matching_indices.append(index)

    selected_indices: set[int] = set()
    for index in matching_indices:
        start = max(0, index - context_turns)
        stop = min(len(projection.turns), index + context_turns + 1)
        selected_indices.update(range(start, stop))

    selected_turns = tuple(
        turn for index, turn in enumerate(projection.turns) if index in selected_indices
    )
    return TranscriptProjection(
        scope=projection.scope,
        turns=selected_turns,
        available_turns=projection.available_turns,
        compaction_summary=projection.compaction_summary,
        branch_leaf_id=projection.branch_leaf_id,
    )
