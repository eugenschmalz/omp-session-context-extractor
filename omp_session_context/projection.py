from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from .domain import (
    BranchMetadata,
    CompactionBoundaryError,
    CompactionFormatError,
    CompactionProjection,
    EntryProjection,
    MessageProjection,
    ProjectionArgumentError,
    ProjectionScope,
    SessionEntryRef,
    SessionFormatError,
    SessionSnapshot,
    TranscriptProjection,
    TranscriptTurn,
    VisibleMessage,
    build_active_branch,
    build_session_branches,
)

VALID_PROJECTION_SCOPES = frozenset({"recent", "active-context", "full-branch"})
DEFAULT_RECENT_TURNS = 12
DEFAULT_BRANCH_PREVIEW_CHARS = 80
NO_VISIBLE_USER_PREVIEW = "(no visible user text)"


def build_turns(messages: Sequence[VisibleMessage]) -> tuple[TranscriptTurn, ...]:
    turns: list[TranscriptTurn] = []
    user: VisibleMessage | None = None
    assistant_messages: list[VisibleMessage] = []

    for message in messages:
        if message.role == "user":
            if user is not None or assistant_messages:
                turns.append(
                    TranscriptTurn(len(turns) + 1, user, tuple(assistant_messages))
                )
            user = message
            assistant_messages = []
        elif message.role == "assistant":
            if message.text_blocks:
                assistant_messages.append(message)
        else:
            raise ProjectionArgumentError("turn input contains an unsupported message role")

    if user is not None or assistant_messages:
        turns.append(TranscriptTurn(len(turns) + 1, user, tuple(assistant_messages)))
    return tuple(turns)


def _index_projections(
    projections: Sequence[EntryProjection],
) -> Mapping[str, EntryProjection]:
    indexed: dict[str, EntryProjection] = {}
    for projection in projections:
        if projection.entry_id in indexed:
            raise SessionFormatError("snapshot contains duplicate entry projections")
        indexed[projection.entry_id] = projection
    return indexed


def _messages_from_entries(
    entries: Sequence[SessionEntryRef],
    projections: Mapping[str, EntryProjection],
) -> tuple[VisibleMessage, ...]:
    messages: list[VisibleMessage] = []
    for entry in entries:
        projection = projections.get(entry.entry_id)
        if isinstance(projection, MessageProjection):
            messages.append(projection.message)
    return tuple(messages)


def _branch_preview(messages: Sequence[VisibleMessage]) -> str:
    for message in reversed(messages):
        if message.role != "user":
            continue
        raw_text = "\n".join(message.text_blocks)
        printable_text = "".join(
            character if character.isprintable() else " " for character in raw_text
        )
        normalized = " ".join(printable_text.split())
        if not normalized:
            return NO_VISIBLE_USER_PREVIEW
        if len(normalized) <= DEFAULT_BRANCH_PREVIEW_CHARS:
            return normalized
        return normalized[: DEFAULT_BRANCH_PREVIEW_CHARS - 1] + "…"
    return NO_VISIBLE_USER_PREVIEW


def discover_branches(snapshot: SessionSnapshot) -> tuple[BranchMetadata, ...]:
    """Return compact safe metadata for every terminal session branch."""
    branches = build_session_branches(snapshot.entries)
    projections = _index_projections(snapshot.entry_projections)
    metadata: list[BranchMetadata] = []
    for branch in branches:
        messages = _messages_from_entries(branch, projections)
        leaf = branch[-1]
        metadata.append(
            BranchMetadata(
                leaf_id=leaf.entry_id,
                timestamp=leaf.timestamp,
                turn_count=len(build_turns(messages)),
                preview=_branch_preview(messages),
            )
        )
    return tuple(metadata)


def _active_context_messages(
    branch: Sequence[SessionEntryRef],
    projections: Mapping[str, EntryProjection],
) -> tuple[str | None, tuple[VisibleMessage, ...]]:
    compaction_index: int | None = None
    for index in range(len(branch) - 1, -1, -1):
        if branch[index].entry_type == "compaction":
            compaction_index = index
            break
    if compaction_index is None:
        return None, _messages_from_entries(branch, projections)

    compaction_ref = branch[compaction_index]
    projection = projections.get(compaction_ref.entry_id)
    if not isinstance(projection, CompactionProjection):
        raise CompactionFormatError(
            f"compaction at line {compaction_ref.line_number} has no safe projection"
        )

    entries_after = branch[compaction_index + 1 :]
    if projection.retained_tail is not None:
        return (
            projection.summary,
            (*projection.retained_tail, *_messages_from_entries(entries_after, projections)),
        )

    first_kept_id = projection.first_kept_entry_id
    boundary_index: int | None = None
    if first_kept_id is not None:
        for index in range(compaction_index):
            if branch[index].entry_id == first_kept_id:
                boundary_index = index
                break
    if boundary_index is None:
        raise CompactionBoundaryError(
            f"compaction at line {compaction_ref.line_number} points outside its parent branch"
        )

    retained_entries = (*branch[boundary_index:compaction_index], *entries_after)
    return projection.summary, _messages_from_entries(retained_entries, projections)


def project_transcript(
    snapshot: SessionSnapshot,
    scope: str,
    *,
    last_turns: int = DEFAULT_RECENT_TURNS,
    branch_leaf_id: str | None = None,
) -> TranscriptProjection:
    if scope not in VALID_PROJECTION_SCOPES:
        raise ProjectionArgumentError(f"unsupported projection scope: {scope}")
    if type(last_turns) is not int or last_turns <= 0:
        raise ProjectionArgumentError("last_turns must be a positive integer")
    validated_scope = cast(ProjectionScope, scope)

    branch = build_active_branch(snapshot.entries, leaf_id=branch_leaf_id)
    projections = _index_projections(snapshot.entry_projections)
    compaction_summary: str | None = None
    if validated_scope == "active-context":
        compaction_summary, messages = _active_context_messages(branch, projections)
    else:
        messages = _messages_from_entries(branch, projections)

    turns = build_turns(messages)
    available_turns = len(turns)
    if validated_scope == "recent":
        turns = turns[-last_turns:]
    return TranscriptProjection(
        scope=validated_scope,
        turns=turns,
        available_turns=available_turns,
        compaction_summary=compaction_summary,
        branch_leaf_id=branch_leaf_id,
    )
