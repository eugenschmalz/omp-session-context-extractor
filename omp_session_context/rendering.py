from __future__ import annotations

import json
from collections.abc import Sequence

from .domain import (
    BranchMetadata,
    RenderArgumentError,
    RenderBudgetError,
    RenderedBranchList,
    RenderedMarkdown,
    SessionSnapshot,
    TranscriptProjection,
    TranscriptTurn,
    VisibleMessage,
)

DEFAULT_MAX_CHARS = 30_000
DEFAULT_TARGETED_MAX_CHARS = 200_000
_SECTION_SEPARATOR_LENGTH = len("\n\n")
_FINAL_NEWLINE_LENGTH = len("\n")


def _validate_max_chars(max_chars: int) -> None:
    if type(max_chars) is not int or max_chars <= 0:
        raise RenderArgumentError("max_chars must be a positive integer")


def _warning_section(snapshot: SessionSnapshot) -> str | None:
    if not snapshot.warnings:
        return None
    warning_lines = ["## Warnings"]
    warning_lines.extend(
        f"- `{warning.code}` at line {warning.line_number}: {warning.message}"
        for warning in snapshot.warnings
    )
    return "\n".join(warning_lines)


def _render_message(heading: str, message: VisibleMessage) -> str:
    if not message.text_blocks:
        return heading
    body = "\n\n".join(message.text_blocks)
    return f"{heading}\n{body}"


def _render_turn(turn: TranscriptTurn) -> str:
    messages: list[str] = []
    if turn.user is not None:
        messages.append(_render_message("### User", turn.user))
    messages.extend(
        _render_message("### Assistant", message)
        for message in turn.assistant_messages
    )
    if not messages:
        return f"## Turn {turn.ordinal}"
    return f"## Turn {turn.ordinal}\n" + "\n\n".join(messages)


def _message_length(heading: str, message: VisibleMessage) -> int:
    if not message.text_blocks:
        return len(heading)
    return (
        len(heading)
        + len("\n")
        + sum(len(block) for block in message.text_blocks)
        + (_SECTION_SEPARATOR_LENGTH * (len(message.text_blocks) - 1))
    )


def _turn_length(turn: TranscriptTurn) -> int:
    message_lengths: list[int] = []
    if turn.user is not None:
        message_lengths.append(_message_length("### User", turn.user))
    message_lengths.extend(
        _message_length("### Assistant", message)
        for message in turn.assistant_messages
    )
    heading_length = len(f"## Turn {turn.ordinal}")
    if not message_lengths:
        return heading_length
    return (
        heading_length
        + len("\n")
        + sum(message_lengths)
        + (_SECTION_SEPARATOR_LENGTH * (len(message_lengths) - 1))
    )


def _warning_count_line(snapshot: SessionSnapshot) -> str:
    return f"- Warnings: {len(snapshot.warnings)}"


def _quoted_metadata(value: str, *, escape_nonprinting: bool = False) -> str:
    if not escape_nonprinting:
        return json.dumps(value, ensure_ascii=False)
    escaped: list[str] = []
    for character in value:
        if character.isprintable():
            escaped.append(json.dumps(character, ensure_ascii=False)[1:-1])
        else:
            escaped.append(json.dumps(character, ensure_ascii=True)[1:-1])
    return '"' + "".join(escaped) + '"'


def _transcript_header(
    snapshot: SessionSnapshot,
    projection: TranscriptProjection,
    *,
    included_turns: int,
    truncated: bool,
    summary_omitted: bool,
) -> str:
    lines = [
        "# Pi Session Context",
        "",
        f"- Session: {snapshot.header.session_id}",
        f"- Scope: {projection.scope}",
    ]
    if projection.branch_leaf_id is not None:
        lines.append(
            f"- Branch leaf: {_quoted_metadata(projection.branch_leaf_id, escape_nonprinting=True)}"
        )
    lines.extend(
        [
            f"- Selected turns: {included_turns}",
            f"- Omitted turns: {projection.available_turns - included_turns}",
            f"- Truncated: {str(truncated).lower()}",
            _warning_count_line(snapshot),
        ]
    )
    if summary_omitted:
        lines.append("- Compaction summary: omitted by character budget")
    return "\n".join(lines)


def _prefix_sections(
    snapshot: SessionSnapshot,
    projection: TranscriptProjection,
    *,
    included_turns: int,
    truncated: bool,
    summary: str | None,
    summary_omitted: bool,
) -> tuple[str, ...]:
    sections = [
        _transcript_header(
            snapshot,
            projection,
            included_turns=included_turns,
            truncated=truncated,
            summary_omitted=summary_omitted,
        )
    ]
    warnings = _warning_section(snapshot)
    if warnings is not None:
        sections.append(warnings)
    if summary is not None:
        sections.append(f"## Compaction summary\n{summary}")
    return tuple(sections)


def _suffix_lengths(section_lengths: Sequence[int]) -> tuple[int, ...]:
    lengths = [0] * (len(section_lengths) + 1)
    for index in range(len(section_lengths) - 1, -1, -1):
        lengths[index] = lengths[index + 1] + section_lengths[index]
    return tuple(lengths)


def _joined_length(
    prefix: Sequence[str],
    turn_count: int,
    turn_suffix_lengths: Sequence[int],
    start: int,
) -> int:
    section_count = len(prefix) + turn_count - start
    return (
        sum(len(section) for section in prefix)
        + turn_suffix_lengths[start]
        + (_SECTION_SEPARATOR_LENGTH * (section_count - 1))
        + _FINAL_NEWLINE_LENGTH
    )


def _join_document(prefix: Sequence[str], turns: Sequence[str]) -> str:
    return "\n\n".join((*prefix, *turns)) + "\n"


def render_branch_list(
    snapshot: SessionSnapshot,
    branches: Sequence[BranchMetadata],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> RenderedBranchList:
    """Render a complete terminal-branch inventory or fail without omission."""
    _validate_max_chars(max_chars)
    header = "\n".join(
        (
            "# Pi Session Branches",
            "",
            f"- Session: {snapshot.header.session_id}",
            f"- Branches: {len(branches)}",
            _warning_count_line(snapshot),
        )
    )
    sections = [header]
    warnings = _warning_section(snapshot)
    if warnings is not None:
        sections.append(warnings)
    sections.extend(
        "\n".join(
            (
                f"## Branch {index}",
                f"- Leaf ID: {_quoted_metadata(branch.leaf_id, escape_nonprinting=True)}",
                f"- Timestamp: {_quoted_metadata(branch.timestamp, escape_nonprinting=True)}",
                f"- Turn Count: {branch.turn_count}",
                f"- Preview: {_quoted_metadata(branch.preview)}",
            )
        )
        for index, branch in enumerate(branches, 1)
    )
    text = _join_document(sections, ())
    if len(text) > max_chars:
        raise RenderBudgetError("max_chars is too small for the complete branch list")
    return RenderedBranchList(text=text, branch_count=len(branches))


def _fit_transcript(
    snapshot: SessionSnapshot,
    projection: TranscriptProjection,
    turn_suffix_lengths: tuple[int, ...],
    *,
    summary: str | None,
    summary_omitted: bool,
    max_chars: int,
) -> RenderedMarkdown | None:
    turn_count = len(projection.turns)
    for start in range(turn_count + 1):
        included_turns = turn_count - start
        truncated = start > 0 or summary_omitted
        prefix = _prefix_sections(
            snapshot,
            projection,
            included_turns=included_turns,
            truncated=truncated,
            summary=summary,
            summary_omitted=summary_omitted,
        )
        if (
            _joined_length(prefix, turn_count, turn_suffix_lengths, start)
            <= max_chars
        ):
            turn_sections = tuple(
                _render_turn(turn) for turn in projection.turns[start:]
            )
            text = _join_document(prefix, turn_sections)
            return RenderedMarkdown(
                text=text,
                included_turns=included_turns,
                omitted_turns=projection.available_turns - included_turns,
                truncated=truncated,
                compaction_summary_included=summary is not None,
            )
    return None


def render_markdown(
    snapshot: SessionSnapshot,
    projection: TranscriptProjection,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> RenderedMarkdown:
    """Render a transcript under a hard character budget without splitting turns."""
    _validate_max_chars(max_chars)
    if (
        type(projection.available_turns) is not int
        or projection.available_turns < len(projection.turns)
    ):
        raise RenderArgumentError("projection contains an invalid available_turns count")

    turn_lengths = tuple(_turn_length(turn) for turn in projection.turns)
    suffix_lengths = _suffix_lengths(turn_lengths)
    rendered = _fit_transcript(
        snapshot,
        projection,
        suffix_lengths,
        summary=projection.compaction_summary,
        summary_omitted=False,
        max_chars=max_chars,
    )
    if rendered is not None:
        return rendered

    if projection.compaction_summary is not None:
        rendered = _fit_transcript(
            snapshot,
            projection,
            suffix_lengths,
            summary=None,
            summary_omitted=True,
            max_chars=max_chars,
        )
        if rendered is not None:
            return rendered

    raise RenderBudgetError("max_chars is too small for mandatory Markdown metadata")


def render_metadata(
    snapshot: SessionSnapshot,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> RenderedMarkdown:
    """Render bounded session metadata without message or compaction text."""
    _validate_max_chars(max_chars)
    header = "\n".join(
        (
            "# Pi Session Metadata",
            "",
            f"- Session: {snapshot.header.session_id}",
            f"- Version: {snapshot.header.version}",
            f"- Snapshot bytes: {snapshot.size_bytes}",
            f"- Entries: {len(snapshot.entries)}",
            _warning_count_line(snapshot),
        )
    )
    sections = [header]
    warnings = _warning_section(snapshot)
    if warnings is not None:
        sections.append(warnings)
    text = _join_document(sections, ())
    if len(text) > max_chars:
        raise RenderBudgetError("max_chars is too small for mandatory Markdown metadata")
    return RenderedMarkdown(
        text=text,
        included_turns=0,
        omitted_turns=0,
        truncated=False,
        compaction_summary_included=False,
    )
