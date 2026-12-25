from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from .domain import (
    CompactionFormatError,
    CompactionProjection,
    EntryProjection,
    MessageFormatError,
    MessageProjection,
    MessageRole,
    SessionEntryRef,
    SessionFormatError,
    VisibleMessage,
)


def _extract_text_blocks(content: object, *, line_number: int) -> tuple[str, ...]:
    if content is None:
        return ()
    if isinstance(content, str):
        return (content,)
    if not isinstance(content, list):
        raise MessageFormatError(f"message content at line {line_number} must be a string or array")

    text_blocks: list[str] = []
    for block_index, block in enumerate(content):
        if not isinstance(block, Mapping):
            raise MessageFormatError(
                f"content block {block_index} at line {line_number} must be an object"
            )
        block_value = cast(Mapping[str, object], block)
        block_type = block_value.get("type")
        if not isinstance(block_type, str) or not block_type:
            raise MessageFormatError(
                f"content block {block_index} at line {line_number} has no valid type"
            )
        if block_type != "text":
            continue
        text = block_value.get("text")
        if not isinstance(text, str):
            raise MessageFormatError(
                f"text block {block_index} at line {line_number} must contain a string"
            )
        text_blocks.append(text)
    return tuple(text_blocks)


def parse_visible_message(
    value: object,
    *,
    line_number: int,
) -> VisibleMessage | None:
    if not isinstance(value, Mapping):
        raise MessageFormatError(f"message at line {line_number} must be an object")
    message_value = cast(Mapping[str, object], value)
    role = message_value.get("role")
    if not isinstance(role, str) or not role:
        raise MessageFormatError(f"message at line {line_number} has no valid role")
    if role not in {"user", "assistant"}:
        return None
    return VisibleMessage(
        role=cast(MessageRole, role),
        text_blocks=_extract_text_blocks(
            message_value.get("content"),
            line_number=line_number,
        ),
    )


def _legacy_first_kept_id(value: Mapping[str, object], *, ordinal: int, line_number: int) -> str:
    raw_index = value.get("firstKeptEntryIndex")
    if type(raw_index) is not int or raw_index < 1 or raw_index > ordinal:
        raise CompactionFormatError(
            f"legacy compaction at line {line_number} has an invalid firstKeptEntryIndex"
        )
    return f"legacy-{raw_index - 1:08x}"


def _parse_retained_tail(value: object, *, line_number: int) -> tuple[VisibleMessage, ...]:
    if not isinstance(value, list):
        raise CompactionFormatError(f"retainedTail at line {line_number} must be an array")
    messages: list[VisibleMessage] = []
    for item in value:
        message = parse_visible_message(item, line_number=line_number)
        if message is not None:
            messages.append(message)
    return tuple(messages)


def _parse_compaction(
    value: Mapping[str, object],
    *,
    entry_id: str,
    version: int,
    ordinal: int,
    line_number: int,
) -> CompactionProjection:
    summary = value.get("summary")
    if not isinstance(summary, str):
        raise CompactionFormatError(f"compaction summary at line {line_number} must be a string")

    retained_tail: tuple[VisibleMessage, ...] | None = None
    if "retainedTail" in value:
        retained_tail = _parse_retained_tail(value["retainedTail"], line_number=line_number)

    first_kept_entry_id: str | None = None
    if "firstKeptEntryId" in value:
        raw_first_kept_id = value["firstKeptEntryId"]
        if not isinstance(raw_first_kept_id, str) or not raw_first_kept_id:
            raise CompactionFormatError(
                f"compaction at line {line_number} has an invalid firstKeptEntryId"
            )
        first_kept_entry_id = raw_first_kept_id
    elif version == 1 and "firstKeptEntryIndex" in value:
        first_kept_entry_id = _legacy_first_kept_id(
            value,
            ordinal=ordinal,
            line_number=line_number,
        )

    if retained_tail is None and first_kept_entry_id is None:
        if version == 1:
            first_kept_entry_id = _legacy_first_kept_id(
                value,
                ordinal=ordinal,
                line_number=line_number,
            )
        else:
            raise CompactionFormatError(
                f"compaction at line {line_number} has no retained context boundary"
            )

    return CompactionProjection(
        entry_id=entry_id,
        summary=summary,
        first_kept_entry_id=first_kept_entry_id,
        retained_tail=retained_tail,
    )


def parse_session_entry(
    value: Mapping[str, object],
    *,
    version: int,
    ordinal: int,
    previous_id: str | None,
    line_number: int,
    byte_offset: int,
    byte_length: int,
) -> tuple[SessionEntryRef, EntryProjection | None]:
    entry_type = value.get("type")
    timestamp = value.get("timestamp")
    if not isinstance(entry_type, str) or not entry_type or entry_type == "session":
        raise SessionFormatError(f"invalid entry type at line {line_number}")
    if not isinstance(timestamp, str) or not timestamp:
        raise SessionFormatError(f"invalid entry timestamp at line {line_number}")

    if version == 1:
        entry_id = f"legacy-{ordinal:08x}"
        parent_id = previous_id
        synthetic_id = True
    else:
        raw_entry_id = value.get("id")
        if not isinstance(raw_entry_id, str) or not raw_entry_id:
            raise SessionFormatError(f"invalid entry id at line {line_number}")
        entry_id = raw_entry_id
        if "parentId" not in value:
            raise SessionFormatError(f"missing parentId at line {line_number}")
        parent_id = value["parentId"]
        if parent_id is not None and (not isinstance(parent_id, str) or not parent_id):
            raise SessionFormatError(f"invalid parentId at line {line_number}")
        synthetic_id = False

    entry_ref = SessionEntryRef(
        entry_type=entry_type,
        entry_id=entry_id,
        parent_id=parent_id,
        timestamp=timestamp,
        ordinal=ordinal,
        line_number=line_number,
        byte_offset=byte_offset,
        byte_length=byte_length,
        synthetic_id=synthetic_id,
    )

    projection: EntryProjection | None = None
    if entry_type == "message":
        message = parse_visible_message(value.get("message"), line_number=line_number)
        if message is not None:
            projection = MessageProjection(entry_id=entry_id, message=message)
    elif entry_type == "compaction":
        projection = _parse_compaction(
            value,
            entry_id=entry_id,
            version=version,
            ordinal=ordinal,
            line_number=line_number,
        )
    return entry_ref, projection
