from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

SESSION_ID = "01111111-2222-7333-8444-555555555555"
OTHER_SESSION_ID = "02222222-3333-7444-8555-666666666666"


def session_header(
    session_id: str = SESSION_ID,
    *,
    version: int | None = 3,
) -> dict[str, object]:
    header: dict[str, object] = {
        "type": "session",
        "id": session_id,
        "timestamp": "2026-01-02T03:04:05.000Z",
        "cwd": "/synthetic/project",
    }
    if version is not None:
        header["version"] = version
    return header


def entry(
    entry_id: str,
    parent_id: str | None,
    *,
    entry_type: str = "message",
) -> dict[str, object]:
    return {
        "type": entry_type,
        "id": entry_id,
        "parentId": parent_id,
        "timestamp": "2026-01-02T03:04:06.000Z",
        "message": {"role": "user", "content": "synthetic"},
    }


def message_entry(
    entry_id: str,
    parent_id: str | None,
    role: str,
    content: object,
) -> dict[str, object]:
    value = entry(entry_id, parent_id)
    value["message"] = {"role": role, "content": content}
    return value


def compaction_entry(
    entry_id: str,
    parent_id: str,
    summary: str,
    *,
    first_kept_entry_id: str | None = None,
    retained_tail: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    value = entry(entry_id, parent_id, entry_type="compaction")
    del value["message"]
    value["summary"] = summary
    value["tokensBefore"] = 1000
    if first_kept_entry_id is not None:
        value["firstKeptEntryId"] = first_kept_entry_id
    if retained_tail is not None:
        value["retainedTail"] = list(retained_tail)
    return value


def write_jsonl(
    path: Path,
    objects: Sequence[Mapping[str, object]],
    *,
    trailing_newline: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(item, separators=(",", ":")) for item in objects)
    if trailing_newline:
        text += "\n"
    path.write_text(text, encoding="utf-8")
