from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from .domain import (
    AmbiguousSessionError,
    ConcurrentSessionWriteError,
    EntryProjection,
    InvalidSessionIdError,
    SessionAccessError,
    SessionEntryRef,
    SessionFormatError,
    SessionHeader,
    SessionIdMismatchError,
    SessionNotFoundError,
    SessionRootError,
    SessionSnapshot,
    SnapshotWarning,
    UnsupportedSessionVersionError,
)
from .parsing import parse_session_entry

SUPPORTED_SESSION_VERSIONS = frozenset({1, 2, 3})
MAX_HEADER_BYTES = 1024 * 1024
MAX_ENTRY_BYTES = 64 * 1024 * 1024


class _MalformedJsonLineError(SessionFormatError):
    """A physical line is not complete UTF-8 JSON."""


def normalize_session_id(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise InvalidSessionIdError("session id must be a canonical UUID")
    try:
        canonical = str(UUID(value))
    except (ValueError, AttributeError) as error:
        raise InvalidSessionIdError("session id must be a canonical UUID") from error
    if value.lower() != canonical:
        raise InvalidSessionIdError("session id must use canonical UUID syntax")
    return canonical


def resolve_session_root(
    explicit: str | os.PathLike[str] | None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    source: str = "pi",
) -> Path:
    environment = os.environ if environ is None else environ
    if source not in ("omp", "pi"):
        raise SessionRootError("source must be omp or pi")
    if explicit is not None:
        selected = os.fspath(explicit)
    elif source == "omp":
        selected = environment.get("OMP_SESSION_DIR") or str((home or Path.home()) / ".omp/agent/sessions")
    elif environment.get("PI_CODING_AGENT_SESSION_DIR"):
        selected = environment["PI_CODING_AGENT_SESSION_DIR"]
    else:
        agent_dir = environment.get("PI_CODING_AGENT_DIR")
        selected = (
            os.path.join(agent_dir, "sessions")
            if agent_dir
            else str((home or Path.home()) / ".pi/agent/sessions")
        )
    if not selected:
        raise SessionRootError("session root must not be empty")
    try:
        return Path(selected).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise SessionRootError("cannot resolve session root safely") from error


def _absolute_path(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _open_regular_file(path: Path) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise SessionAccessError(f"cannot open session file: {path}") from error
    try:
        file_stat = os.fstat(descriptor)
    except OSError as error:
        os.close(descriptor)
        raise SessionAccessError(f"cannot inspect session file: {path}") from error
    if not stat.S_ISREG(file_stat.st_mode):
        os.close(descriptor)
        raise SessionAccessError(f"session path is not a regular file: {path}")
    return descriptor, file_stat


def _object_without_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON object key")
        value[key] = item
    return value


def _reject_nonstandard_constant(value: str) -> object:
    raise ValueError(f"non-standard JSON constant: {value}")


def _decode_object(raw_line: bytes, line_number: int) -> dict[str, object]:
    try:
        decoded = raw_line.decode("utf-8")
        value = json.loads(
            decoded,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise _MalformedJsonLineError(f"malformed JSONL at line {line_number}") from error
    if not isinstance(value, dict):
        raise SessionFormatError(f"JSONL entry at line {line_number} must be an object")
    return value


def _parse_header(value: Mapping[str, object], expected_session_id: str | None) -> SessionHeader:
    if value.get("type") != "session":
        raise SessionFormatError("first JSONL line must be a session header")

    raw_id = value.get("id")
    try:
        session_id = normalize_session_id(raw_id) if isinstance(raw_id, str) else normalize_session_id("")
    except InvalidSessionIdError as error:
        raise SessionFormatError("session header contains an invalid id") from error
    if expected_session_id is not None and session_id != expected_session_id:
        raise SessionIdMismatchError("session header id does not match requested id")

    raw_version = value.get("version", 1)
    if type(raw_version) is not int:
        raise SessionFormatError("session header version must be an integer")
    if raw_version not in SUPPORTED_SESSION_VERSIONS:
        raise UnsupportedSessionVersionError(f"unsupported session version: {raw_version}")

    timestamp = value.get("timestamp")
    cwd = value.get("cwd")
    parent_session = value.get("parentSession")
    if not isinstance(timestamp, str) or not timestamp:
        raise SessionFormatError("session header timestamp must be a non-empty string")
    if not isinstance(cwd, str):
        raise SessionFormatError("session header cwd must be a string")
    if parent_session is not None and not isinstance(parent_session, str):
        raise SessionFormatError("session header parentSession must be a string")
    return SessionHeader(session_id, raw_version, timestamp, cwd, parent_session)


def _read_header_only(path: Path, expected_session_id: str) -> SessionHeader:
    descriptor, _ = _open_regular_file(path)
    with os.fdopen(descriptor, "rb") as stream:
        raw_line = stream.readline(MAX_HEADER_BYTES + 1)
        if not raw_line or len(raw_line) > MAX_HEADER_BYTES:
            raise SessionFormatError("missing or oversized session header")
        value = _decode_object(raw_line.rstrip(b"\r\n"), 1)
        if value.get("type") == "title":
            raw_line = stream.readline(MAX_HEADER_BYTES + 1)
            if not raw_line or len(raw_line) > MAX_HEADER_BYTES:
                raise SessionFormatError("missing or oversized session header after title")
            value = _decode_object(raw_line.rstrip(b"\r\n"), 2)
        return _parse_header(value, expected_session_id)


def _iter_regular_jsonl(root: Path) -> Iterator[Path]:
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as scan:
                children = sorted(scan, key=lambda item: item.name, reverse=True)
        except OSError as error:
            raise SessionRootError(f"cannot search session root: {root}") from error
        for child in children:
            try:
                if child.is_symlink():
                    continue
                if child.is_dir(follow_symlinks=False):
                    pending.append(Path(child.path))
                elif child.name.endswith(".jsonl") and child.is_file(follow_symlinks=False):
                    yield Path(child.path)
            except OSError as error:
                raise SessionRootError(f"cannot inspect session root: {root}") from error


def resolve_session_file(session_id: str, session_root: str | os.PathLike[str]) -> Path:
    canonical_id = normalize_session_id(session_id)
    root = Path(session_root).expanduser().resolve(strict=False)
    if not root.exists() or not root.is_dir():
        raise SessionRootError(f"session root is not a directory: {root}")

    suffix = f"_{canonical_id}.jsonl"
    candidates = [path for path in _iter_regular_jsonl(root) if path.name.lower().endswith(suffix)]
    if not candidates:
        raise SessionNotFoundError(f"session not found: {canonical_id}")
    for candidate in candidates:
        _read_header_only(candidate, canonical_id)
    if len(candidates) > 1:
        raise AmbiguousSessionError(f"multiple session files match: {canonical_id}")
    return _absolute_path(candidates[0])


def resolve_session_source(
    session_id: str, explicit: str | os.PathLike[str] | None = None, *, source: str = "auto"
) -> Path:
    canonical_id = normalize_session_id(session_id)
    if source not in ("auto", "omp", "pi"):
        raise SessionRootError("source must be auto, omp, or pi")
    if explicit is not None:
        return resolve_session_file(canonical_id, resolve_session_root(explicit))
    sources = ("omp", "pi") if source == "auto" else (source,)
    matches: list[Path] = []
    for name in sources:
        root = resolve_session_root(None, source=name)
        if source == "auto" and not root.exists():
            continue
        try:
            match = resolve_session_file(canonical_id, root)
            if match not in matches:
                matches.append(match)
        except SessionNotFoundError:
            continue
    if len(matches) > 1:
        raise AmbiguousSessionError("session exists in both sources; choose --source omp or --source pi")
    if not matches:
        raise SessionNotFoundError(f"session not found: {canonical_id}")
    return matches[0]


def _read_snapshot_line(stream: BinaryIO, read_limit: int) -> tuple[bytes, bool]:
    raw_line = stream.readline(read_limit)
    if not raw_line:
        raise ConcurrentSessionWriteError("session file was truncated during snapshot read")
    return raw_line, raw_line.endswith(b"\n")


def read_session_snapshot(
    file_path: str | os.PathLike[str],
    *,
    expected_session_id: str | None = None,
) -> SessionSnapshot:
    path = _absolute_path(file_path)
    expected = normalize_session_id(expected_session_id) if expected_session_id is not None else None
    descriptor, initial_stat = _open_regular_file(path)
    snapshot_size = initial_stat.st_size
    entries: list[SessionEntryRef] = []
    entry_projections: list[EntryProjection] = []
    warnings: list[SnapshotWarning] = []
    header: SessionHeader | None = None
    remaining = snapshot_size
    line_number = 0

    with os.fdopen(descriptor, "rb") as stream:
        while remaining:
            byte_offset = snapshot_size - remaining
            line_number += 1
            line_limit = MAX_HEADER_BYTES if header is None else MAX_ENTRY_BYTES
            read_limit = min(remaining, line_limit + 1)
            raw_line, terminated = _read_snapshot_line(stream, read_limit)
            remaining -= len(raw_line)
            is_final = remaining == 0
            if len(raw_line) > line_limit:
                if header is None:
                    raise SessionFormatError("session header exceeds the 1 MiB limit")
                raise SessionFormatError("session entry exceeds the 64 MiB line limit")
            body = raw_line[:-1] if terminated else raw_line
            if body.endswith(b"\r"):
                body = body[:-1]
            if not body.strip():
                if header is None:
                    raise SessionFormatError("first JSONL line must be a session header")
                continue
            try:
                value = _decode_object(body, line_number)
            except _MalformedJsonLineError:
                if header is not None and is_final and not terminated:
                    warnings.append(
                        SnapshotWarning(
                            "incomplete_final_line",
                            line_number,
                            "ignored an unterminated malformed final JSONL line",
                        )
                    )
                    break
                raise

            if header is None:
                if line_number == 1 and value.get("type") == "title":
                    continue
                header = _parse_header(value, expected)
                continue
            entry_ref, entry_projection = parse_session_entry(
                value,
                version=header.version,
                ordinal=len(entries),
                previous_id=entries[-1].entry_id if entries else None,
                line_number=line_number,
                byte_offset=byte_offset,
                byte_length=len(raw_line),
            )
            entries.append(entry_ref)
            if entry_projection is not None:
                entry_projections.append(entry_projection)

        final_stat = os.fstat(stream.fileno())
        if final_stat.st_size < snapshot_size:
            raise ConcurrentSessionWriteError("session file shrank during snapshot read")

    if header is None:
        raise SessionFormatError("session file has no header")
    return SessionSnapshot(
        path=path,
        size_bytes=snapshot_size,
        header=header,
        entries=tuple(entries),
        warnings=tuple(warnings),
        entry_projections=tuple(entry_projections),
    )
