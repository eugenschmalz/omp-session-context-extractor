from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence, TypeAlias


class SessionContextError(Exception):
    """Base error for safe session-context extraction."""


class InvalidSessionIdError(SessionContextError):
    """The requested session identifier is not a canonical UUID."""


class SessionRootError(SessionContextError):
    """The configured session root cannot be searched safely."""


class SessionNotFoundError(SessionContextError):
    """No session file matched the requested identifier."""


class AmbiguousSessionError(SessionContextError):
    """More than one session file matched the requested identifier."""


class SessionAccessError(SessionContextError):
    """A session file could not be opened as a regular read-only file."""


class SessionFormatError(SessionContextError):
    """The session JSONL structure is malformed or unsupported."""


class UnsupportedSessionVersionError(SessionFormatError):
    """The session version is newer than this extractor understands."""


class SessionIdMismatchError(SessionFormatError):
    """The session header does not match the requested identifier."""


class ConcurrentSessionWriteError(SessionFormatError):
    """The stable read boundary disappeared while reading the file."""


class DuplicateEntryIdError(SessionFormatError):
    """Two session entries use the same identifier."""


class MissingParentError(SessionFormatError):
    """A session entry references a parent that is absent."""


class ParentOrderError(SessionFormatError):
    """A session entry references a parent appended after the child."""


class SessionCycleError(SessionFormatError):
    """The parent graph contains a cycle."""


class MultipleRootsError(SessionFormatError):
    """A non-empty session tree does not have exactly one root."""


class MessageFormatError(SessionFormatError):
    """A permitted message has an invalid role or content shape."""


class CompactionFormatError(SessionFormatError):
    """A compaction entry cannot be projected safely."""


class CompactionBoundaryError(SessionFormatError):
    """A compaction boundary is not on the selected parent branch."""


class BranchSelectionError(SessionContextError):
    """A requested branch identifier cannot select a terminal session leaf."""


class BranchNotFoundError(BranchSelectionError):
    """The requested terminal branch identifier is absent."""


class BranchNotLeafError(BranchSelectionError):
    """The requested branch identifier refers to a non-terminal entry."""


class ProjectionArgumentError(SessionContextError):
    """A transcript projection argument is outside its public contract."""


class SelectionArgumentError(SessionContextError):
    """A transcript selection argument is outside its public contract."""


class RenderArgumentError(SessionContextError):
    """A Markdown rendering argument is outside its public contract."""


class RenderBudgetError(RenderArgumentError):
    """Mandatory Markdown metadata cannot fit within the character budget."""


class OutputWriteError(SessionContextError):
    """An explicitly requested output destination could not be written safely."""


MessageRole: TypeAlias = Literal["user", "assistant"]
ProjectionScope: TypeAlias = Literal["recent", "active-context", "full-branch"]
MatchMode: TypeAlias = Literal["any", "all"]


@dataclass(frozen=True, slots=True)
class SessionHeader:
    session_id: str
    version: int
    timestamp: str
    cwd: str
    parent_session: str | None


@dataclass(frozen=True, slots=True)
class SessionEntryRef:
    entry_type: str
    entry_id: str
    parent_id: str | None
    timestamp: str
    ordinal: int
    line_number: int
    byte_offset: int
    byte_length: int
    synthetic_id: bool = False


@dataclass(frozen=True, slots=True)
class VisibleMessage:
    role: MessageRole
    text_blocks: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MessageProjection:
    entry_id: str
    message: VisibleMessage


@dataclass(frozen=True, slots=True)
class CompactionProjection:
    entry_id: str
    summary: str
    first_kept_entry_id: str | None
    retained_tail: tuple[VisibleMessage, ...] | None


EntryProjection: TypeAlias = MessageProjection | CompactionProjection


@dataclass(frozen=True, slots=True)
class SnapshotWarning:
    code: str
    line_number: int
    message: str


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    path: Path
    size_bytes: int
    header: SessionHeader
    entries: tuple[SessionEntryRef, ...]
    warnings: tuple[SnapshotWarning, ...]
    entry_projections: tuple[EntryProjection, ...]


@dataclass(frozen=True, slots=True)
class BranchMetadata:
    leaf_id: str
    timestamp: str
    turn_count: int
    preview: str


@dataclass(frozen=True, slots=True)
class TranscriptTurn:
    ordinal: int
    user: VisibleMessage | None
    assistant_messages: tuple[VisibleMessage, ...]

    @property
    def is_partial(self) -> bool:
        return self.user is None


@dataclass(frozen=True, slots=True)
class TranscriptProjection:
    scope: ProjectionScope
    turns: tuple[TranscriptTurn, ...]
    available_turns: int
    compaction_summary: str | None
    branch_leaf_id: str | None = None

    @property
    def omitted_turns(self) -> int:
        return self.available_turns - len(self.turns)


@dataclass(frozen=True, slots=True)
class RenderedMarkdown:
    text: str
    included_turns: int
    omitted_turns: int
    truncated: bool
    compaction_summary_included: bool

    @property
    def character_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True, slots=True)
class RenderedBranchList:
    text: str
    branch_count: int

    @property
    def character_count(self) -> int:
        return len(self.text)


def _validate_session_tree(
    entries: Sequence[SessionEntryRef],
) -> tuple[dict[str, SessionEntryRef], frozenset[str]]:
    if not entries:
        return {}, frozenset()

    by_id: dict[str, SessionEntryRef] = {}
    for entry in entries:
        if entry.entry_id in by_id:
            raise DuplicateEntryIdError(f"duplicate entry id at line {entry.line_number}")
        by_id[entry.entry_id] = entry

    for entry in entries:
        if entry.parent_id is not None and entry.parent_id not in by_id:
            raise MissingParentError(f"missing parent for entry at line {entry.line_number}")

    resolved: set[str] = set()
    for entry in entries:
        current_id: str | None = entry.entry_id
        trail: set[str] = set()
        while current_id is not None and current_id not in resolved:
            if current_id in trail:
                raise SessionCycleError(
                    f"parent cycle includes entry at line {by_id[current_id].line_number}"
                )
            trail.add(current_id)
            current_id = by_id[current_id].parent_id
        resolved.update(trail)

    positions = {entry.entry_id: position for position, entry in enumerate(entries)}
    for entry in entries:
        if entry.parent_id is not None and positions[entry.parent_id] >= positions[entry.entry_id]:
            raise ParentOrderError(f"parent appears after child at line {entry.line_number}")

    roots = [entry for entry in entries if entry.parent_id is None]
    if len(roots) != 1:
        raise MultipleRootsError(f"expected one root entry, found {len(roots)}")

    parent_ids = frozenset(
        entry.parent_id for entry in entries if entry.parent_id is not None
    )
    return by_id, parent_ids


def _path_to_root(
    leaf: SessionEntryRef,
    by_id: dict[str, SessionEntryRef],
) -> tuple[SessionEntryRef, ...]:
    branch: list[SessionEntryRef] = []
    current: SessionEntryRef | None = leaf
    while current is not None:
        branch.append(current)
        current = by_id[current.parent_id] if current.parent_id is not None else None
    branch.reverse()
    return tuple(branch)


def build_active_branch(
    entries: Sequence[SessionEntryRef],
    *,
    leaf_id: str | None = None,
) -> tuple[SessionEntryRef, ...]:
    """Validate the full graph and return the path to one terminal leaf."""
    by_id, parent_ids = _validate_session_tree(entries)
    if not entries:
        if leaf_id is None:
            return ()
        raise BranchNotFoundError("requested branch leaf was not found")

    if leaf_id is None:
        leaf = entries[-1]
    else:
        if not isinstance(leaf_id, str) or not leaf_id:
            raise BranchNotFoundError("requested branch leaf was not found")
        leaf = by_id.get(leaf_id)
        if leaf is None:
            raise BranchNotFoundError("requested branch leaf was not found")
        if leaf.entry_id in parent_ids:
            raise BranchNotLeafError("requested branch id is not a terminal leaf")
    return _path_to_root(leaf, by_id)


def build_session_branches(
    entries: Sequence[SessionEntryRef],
) -> tuple[tuple[SessionEntryRef, ...], ...]:
    """Validate the full graph and return every terminal path in entry order."""
    by_id, parent_ids = _validate_session_tree(entries)
    leaves = tuple(entry for entry in entries if entry.entry_id not in parent_ids)
    return tuple(_path_to_root(leaf, by_id) for leaf in leaves)
