#!/usr/bin/env python3
"""Read-only CLI facade for bounded OMP and Pi session context extraction."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omp_session_context import (  # noqa: E402
    AmbiguousSessionError,
    BranchMetadata,
    BranchNotFoundError,
    BranchNotLeafError,
    BranchSelectionError,
    CompactionBoundaryError,
    CompactionFormatError,
    CompactionProjection,
    ConcurrentSessionWriteError,
    DEFAULT_BRANCH_PREVIEW_CHARS,
    DEFAULT_CONTEXT_TURNS,
    DEFAULT_MAX_CHARS,
    DEFAULT_RECENT_TURNS,
    DEFAULT_TARGETED_MAX_CHARS,
    DuplicateEntryIdError,
    EntryProjection,
    InvalidSessionIdError,
    MAX_ENTRY_BYTES,
    MAX_HEADER_BYTES,
    MatchMode,
    MessageFormatError,
    MessageProjection,
    MessageRole,
    MissingParentError,
    MultipleRootsError,
    NO_VISIBLE_USER_PREVIEW,
    OutputWriteError,
    ParentOrderError,
    ProjectionArgumentError,
    ProjectionScope,
    RenderArgumentError,
    RenderBudgetError,
    RenderedBranchList,
    RenderedMarkdown,
    SUPPORTED_SESSION_VERSIONS,
    SelectionArgumentError,
    SessionAccessError,
    SessionContextError,
    SessionCycleError,
    SessionEntryRef,
    SessionFormatError,
    SessionHeader,
    SessionIdMismatchError,
    SessionNotFoundError,
    SessionRootError,
    SessionSnapshot,
    SnapshotWarning,
    TranscriptProjection,
    TranscriptTurn,
    UnsupportedSessionVersionError,
    VALID_MATCH_MODES,
    VALID_PROJECTION_SCOPES,
    VisibleMessage,
    build_active_branch,
    build_session_branches,
    build_turns,
    discover_branches,
    normalize_session_id,
    project_transcript,
    read_session_snapshot,
    render_branch_list,
    render_markdown,
    render_metadata,
    resolve_session_file,
    resolve_session_root,
    select_transcript,
)
from omp_session_context import __all__ as _CORE_EXPORTS  # noqa: E402
from omp_session_context.storage import resolve_session_source  # noqa: E402

__all__ = list(_CORE_EXPORTS)


class CliArgumentError(SessionContextError):
    """A supported CLI mode was combined with incompatible arguments."""


@dataclass(frozen=True, slots=True)
class CliArguments:
    session_id: str
    session_dir: str | None
    source: str
    scope: ProjectionScope
    last_turns: int
    queries: tuple[str, ...]
    match_mode: MatchMode
    context_turns: int
    max_chars: int
    output: Path | None
    metadata_only: bool
    list_branches: bool
    branch_id: str | None


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omp-session-context",
        description="Extract bounded user/assistant context from one local OMP or Pi session.",
    )
    parser.add_argument("--session", required=True, help="canonical OMP or Pi session UUID")
    parser.add_argument("--sessions-root", "--session-dir", dest="session_dir", help="session storage root")
    parser.add_argument("--source", choices=("auto", "omp", "pi"), default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--list-branches", action="store_true")
    mode.add_argument("--branch", metavar="LEAF_ID")
    parser.add_argument(
        "--scope",
        choices=sorted(VALID_PROJECTION_SCOPES),
        default=None,
    )
    parser.add_argument(
        "--last-turns",
        type=_positive_integer,
        default=None,
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="literal case-insensitive substring filter; repeat --query for multiple terms (combined via --match any|all)",
    )
    parser.add_argument(
        "--match",
        dest="match_mode",
        choices=sorted(VALID_MATCH_MODES),
        default=None,
    )
    parser.add_argument(
        "--context-turns",
        type=_non_negative_integer,
        default=None,
    )
    parser.add_argument(
        "--max-chars",
        type=_positive_integer,
        default=None,
        help="character budget (default: 30000, or 200000 with --branch)",
    )
    parser.add_argument("--output", help="create a new Markdown file instead of stdout")
    return parser


def _parse_arguments(argv: Sequence[str] | None) -> CliArguments:
    namespace = _build_parser().parse_args(None if argv is None else list(argv))
    branch_id = cast(str | None, namespace.branch)
    list_branches = cast(bool, namespace.list_branches)
    scope_value = cast(str | None, namespace.scope)
    last_turns_value = cast(int | None, namespace.last_turns)
    queries = tuple(cast(list[str], namespace.query))
    match_mode_value = cast(str | None, namespace.match_mode)
    context_turns_value = cast(int | None, namespace.context_turns)
    max_chars_value = cast(int | None, namespace.max_chars)
    if list_branches and (
        scope_value is not None
        or last_turns_value is not None
        or queries
        or match_mode_value is not None
        or context_turns_value is not None
    ):
        raise CliArgumentError(
            "--list-branches cannot be combined with transcript selection arguments"
        )

    scope = scope_value or ("full-branch" if branch_id is not None else "recent")
    max_chars = (
        max_chars_value
        if max_chars_value is not None
        else DEFAULT_TARGETED_MAX_CHARS
        if branch_id is not None
        else DEFAULT_MAX_CHARS
    )
    output_value = cast(str | None, namespace.output)
    return CliArguments(
        session_id=cast(str, namespace.session),
        session_dir=cast(str | None, namespace.session_dir),
        source=cast(str, namespace.source),
        scope=cast(ProjectionScope, scope),
        last_turns=(
            last_turns_value
            if last_turns_value is not None
            else DEFAULT_RECENT_TURNS
        ),
        queries=queries,
        match_mode=cast(MatchMode, match_mode_value or "any"),
        context_turns=(
            context_turns_value
            if context_turns_value is not None
            else DEFAULT_CONTEXT_TURNS
        ),
        max_chars=max_chars,
        output=Path(output_value) if output_value is not None else None,
        metadata_only=cast(bool, namespace.metadata_only),
        list_branches=list_branches,
        branch_id=branch_id,
    )


def _extract(arguments: CliArguments) -> RenderedMarkdown | RenderedBranchList:
    session_id = normalize_session_id(arguments.session_id)
    session_file = resolve_session_source(session_id, arguments.session_dir, source=arguments.source)
    snapshot = read_session_snapshot(
        session_file,
        expected_session_id=session_id,
    )
    if arguments.metadata_only:
        return render_metadata(snapshot, max_chars=arguments.max_chars)
    if arguments.list_branches:
        return render_branch_list(
            snapshot,
            discover_branches(snapshot),
            max_chars=arguments.max_chars,
        )

    projection = project_transcript(
        snapshot,
        arguments.scope,
        last_turns=arguments.last_turns,
        branch_leaf_id=arguments.branch_id,
    )
    selection = select_transcript(
        projection,
        queries=arguments.queries,
        match_mode=arguments.match_mode,
        context_turns=arguments.context_turns,
    )
    return render_markdown(
        snapshot,
        selection,
        max_chars=arguments.max_chars,
    )


def _private_exclusive_opener(path: str, flags: int) -> int:
    safe_flags = flags | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(path, safe_flags, 0o600)


def _write_exclusive(path: Path, text: str) -> None:
    created = False
    try:
        with open(
            path,
            "x",
            encoding="utf-8",
            newline="",
            opener=_private_exclusive_opener,
        ) as stream:
            created = True
            written = stream.write(text)
            if written != len(text):
                raise OSError("incomplete output write")
    except FileExistsError as error:
        raise OutputWriteError(f"output path already exists: {path}") from error
    except (OSError, UnicodeError) as error:
        if created:
            try:
                path.unlink()
            except OSError as cleanup_error:
                raise OutputWriteError(
                    f"cannot write output file; partial file may remain: {path}"
                ) from cleanup_error
        raise OutputWriteError(f"cannot write output file: {path}") from error


def _emit(
    arguments: CliArguments,
    rendered: RenderedMarkdown | RenderedBranchList,
) -> None:
    if arguments.output is not None:
        _write_exclusive(arguments.output, rendered.text)
        return
    try:
        sys.stdout.write(rendered.text)
    except (OSError, UnicodeError) as error:
        raise OutputWriteError("cannot write Markdown to stdout") from error


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = _parse_arguments(argv)
        rendered = _extract(arguments)
        _emit(arguments, rendered)
    except SessionContextError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
