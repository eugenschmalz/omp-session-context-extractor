#!/usr/bin/env python3
"""Synthetic local benchmark for bounded session context extraction."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omp_session_context import (  # noqa: E402
    project_transcript,
    read_session_snapshot,
    render_markdown,
    resolve_session_file,
)

SESSION_ID = "01111111-2222-7333-8444-555555555555"
TOOL_MARKER = "EXCLUDED_TOOL_PAYLOAD_MARKER"
DEFAULT_TARGET_BYTES = 11 * 1024 * 1024
DEFAULT_PAYLOAD_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    file_bytes: int
    entries: int
    elapsed_seconds: float
    peak_mib: float
    rendered_chars: int
    excluded_payload_retained: bool


def _write_json_line(stream: BinaryIO, value: Mapping[str, object]) -> None:
    encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
    stream.write(encoded + b"\n")


def _message_entry(
    entry_id: str,
    parent_id: str | None,
    role: str,
    content: object,
) -> dict[str, object]:
    return {
        "type": "message",
        "id": entry_id,
        "parentId": parent_id,
        "timestamp": "2026-01-02T03:04:06.000Z",
        "message": {"role": role, "content": content},
    }


def _write_fixture(path: Path, target_bytes: int, payload_bytes: int) -> int:
    payload = f"{TOOL_MARKER}:" + ("x" * payload_bytes)
    entry_count = 0
    parent_id: str | None = None
    with path.open("wb") as stream:
        _write_json_line(
            stream,
            {
                "type": "session",
                "version": 3,
                "id": SESSION_ID,
                "timestamp": "2026-01-02T03:04:05.000Z",
                "cwd": "/synthetic/benchmark",
            },
        )
        root_id = "entry00000000"
        _write_json_line(stream, _message_entry(root_id, None, "user", "benchmark request"))
        parent_id = root_id
        entry_count += 1

        index = 1
        while stream.tell() < target_bytes:
            entry_id = f"entry{index:08d}"
            _write_json_line(
                stream,
                _message_entry(entry_id, parent_id, "toolResult", payload),
            )
            parent_id = entry_id
            entry_count += 1
            index += 1

        final_id = f"entry{index:08d}"
        _write_json_line(
            stream,
            _message_entry(final_id, parent_id, "assistant", "benchmark answer"),
        )
        entry_count += 1
    return entry_count


def run_benchmark(
    *,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    payload_bytes: int = DEFAULT_PAYLOAD_BYTES,
) -> BenchmarkResult:
    if type(target_bytes) is not int or target_bytes <= 0:
        raise ValueError("target_bytes must be a positive integer")
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("payload_bytes must be a positive integer")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        session_path = root / f"benchmark_{SESSION_ID}.jsonl"
        expected_entries = _write_fixture(session_path, target_bytes, payload_bytes)
        file_bytes = session_path.stat().st_size

        gc.collect()
        tracemalloc.start()
        started = time.perf_counter()
        resolved = resolve_session_file(SESSION_ID, root)
        snapshot = read_session_snapshot(resolved, expected_session_id=SESSION_ID)
        projection = project_transcript(snapshot, "recent", last_turns=2)
        rendered = render_markdown(snapshot, projection, max_chars=30_000)
        elapsed_seconds = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        payload_retained = TOOL_MARKER in repr(snapshot) or TOOL_MARKER in rendered.text
        if len(snapshot.entries) != expected_entries:
            raise RuntimeError("benchmark snapshot entry count mismatch")

    return BenchmarkResult(
        file_bytes=file_bytes,
        entries=expected_entries,
        elapsed_seconds=elapsed_seconds,
        peak_mib=peak_bytes / (1024 * 1024),
        rendered_chars=rendered.character_count,
        excluded_payload_retained=payload_retained,
    )


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-mib", type=_positive_float, default=11.0)
    parser.add_argument("--payload-kib", type=_positive_float, default=64.0)
    parser.add_argument("--max-seconds", type=_positive_float, default=2.0)
    parser.add_argument("--max-peak-mib", type=_positive_float, default=32.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(None if argv is None else list(argv))
    result = run_benchmark(
        target_bytes=max(1, int(arguments.target_mib * 1024 * 1024)),
        payload_bytes=max(1, int(arguments.payload_kib * 1024)),
    )
    print(f"file_bytes={result.file_bytes}")
    print(f"entries={result.entries}")
    print(f"elapsed_seconds={result.elapsed_seconds:.6f}")
    print(f"peak_mib={result.peak_mib:.3f}")
    print(f"rendered_chars={result.rendered_chars}")
    print(f"excluded_payload_retained={str(result.excluded_payload_retained).lower()}")

    failed = (
        result.elapsed_seconds > arguments.max_seconds
        or result.peak_mib > arguments.max_peak_mib
        or result.excluded_payload_retained
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
