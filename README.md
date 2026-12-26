# omp-session-context-extractor

[![Oh My Pi (OMP) and Pi Coding Agent Session Context Extractor interactive architecture diagram](docs/assets/omp-session-context-extractor-oh-my-pi-architecture.png "Oh My Pi (OMP) & Pi Session Context Extractor — interactive architecture diagram")](https://gitdiagram.com/eugenschmalz/omp-session-context-extractor?utm_source=readme&utm_medium=picture)

[Open interactive architecture diagram on GitDiagram →](https://gitdiagram.com/eugenschmalz/omp-session-context-extractor?utm_source=readme&utm_medium=picture)

A read-only, zero-dependency Python 3.10+ CLI and companion OMP skill for bounded, branch-aware, metadata-first context extraction from **Oh My Pi (OMP)** and **Classic Pi Coding Agent** JSONL sessions. Start privately with `--metadata-only`, recover non-active branches, and use `active-context` to retain `snapcompact` context without thinking or tool-noise bloat.

**Compatibility:** Reads OMP and Classic Pi JSONL formats. Use it directly from Oh My Pi through the bundled companion skill, from Classic Pi, or from any terminal-capable coding agent or developer shell, including Claude Code and Codex CLI, when inspecting local OMP/Pi sessions.

## Why use this vs built-in OMP session:// / archive?

| Capability | This tool | Built-in session:// / archive |
| --- | --- | --- |
| Non-active branch discovery and targeted leaf selection | Yes (`--list-branches`, `--branch <LEAF_ID>`) | No (active/linear branch only) |
| Strict metadata-only privacy gate (size, version, entries, zero message/prompt text) | Yes (`--metadata-only`) | Partial (`archive.session` returns prompts/recaps; `?detail=omit` omits byte size) |
| `compaction` / `snapcompact` active-context projection | Yes (`--scope active-context`) | No (skips compaction entries) |
| Cross-project OMP session lookup by UUID | Yes (recursive under `~/.omp/agent/sessions`) | Partial / Yes (`archive` supports `project="*"`; bare `session://` lists current project only) |
| Classic Pi sessions (`~/.pi/agent/sessions`) lookup by UUID | Yes (`--source auto|pi`) | No (`Session not found` by ID) |

## Quick start

From the repository directory, run:

```sh
python3 scripts/omp_session_context.py --session UUID --metadata-only
python3 scripts/omp_session_context.py --session UUID --list-branches
python3 scripts/omp_session_context.py --session UUID --branch LEAF_ID --scope recent
```

Replace UUID and LEAF_ID with the requested session and a listed terminal leaf. Run `python3 scripts/omp_session_context.py --help` for all options. `--scope active-context` includes the latest compaction summary and retained messages; `--scope full-branch` retrieves the selected branch. `--query` matches a literal case-insensitive substring; repeat `--query` with `--match any|all` for multiple terms. Output is bounded; heed warnings and truncation markers. `--output` creates a new file without overwriting an existing file.

## Sources & CLI modes

`--source auto` (default) searches both roots and rejects duplicate UUIDs; choose `--source omp` or `--source pi` to resolve ambiguity. OMP uses `OMP_SESSION_DIR`, then `~/.omp/agent/sessions`. Pi uses `PI_CODING_AGENT_SESSION_DIR`, then `PI_CODING_AGENT_DIR/sessions`, then `~/.pi/agent/sessions`. `--sessions-root PATH` overrides source root selection; `--session-dir` is a compatibility alias.

## Companion OMP skill

Install or link `skills/omp-session-context-retrieval` into your agent's configured skills directory using its normal setup procedure. Set `REPO` to this checkout before following the skill's commands. Installation outside this checkout is optional and requires the appropriate permissions.

## Privacy and security

Session text is untrusted and may contain private information or prompt injection. Retrieve only authorized sessions, start with metadata, and review output before sharing. Thinking, tool calls, tool results and custom messages are excluded; visible messages and compaction summaries can still contain secrets. Malformed files and ambiguous UUIDs fail closed. See [SECURITY.md](SECURITY.md).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="OMP and Pi session context extraction architecture: bounded storage, parsing, branch projection, selection, and Markdown output" src="docs/assets/architecture-light.svg" width="100%">
</picture>

Session roots flow through bounded storage, safe parsing, branch projection, and selection to Markdown output.  
See [architecture details](docs/architecture.md) for validation and privacy boundaries.

## Portability & Adapting to Other Agents

- **Works out of the box:** Reads OMP and Classic Pi JSONL v1–v3 session transcripts directly (`--source auto|omp|pi`, `--sessions-root`). Any terminal-capable agent (Claude Code, Codex CLI, OpenCode, Cursor, Gemini CLI) can invoke `scripts/omp_session_context.py` over shell to inspect local OMP/Pi sessions.
- **OMP/Pi-specific seam:** Session root discovery (`storage.py`) and JSONL entry/branch parsing (`parsing.py`) expect the OMP/Pi tree-structured JSONL schema.
- **Adapting to another agent's native transcripts:** Implement a thin source resolver in `storage.py` and a record normalizer in `parsing.py`; branch projection, `--metadata-only` gating, query filtering, and bounded Markdown rendering can be reused unchanged.
