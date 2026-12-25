from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.omp_session_context import (
    BranchNotFoundError,
    BranchNotLeafError,
    DEFAULT_BRANCH_PREVIEW_CHARS,
    MissingParentError,
    NO_VISIBLE_USER_PREVIEW,
    RenderBudgetError,
    SessionSnapshot,
    build_active_branch,
    build_session_branches,
    discover_branches,
    project_transcript,
    read_session_snapshot,
    render_branch_list,
    render_markdown,
)
from tests._support import (
    compaction_entry,
    message_entry,
    session_header,
    write_jsonl,
)


class BranchDiscoveryTests(unittest.TestCase):
    def _snapshot(
        self,
        entries: list[dict[str, object]],
        *,
        version: int | None = 3,
    ) -> SessionSnapshot:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "session.jsonl"
        write_jsonl(path, [session_header(version=version), *entries])
        return read_session_snapshot(path)

    @staticmethod
    def _branched_entries() -> list[dict[str, object]]:
        old_leaf = message_entry(
            "old-leaf",
            "old-user",
            "assistant",
            "OLD_ASSISTANT_SECRET",
        )
        old_leaf["timestamp"] = "2026-01-02T03:05:00.000Z"
        new_leaf = message_entry(
            "new-leaf",
            "new-user",
            "assistant",
            "NEW_ASSISTANT_SECRET",
        )
        new_leaf["timestamp"] = "2026-01-02T03:06:00.000Z"
        return [
            message_entry("root-user", None, "user", "shared request"),
            message_entry("shared-answer", "root-user", "assistant", "shared answer"),
            message_entry("old-user", "shared-answer", "user", "older workflow"),
            old_leaf,
            message_entry("new-user", "shared-answer", "user", "newer workflow"),
            new_leaf,
        ]

    def test_enumerates_terminal_paths_and_targets_an_older_leaf(self) -> None:
        snapshot = self._snapshot(self._branched_entries())

        branches = build_session_branches(snapshot.entries)
        active = build_active_branch(snapshot.entries)
        older = build_active_branch(snapshot.entries, leaf_id="old-leaf")

        self.assertEqual([branch[-1].entry_id for branch in branches], ["old-leaf", "new-leaf"])
        self.assertEqual([entry.entry_id for entry in older], [
            "root-user",
            "shared-answer",
            "old-user",
            "old-leaf",
        ])
        self.assertEqual(active[-1].entry_id, "new-leaf")

        projection = project_transcript(
            snapshot,
            "full-branch",
            branch_leaf_id="old-leaf",
        )
        self.assertEqual(projection.branch_leaf_id, "old-leaf")
        self.assertIn("older workflow", repr(projection))
        self.assertNotIn("newer workflow", repr(projection))
        self.assertNotIn("NEW_ASSISTANT_SECRET", repr(projection))

    def test_rejects_unknown_and_non_terminal_branch_ids(self) -> None:
        snapshot = self._snapshot(self._branched_entries())

        with self.assertRaises(BranchNotFoundError):
            build_active_branch(snapshot.entries, leaf_id="missing")
        with self.assertRaises(BranchNotLeafError):
            build_active_branch(snapshot.entries, leaf_id="shared-answer")

    def test_target_lookup_still_validates_the_entire_graph(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("root", None, "user", "root"),
                message_entry("good-leaf", "root", "assistant", "good"),
                message_entry("broken-leaf", "missing", "assistant", "broken"),
            ]
        )

        with self.assertRaises(MissingParentError):
            build_active_branch(snapshot.entries, leaf_id="good-leaf")

    def test_discovery_reports_required_safe_metadata(self) -> None:
        snapshot = self._snapshot(self._branched_entries())

        branches = discover_branches(snapshot)
        rendered = render_branch_list(snapshot, branches)

        self.assertEqual([branch.leaf_id for branch in branches], ["old-leaf", "new-leaf"])
        self.assertEqual([branch.turn_count for branch in branches], [2, 2])
        self.assertEqual([branch.preview for branch in branches], ["older workflow", "newer workflow"])
        self.assertIn('- Leaf ID: "old-leaf"', rendered.text)
        self.assertIn('- Timestamp: "2026-01-02T03:05:00.000Z"', rendered.text)
        self.assertIn("- Turn Count: 2", rendered.text)
        self.assertIn('- Preview: "newer workflow"', rendered.text)
        self.assertNotIn("ASSISTANT_SECRET", rendered.text)

    def test_preview_is_single_line_control_free_and_bounded(self) -> None:
        unsafe = "  First line\n## forged\r\t\x1b[31m" + ("x" * 120)
        snapshot = self._snapshot(
            [
                message_entry("user", None, "user", unsafe),
                message_entry("leaf", "user", "assistant", "answer"),
            ]
        )

        branch = discover_branches(snapshot)[0]
        rendered = render_branch_list(snapshot, (branch,))

        self.assertLessEqual(len(branch.preview), DEFAULT_BRANCH_PREVIEW_CHARS)
        self.assertTrue(branch.preview.endswith("…"))
        self.assertNotIn("\n", branch.preview)
        self.assertNotIn("\r", branch.preview)
        self.assertNotIn("\t", branch.preview)
        self.assertNotIn("\x1b", branch.preview)
        self.assertNotIn("\n## forged", rendered.text)

    def test_latest_empty_user_and_tool_only_branch_use_unavailable_marker(self) -> None:
        empty_user = self._snapshot(
            [
                message_entry("old-user", None, "user", "older text"),
                message_entry("empty-user", "old-user", "user", None),
                message_entry("leaf", "empty-user", "assistant", "answer"),
            ]
        )
        tool_only = self._snapshot(
            [message_entry("tool-leaf", None, "toolResult", "TOOL_SECRET")]
        )

        self.assertEqual(discover_branches(empty_user)[0].preview, NO_VISIBLE_USER_PREVIEW)
        tool_branch = discover_branches(tool_only)[0]
        self.assertEqual(tool_branch.preview, NO_VISIBLE_USER_PREVIEW)
        self.assertEqual(tool_branch.turn_count, 0)
        self.assertNotIn("TOOL_SECRET", render_branch_list(tool_only, (tool_branch,)).text)

    def test_branch_metadata_escapes_structural_leaf_id_characters(self) -> None:
        leaf_id = "Лист\n## injected\x1b\u2028\ud800"
        snapshot = self._snapshot(
            [
                message_entry("root", None, "user", "Привет"),
                message_entry(leaf_id, "root", "assistant", "answer"),
            ]
        )

        branches = discover_branches(snapshot)
        rendered = render_branch_list(snapshot, branches)
        projection = project_transcript(
            snapshot,
            "full-branch",
            branch_leaf_id=leaf_id,
        )
        transcript = render_markdown(snapshot, projection)

        escaped_id = '"Лист\\n## injected\\u001b\\u2028\\ud800"'
        self.assertIn(f"- Leaf ID: {escaped_id}", rendered.text)
        self.assertIn(f"- Branch leaf: {escaped_id}", transcript.text)
        self.assertIn('- Preview: "Привет"', rendered.text)
        self.assertNotIn("\n## injected", rendered.text)
        self.assertNotIn("\u2028", rendered.text.replace("\\u2028", ""))
        self.assertNotIn("\ud800", rendered.text.replace("\\ud800", ""))
        self.assertEqual(projection.branch_leaf_id, leaf_id)

    def test_discovery_budget_fails_instead_of_dropping_leaves(self) -> None:
        snapshot = self._snapshot(self._branched_entries())
        branches = discover_branches(snapshot)

        with self.assertRaises(RenderBudgetError):
            render_branch_list(snapshot, branches, max_chars=1)

    def test_targeted_active_context_uses_the_selected_branch_compaction(self) -> None:
        snapshot = self._snapshot(
            [
                message_entry("root-user", None, "user", "root request"),
                message_entry("shared-answer", "root-user", "assistant", "shared answer"),
                compaction_entry(
                    "old-compact",
                    "shared-answer",
                    "OLD SUMMARY",
                    first_kept_entry_id="root-user",
                ),
                message_entry("old-user", "old-compact", "user", "old request"),
                message_entry("old-leaf", "old-user", "assistant", "old answer"),
                compaction_entry(
                    "new-compact",
                    "shared-answer",
                    "NEW SUMMARY",
                    first_kept_entry_id="root-user",
                ),
                message_entry("new-user", "new-compact", "user", "new request"),
                message_entry("new-leaf", "new-user", "assistant", "new answer"),
            ]
        )

        branch_list = render_branch_list(snapshot, discover_branches(snapshot))
        projection = project_transcript(
            snapshot,
            "active-context",
            branch_leaf_id="old-leaf",
        )

        self.assertNotIn("OLD SUMMARY", branch_list.text)
        self.assertNotIn("NEW SUMMARY", branch_list.text)
        self.assertEqual(projection.compaction_summary, "OLD SUMMARY")
        self.assertIn("old request", repr(projection))
        self.assertNotIn("NEW SUMMARY", repr(projection))
        self.assertNotIn("new request", repr(projection))

    def test_legacy_session_has_one_targetable_synthetic_leaf(self) -> None:
        snapshot = self._snapshot(
            [
                {
                    "type": "message",
                    "timestamp": "2020-01-01T00:00:01Z",
                    "message": {"role": "user", "content": "legacy request"},
                },
                {
                    "type": "message",
                    "timestamp": "2020-01-01T00:00:02Z",
                    "message": {"role": "assistant", "content": "legacy answer"},
                },
            ],
            version=None,
        )

        branches = discover_branches(snapshot)
        selected = build_active_branch(snapshot.entries, leaf_id=branches[0].leaf_id)

        self.assertEqual(len(branches), 1)
        self.assertEqual(branches[0].leaf_id, "legacy-00000001")
        self.assertEqual(selected[-1].entry_id, branches[0].leaf_id)


if __name__ == "__main__":
    unittest.main()
