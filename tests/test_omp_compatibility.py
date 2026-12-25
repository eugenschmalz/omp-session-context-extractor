from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from omp_session_context import SessionFormatError, read_session_snapshot, resolve_session_file
from omp_session_context.storage import MAX_HEADER_BYTES, resolve_session_source
from omp_session_context import AmbiguousSessionError, SessionNotFoundError
from scripts.omp_session_context import main
from tests._support import SESSION_ID, compaction_entry, entry, message_entry, session_header, write_jsonl


class OmpCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / f'stamp_{SESSION_ID}.jsonl'

    def cli(self, *args: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main(['--session', SESSION_ID, '--sessions-root', str(self.root), *args])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_title_branch_modes_and_privacy(self) -> None:
        private = message_entry('answer', 'root', 'assistant', [
            {'type': 'text', 'text': 'visible answer'},
            {'type': 'thinking', 'thinking': 'THINKING_SECRET'},
            {'type': 'toolCall', 'arguments': {'secret': 'CALL_SECRET'}},
        ])
        custom = entry('custom', 'tool', entry_type='custom_message')
        custom['content'] = 'CUSTOM_SECRET'
        write_jsonl(self.path, [
            {'type': 'title', 'title': 'synthetic'}, session_header(),
            message_entry('root', None, 'user', 'visible request'), private,
            message_entry('tool', 'answer', 'toolResult', 'RESULT_SECRET'), custom,
            message_entry('older', 'custom', 'assistant', 'old branch'),
            message_entry('newer', 'custom', 'assistant', 'new branch'),
        ])
        for args in [('--metadata-only',), ('--list-branches',), ('--scope', 'recent'),
                     ('--scope', 'active-context'), ('--scope', 'full-branch'),
                     ('--branch', 'older', '--scope', 'recent')]:
            with self.subTest(args=args):
                status, output, errors = self.cli(*args)
                self.assertEqual((status, errors), (0, ''))
                self.assertIn('Warnings: 0', output)
                for secret in ('THINKING_SECRET', 'CALL_SECRET', 'RESULT_SECRET', 'CUSTOM_SECRET'):
                    self.assertNotIn(secret, output)
                if args == ('--list-branches',):
                    self.assertIn('older', output)
                    self.assertIn('newer', output)
                if args[0] == '--branch':
                    self.assertIn('old branch', output)
                    self.assertNotIn('new branch', output)
        self.assertNotIn('THINKING_SECRET', repr(read_session_snapshot(self.path)))

    def test_snapcompact_active_context(self) -> None:
        compact = compaction_entry('compact', 'kept', 'summary text', first_kept_entry_id='kept')
        compact.update(method='snapcompact', shortSummary='short summary')
        write_jsonl(self.path, [{'type': 'title'}, session_header(),
                                message_entry('old', None, 'user', 'old message'),
                                message_entry('kept', 'old', 'user', 'kept message'), compact,
                                message_entry('after', 'compact', 'assistant', 'after message')])
        status, output, errors = self.cli('--scope', 'active-context')
        self.assertEqual((status, errors), (0, ''))
        self.assertIn('summary text', output)
        self.assertIn('kept message', output)
        self.assertNotIn('old message', output)

    def test_source_resolution_shared_env_root(self) -> None:
        write_jsonl(self.path, [session_header()])
        with patch.dict(os.environ, {'OMP_SESSION_DIR': str(self.root),
                                     'PI_CODING_AGENT_SESSION_DIR': str(self.root)}):
            self.assertEqual(resolve_session_source(SESSION_ID), self.path)

    def test_source_resolution(self) -> None:
        omp, pi = self.root / 'omp', self.root / 'pi'
        omp.mkdir()
        pi.mkdir()
        omp_file, pi_file = omp / self.path.name, pi / self.path.name
        with patch.dict(os.environ, {'OMP_SESSION_DIR': str(omp), 'PI_CODING_AGENT_SESSION_DIR': str(pi)}):
            with self.assertRaises(SessionNotFoundError):
                resolve_session_source(SESSION_ID)
            write_jsonl(omp_file, [{'type': 'title'}, session_header()])
            self.assertEqual(resolve_session_source(SESSION_ID), omp_file)
            self.assertEqual(resolve_session_source(SESSION_ID, source='omp'), omp_file)
            write_jsonl(pi_file, [session_header()])
            with self.assertRaisesRegex(AmbiguousSessionError, '--source omp'):
                resolve_session_source(SESSION_ID)
            self.assertEqual(resolve_session_source(SESSION_ID, source='pi'), pi_file)
            omp_file.unlink()
            self.assertEqual(resolve_session_source(SESSION_ID), pi_file)

    def test_invalid_headers_fail_closed_in_both_paths(self) -> None:
        cases = [b'{"type":"unknown"}\n', b'{"type":"title"}\n',
                 b'{"type":"title"}\n{"type":"message"}\n',
                 b'{"type":"title","type":"session"}\n',
                 b'x' * (MAX_HEADER_BYTES + 1) + b'\n']
        for content in cases:
            with self.subTest(content=content[:40]):
                self.path.write_bytes(content)
                with self.assertRaises(SessionFormatError):
                    resolve_session_file(SESSION_ID, self.root)
                with self.assertRaises(SessionFormatError):
                    read_session_snapshot(self.path)


if __name__ == '__main__':
    unittest.main()
