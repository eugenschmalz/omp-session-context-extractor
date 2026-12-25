from __future__ import annotations

import unittest

from benchmarks.benchmark_synthetic import run_benchmark


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_small_fixture_exercises_pipeline_without_retaining_tool_payload(self) -> None:
        target_bytes = 256 * 1024

        result = run_benchmark(target_bytes=target_bytes, payload_bytes=8 * 1024)

        self.assertGreaterEqual(result.file_bytes, target_bytes)
        self.assertGreater(result.entries, 2)
        self.assertGreaterEqual(result.elapsed_seconds, 0.0)
        self.assertGreater(result.peak_mib, 0.0)
        self.assertLessEqual(result.rendered_chars, 30_000)
        self.assertFalse(result.excluded_payload_retained)

    def test_rejects_invalid_fixture_sizes(self) -> None:
        invalid_calls = (
            lambda: run_benchmark(target_bytes=0),
            lambda: run_benchmark(target_bytes=True),
            lambda: run_benchmark(payload_bytes=0),
            lambda: run_benchmark(payload_bytes=True),
        )
        for call in invalid_calls:
            with self.subTest(call=call):
                with self.assertRaises(ValueError):
                    call()


if __name__ == "__main__":
    unittest.main()
