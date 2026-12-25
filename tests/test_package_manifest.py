from pathlib import Path
import unittest


class RepositoryArtifactTests(unittest.TestCase):
    def test_companion_skill_exists(self) -> None:
        root = Path(__file__).resolve().parents[1]
        skill = root / 'skills' / 'omp-session-context-retrieval' / 'SKILL.md'
        self.assertTrue(skill.is_file())
        self.assertFalse(skill.is_symlink())

    def test_no_node_dependency_surface(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertFalse((root / 'node_modules').exists())
        self.assertFalse((root / 'package-lock.json').exists())
