"""``python tests/<file>.py`` must run every test class in that file.

``unittest.main()`` builds its suite from the classes defined when it is called
and then exits, so a class written after the ``__main__`` guard is silently
skipped in a direct script run.
"""
import ast
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
GUARDED = ("test_extra_catalogs.py", "test_contract_consistency.py")


def _is_main_guard(node):
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


class MainGuardIsLastTest(unittest.TestCase):
    def test_no_definition_follows_the_main_guard(self):
        for name in GUARDED:
            with self.subTest(module=name):
                body = ast.parse((TESTS / name).read_text()).body
                guards = [i for i, node in enumerate(body) if _is_main_guard(node)]
                self.assertEqual(guards, [len(body) - 1])


if __name__ == "__main__":
    unittest.main()
