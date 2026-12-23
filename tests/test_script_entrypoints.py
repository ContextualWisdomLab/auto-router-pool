"""``python tests/<file>.py`` must run every test class in that file.

``unittest.main()`` builds its suite from the classes defined when it is called
and then exits, so a class written after the ``__main__`` guard is silently
skipped in a direct script run. Every test module is checked, so a new one
cannot reintroduce the gap unnoticed.
"""
import ast
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _is_main_guard(node):
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def late_statements(source):
    """Line numbers of the top-level statements that follow a ``__main__`` guard."""
    body = ast.parse(source).body
    guards = [index for index, node in enumerate(body) if _is_main_guard(node)]
    if not guards:
        return []
    return [node.lineno for node in body[guards[0] + 1:]]


class MainGuardIsLastTest(unittest.TestCase):
    def test_every_test_module_ends_with_its_main_guard(self):
        modules = sorted(TESTS.glob("test_*.py"))
        self.assertIn(Path(__file__).resolve(), modules)
        for path in modules:
            with self.subTest(module=path.name):
                self.assertEqual(late_statements(path.read_text()), [])

    def test_a_class_after_the_guard_is_reported(self):
        source = (
            "import unittest\n"
            "class Early(unittest.TestCase):\n    pass\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
            "class Late(unittest.TestCase):\n    pass\n"
        )
        self.assertEqual(late_statements(source), [6])
        self.assertEqual(late_statements(source.split("class Late")[0]), [])
        self.assertEqual(late_statements("import unittest\n"), [])


if __name__ == "__main__":
    unittest.main()
