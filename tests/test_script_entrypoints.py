"""``python tests/<file>.py`` must run every test class in that file.

``unittest.main()`` builds its suite from the classes defined when it is called
and then exits, so a class written after the ``__main__`` guard is silently
skipped in a direct script run, and a module with no guard (or a guard that
never calls ``unittest.main()``) runs none of its classes. Every test module is
checked, so a new one cannot reintroduce the gap unnoticed.
"""
import ast
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def _is_main_guard(node):
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _runs_unittest_main(guard):
    """Whether the guard calls ``unittest.main()`` (or a bare ``main()``)."""
    for node in ast.walk(guard):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "main":
                return True
            if (isinstance(func, ast.Attribute) and func.attr == "main"
                    and isinstance(func.value, ast.Name) and func.value.id == "unittest"):
                return True
    return False


def _test_classes(body):
    """Top-level ``TestCase`` subclasses, including subclasses of earlier ones."""
    names = {"TestCase"}
    lines = []
    for node in body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases = {base.id if isinstance(base, ast.Name) else getattr(base, "attr", None)
                 for base in node.bases}
        if bases & names:
            names.add(node.name)
            lines.append(node.lineno)
    return lines


def skipped_by_direct_run(source):
    """Line numbers a direct ``python tests/<file>.py`` run never executes.

    With a running ``__main__`` guard, that is every top-level statement after
    it. Without one, it is every test class, since nothing calls the runner.
    """
    body = ast.parse(source).body
    guards = [index for index, node in enumerate(body)
              if _is_main_guard(node) and _runs_unittest_main(node)]
    if not guards:
        return _test_classes(body)
    return [node.lineno for node in body[guards[0] + 1:]]


class MainGuardIsLastTest(unittest.TestCase):
    def test_every_test_module_ends_with_its_main_guard(self):
        modules = sorted(TESTS.glob("test_*.py"))
        self.assertIn(Path(__file__).resolve(), modules)
        for path in modules:
            with self.subTest(module=path.name):
                self.assertEqual(skipped_by_direct_run(path.read_text()), [])

    def test_a_class_after_the_guard_is_reported(self):
        source = (
            "import unittest\n"
            "class Early(unittest.TestCase):\n    pass\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
            "class Late(unittest.TestCase):\n    pass\n"
        )
        self.assertEqual(skipped_by_direct_run(source), [6])
        self.assertEqual(skipped_by_direct_run(source.split("class Late")[0]), [])
        self.assertEqual(skipped_by_direct_run("import unittest\n"), [])

    def test_a_test_module_without_a_running_guard_is_reported(self):
        classes = (
            "import unittest\n"
            "from unittest import TestCase\n"
            "class Helper:\n    pass\n"
            "class A(unittest.TestCase):\n    pass\n"
            "class B(TestCase):\n    pass\n"
            "class C(A):\n    pass\n"
        )
        self.assertEqual(skipped_by_direct_run(classes), [5, 7, 9])
        idle = classes + "if __name__ == '__main__':\n    pass\n"
        self.assertEqual(skipped_by_direct_run(idle), [5, 7, 9])
        inverted = classes + "if __name__ != '__main__':\n    unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(inverted), [5, 7, 9])
        self.assertEqual(skipped_by_direct_run(classes + "if __name__ == '__main__':\n    unittest.main()\n"), [])
        self.assertEqual(skipped_by_direct_run("class Helper:\n    pass\ndef test_x():\n    pass\n"), [])


if __name__ == "__main__":
    unittest.main()
