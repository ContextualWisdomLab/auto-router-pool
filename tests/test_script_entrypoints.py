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


def _is_name(node):
    return isinstance(node, ast.Name) and node.id == "__name__"


def _is_main(node):
    return isinstance(node, ast.Constant) and node.value == "__main__"


def _is_main_guard(node):
    """``if __name__ == "__main__"`` in either operand order."""
    test = getattr(node, "test", None)
    if not (isinstance(node, ast.If) and isinstance(test, ast.Compare)
            and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return False
    left, right = test.left, test.comparators[0]
    return (_is_name(left) and _is_main(right)) or (_is_main(left) and _is_name(right))


def _is_runner(call):
    """``unittest.main(...)``: an unrelated ``main()`` runs no test."""
    func = call.func
    return (isinstance(func, ast.Attribute) and func.attr == "main"
            and isinstance(func.value, ast.Name) and func.value.id == "unittest")


def _runs_unittest_main(guard):
    """Whether the guard body itself calls ``unittest.main()``.

    A call inside a function, lambda or class defined in the guard runs only if
    something else calls that definition, and one in a branch a constant test
    disables never runs, so neither is counted.
    """
    pending = list(guard.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            pending.extend(node.body if node.test.value else node.orelse)
            continue
        if isinstance(node, ast.Call) and _is_runner(node):
            return True
        pending.extend(ast.iter_child_nodes(node))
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
        uncalled = classes + "if __name__ == '__main__':\n    def run():\n        unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(uncalled), [5, 7, 9])
        for body in ("    if False:\n        unittest.main()\n",
                     "    if 0:\n        unittest.main()\n    else:\n        pass\n",
                     "    main()\n"):
            disabled = classes + "if __name__ == '__main__':\n" + body
            self.assertEqual(skipped_by_direct_run(disabled), [5, 7, 9], body)
        enabled = classes + "if __name__ == '__main__':\n    if True:\n        unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(enabled), [])
        deferred = classes + "if __name__ == '__main__':\n    run = lambda: unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(deferred), [5, 7, 9])

    def test_a_reversed_main_guard_is_recognised(self):
        source = (
            "import unittest\n"
            "class A(unittest.TestCase):\n    pass\n"
            "if '__main__' == __name__:\n    unittest.main()\n"
        )
        self.assertEqual(skipped_by_direct_run(source), [])
        self.assertEqual(skipped_by_direct_run(source + "class Late(unittest.TestCase):\n    pass\n"), [6])


if __name__ == "__main__":
    unittest.main()
