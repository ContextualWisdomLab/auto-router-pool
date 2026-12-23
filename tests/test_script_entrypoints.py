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


def _main_test(test):
    """``True`` for ``__name__ == "__main__"``, ``False`` for ``!=``, else ``None``.

    Either operand order; inside a running guard this is the value the test has.
    """
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Eq, ast.NotEq))):
        return None
    left, right = test.left, test.comparators[0]
    if not ((_is_name(left) and _is_main(right)) or (_is_main(left) and _is_name(right))):
        return None
    return isinstance(test.ops[0], ast.Eq)


def _is_main_guard(node):
    """``if __name__ == "__main__"`` in either operand order."""
    return isinstance(node, ast.If) and _main_test(node.test) is True


def _runner_names(body):
    """How this module spells ``unittest.main``: module aliases and direct imports."""
    modules, functions = set(), set()
    for node in body:
        if isinstance(node, ast.Import):
            modules |= {alias.asname or alias.name for alias in node.names
                        if alias.name == "unittest"}
        elif isinstance(node, ast.ImportFrom) and node.module == "unittest" and not node.level:
            functions |= {alias.asname or alias.name for alias in node.names
                          if alias.name == "main"}
    return modules, functions


def _is_runner(call, names=({"unittest"}, set())):
    """A call of ``unittest.main`` under any name this module imported it by.

    An unrelated ``main()`` runs no test.
    """
    modules, functions = names
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in functions
    return (isinstance(func, ast.Attribute) and func.attr == "main"
            and isinstance(func.value, ast.Name) and func.value.id in modules)


def _runs_unittest_main(guard, names=({"unittest"}, set())):
    """Whether the guard body itself calls ``unittest.main()``.

    A call inside a function, lambda or class defined in the guard runs only if
    something else calls that definition, and one in a branch a constant test
    or a nested ``__name__`` test disables never runs, so neither is counted.
    """
    pending = list(guard.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, ast.If):
            known = (bool(node.test.value) if isinstance(node.test, ast.Constant)
                     else _main_test(node.test))
            if known is not None:
                pending.extend(node.body if known else node.orelse)
                continue
        if isinstance(node, ast.Call) and _is_runner(node, names):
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
    names = _runner_names(body)
    guards = [index for index, node in enumerate(body)
              if _is_main_guard(node) and _runs_unittest_main(node, names)]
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

    def test_every_spelling_of_unittest_main_is_a_runner(self):
        test = "class A(TestCase):\n    pass\n"
        for imports, call in (
            ("from unittest import TestCase, main\n", "main()"),
            ("from unittest import TestCase, main as run_tests\n", "run_tests()"),
            ("import unittest as ut\nfrom unittest import TestCase\n", "ut.main()"),
        ):
            with self.subTest(call=call):
                source = imports + test + "if __name__ == '__main__':\n    " + call + "\n"
                self.assertEqual(skipped_by_direct_run(source), [])
        # ``main`` imported from elsewhere is not the test runner.
        other = "from app import main\nfrom unittest import TestCase\n" + test
        self.assertEqual(
            skipped_by_direct_run(other + "if __name__ == '__main__':\n    main()\n"), [3])

    def test_a_nested_name_test_inside_the_guard_is_evaluated(self):
        head = ("import unittest\nclass A(unittest.TestCase):\n    pass\n"
                "if __name__ == '__main__':\n")
        disabled = head + "    if __name__ != '__main__':\n        unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(disabled), [2])
        enabled = head + "    if '__main__' == __name__:\n        unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(enabled), [])
        otherwise = head + ("    if __name__ != '__main__':\n        pass\n"
                            "    else:\n        unittest.main()\n")
        self.assertEqual(skipped_by_direct_run(otherwise), [])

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
