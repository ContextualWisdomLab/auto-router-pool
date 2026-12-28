"""``python tests/<file>.py`` must run every test class in that file.

``unittest.main()`` builds its suite from the classes defined when it is called
and then exits, so a class written after the ``__main__`` guard is silently
skipped in a direct script run, and a module with no guard (or a guard that
never calls ``unittest.main()``) runs none of its classes. Every test module is
checked, so a new one cannot reintroduce the gap unnoticed.

Whether arbitrary code reaches the runner cannot be decided statically, so the
check does not try: a test module uses one canonical entrypoint, which every
module here already does, and any other spelling is reported --

    import unittest                  # top level, unaliased, never rebound
    ...
    if __name__ == "__main__":       # either operand order
        unittest.main()              # the guard's only statement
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


def _is_canonical_guard(node):
    """A main guard whose only statement is ``unittest.main(...)``."""
    if not (_is_main_guard(node) and not node.orelse and len(node.body) == 1):
        return False
    statement = node.body[0]
    call = statement.value if isinstance(statement, ast.Expr) else None
    func = call.func if isinstance(call, ast.Call) else None
    return (isinstance(func, ast.Attribute) and func.attr == "main"
            and isinstance(func.value, ast.Name) and func.value.id == "unittest")


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _postpones_annotations(tree):
    """Whether the module evaluates annotations at definition time.

    ``from __future__ import annotations`` stores every annotation unevaluated,
    so a walrus inside one binds nothing at module scope. Defaults, bases and
    keywords are still evaluated with or without it.
    """
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


def _module_scope(tree):
    """Nodes whose bindings land in the module namespace.

    A function, class or lambda body is its own scope, and so is a
    comprehension's loop target. What is evaluated where the definition stands
    -- the definition's name, decorators, default values, class bases,
    keywords, argument annotations and return annotation -- and a walrus inside
    a comprehension still bind at module scope. Under postponed annotations the
    annotation expressions are the exception: they are never executed, so a
    walrus there rebinds nothing.
    """
    postponed = _postpones_annotations(tree)
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, _SCOPES):
            pending.extend(getattr(node, "decorator_list", ()))
            if isinstance(node, ast.ClassDef):
                pending.extend([*node.bases, *node.keywords])
            else:
                pending.extend(node.args.defaults)
                pending.extend(d for d in node.args.kw_defaults if d is not None)
                if not postponed:
                    pending.extend(
                        arg.annotation for arg in (
                            *node.args.posonlyargs, *node.args.args,
                            *node.args.kwonlyargs, node.args.vararg, node.args.kwarg,
                        )
                        if arg is not None and arg.annotation is not None
                    )
                    returns = getattr(node, "returns", None)
                    if returns is not None:
                        pending.append(returns)
            continue
        if isinstance(node, ast.comprehension):
            pending.extend([node.iter, *node.ifs])
            continue
        pending.extend(ast.iter_child_nodes(node))


def _binds_unittest(node):
    """Whether ``node`` binds the module-scope name ``unittest`` to something else."""
    if isinstance(node, ast.Name):
        return node.id == "unittest" and not isinstance(node.ctx, ast.Load)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                         ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
        return node.name == "unittest"
    if isinstance(node, ast.MatchMapping):
        return node.rest == "unittest"
    if isinstance(node, ast.ImportFrom):
        return any((alias.asname or alias.name) == "unittest" for alias in node.names)
    if isinstance(node, ast.Import):
        # ``import unittest`` and ``import unittest.mock`` bind the module
        # itself; aliasing the name replaces it.
        return any((alias.asname or alias.name.split(".")[0]) == "unittest"
                   and alias.asname is not None
                   for alias in node.names)
    return False


def _unittest_is_the_module(tree):
    """``unittest`` is bound by a plain top-level import and nothing else rebinds it.

    A local name ``unittest`` (a function variable, a guard-local import inside
    a function) does not touch the module's binding and is allowed; ``global
    unittest`` anywhere is not, because it lets a function rebind it.
    """
    plain = any(
        isinstance(node, ast.Import)
        and any(alias.name.split(".")[0] == "unittest" and alias.asname is None
                for alias in node.names)
        for node in tree.body
    )
    if not plain:
        return False
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) and "unittest" in node.names
           for node in ast.walk(tree)):
        return False
    return not any(_binds_unittest(node) for node in _module_scope(tree))


def _test_classes(body):
    """Top-level ``TestCase`` subclasses, including subclasses of earlier ones."""
    names = {"TestCase", "IsolatedAsyncioTestCase"}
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

    With the canonical guard, that is every top-level statement after it.
    Without it, it is every test class: nothing the check can vouch for calls
    the runner.
    """
    tree = ast.parse(source)
    body = tree.body
    guards = [index for index, node in enumerate(body) if _is_canonical_guard(node)]
    if not guards or not _unittest_is_the_module(tree):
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

    def test_a_test_module_without_the_canonical_guard_is_reported(self):
        classes = (
            "import unittest\n"
            "from unittest import TestCase\n"
            "class Helper:\n    pass\n"
            "class A(unittest.TestCase):\n    pass\n"
            "class B(TestCase):\n    pass\n"
            "class C(A):\n    pass\n"
        )
        guard = "if __name__ == '__main__':\n"
        self.assertEqual(skipped_by_direct_run(classes + guard + "    unittest.main()\n"), [])
        self.assertEqual(skipped_by_direct_run(classes + guard + "    unittest.main(verbosity=2)\n"), [])
        self.assertEqual(skipped_by_direct_run("class Helper:\n    pass\ndef test_x():\n    pass\n"), [])
        for tail in (
            "",                                                      # no guard
            guard + "    pass\n",                                   # idle
            "if __name__ != '__main__':\n    unittest.main()\n",    # inverted
            guard + "    def run():\n        unittest.main()\n",    # never called
            guard + "    run = lambda: unittest.main()\n",
            guard + "    if False:\n        unittest.main()\n",     # disabled
            guard + "    if True:\n        unittest.main()\n",      # not canonical
            guard + "    if __name__ != '__main__':\n        unittest.main()\n",
            guard + "    main()\n",                                 # unrelated
            guard + "    from unittest import main\n    main()\n",  # local import
            guard + "    unittest.main()\nelse:\n    pass\n",
        ):
            with self.subTest(tail=tail):
                self.assertEqual(skipped_by_direct_run(classes + tail), [5, 7, 9])

    def test_unguarded_async_cases_and_their_subclasses_are_reported(self):
        source = (
            "import unittest\n"
            "from unittest import IsolatedAsyncioTestCase\n"
            "class A(unittest.IsolatedAsyncioTestCase): pass\n"
            "class B(IsolatedAsyncioTestCase): pass\n"
            "class C(A): pass\n"
        )
        self.assertEqual(skipped_by_direct_run(source), [3, 4, 5])
        self.assertEqual(skipped_by_direct_run(
            source + "if __name__ == '__main__': unittest.main()\n"
        ), [])

    def test_another_spelling_or_a_rebound_unittest_is_reported(self):
        test = "class A(TestCase):\n    pass\n"
        guard = "if __name__ == '__main__':\n    unittest.main()\n"
        accepted = "import unittest.mock\nfrom unittest import TestCase\n"
        self.assertEqual(skipped_by_direct_run(accepted + test + guard), [])
        for head in (
            "from unittest import TestCase, main\n",
            "import unittest as ut\nfrom unittest import TestCase\n",
            "import unittest\nfrom unittest import TestCase\nunittest = object()\n",
            "import unittest\nfrom unittest import TestCase\nfrom app import runner as unittest\n",
            "import unittest\nfrom unittest import TestCase\ndef unittest():\n    pass\n",
            "import unittest\nfrom unittest import TestCase\nfor unittest in ():\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "try:\n    pass\nexcept Exception as unittest:\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "match 1:\n    case unittest:\n        pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "match [1]:\n    case [*unittest]:\n        pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def rebind():\n    global unittest\n    unittest = None\n",
            "import unittest\nfrom unittest import TestCase\n[(unittest := 1) for _ in ()]\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(x=(unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(*, x=(unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\ng = lambda x=(unittest := 1): x\n",
            "import unittest\nfrom unittest import TestCase\n"
            "class B((unittest := object)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "class B(metaclass=(unittest := type)):\n    pass\n",
        ):
            with self.subTest(head=head):
                lines = skipped_by_direct_run(head + test + guard)
                self.assertEqual(len(lines), 1, lines)

    def test_a_walrus_in_an_annotation_is_reported(self):
        # Python 3.10-3.13 evaluate argument and return annotations at
        # definition time in module scope; 3.14 rejects them as a SyntaxError,
        # so a head its own interpreter cannot compile proves nothing here.
        test = "class A(TestCase):\n    pass\n"
        guard = "if __name__ == '__main__':\n    unittest.main()\n"
        for head in (
            "import unittest\nfrom unittest import TestCase\n"
            "def f(x: (unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(*args: (unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(*, x: (unittest := 1) = None):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(x: int, /, *, kw_only: (unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f(**kwargs: (unittest := 1)):\n    pass\n",
            "import unittest\nfrom unittest import TestCase\n"
            "def f() -> (unittest := 1):\n    pass\n",
        ):
            with self.subTest(head=head):
                try:
                    compile(head, "<head>", "exec")
                except SyntaxError:
                    self.skipTest("annotation walrus is a SyntaxError on this Python")
                lines = skipped_by_direct_run(head + test + guard)
                self.assertEqual(len(lines), 1, lines)

    def test_postponed_annotation_walrus_is_not_a_rebinding(self):
        # With ``from __future__ import annotations`` the annotation expression
        # is stored unevaluated, so its walrus never rebinds the module.
        # CPython 3.10-3.13 reject a source-level walrus in a postponed
        # annotation outright, so the node is spliced into the tree here; the
        # grammar that accepts it still must not see a module binding.
        module = ast.parse(
            "from __future__ import annotations\n"
            "import unittest\nfrom unittest import TestCase\n"
            "class A(TestCase):\n    pass\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
        )
        definition = ast.parse(
            "def f(x: (unittest := 1)) -> (unittest := 2):\n    pass\n"
        ).body[0]
        module.body.insert(2, definition)
        self.assertTrue(_unittest_is_the_module(module))
        self.assertEqual(skipped_by_direct_run(ast.unparse(module)), [])
        # The same annotation walrus without the future import is evaluated at
        # definition time and keeps being reported as a rebinding.
        eager = ast.parse(
            "import unittest\nfrom unittest import TestCase\n"
            "class A(TestCase):\n    pass\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
        )
        eager.body.insert(2, ast.parse(ast.unparse(definition)).body[0])
        source = ast.unparse(eager)
        class_line = next(
            node.lineno for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == "A"
        )
        self.assertFalse(_unittest_is_the_module(eager))
        self.assertEqual(skipped_by_direct_run(source), [class_line])

    def test_a_local_unittest_name_is_not_a_rebinding(self):
        head = (
            "import unittest\nfrom unittest import TestCase\n"
            "def helper():\n    unittest = object()\n"
            "    from app import runner as unittest\n"
            "    try:\n        pass\n    except Exception as unittest:\n        pass\n"
            "    return unittest\n"
            "class Holder:\n    unittest = None\n"
            "names = [unittest for unittest in ()]\n"
            "class A(TestCase):\n    pass\n"
        )
        guard = "if __name__ == '__main__':\n    unittest.main()\n"
        self.assertEqual(skipped_by_direct_run(head + guard), [])
        self.assertEqual(skipped_by_direct_run("import unittest.mock\n" + head + guard), [])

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
