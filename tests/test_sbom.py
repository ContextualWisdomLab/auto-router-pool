import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auto_router_pool import sbom


class TomlBackportTest(unittest.TestCase):
    def test_python_310_installs_the_toml_reader_sbom_imports(self):
        # sbom falls back to ``tomli`` where ``tomllib`` is missing (< 3.11),
        # and requires-python admits 3.10, so the backport must be declared.
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        project = sbom.tomllib.loads(pyproject.read_text())["project"]
        self.assertEqual(project["requires-python"], ">=3.10")
        backport = [
            item for item in project["dependencies"]
            if item.replace(" ", "").startswith("tomli")
        ]
        self.assertEqual(len(backport), 1)
        self.assertIn("python_version<'3.11'", backport[0].replace(" ", ""))


class ComponentTest(unittest.TestCase):
    def test_a_component_carries_a_purl_and_its_hashes(self):
        entry = sbom.Component("scipy", "1.18.1", "BSD-3-Clause", ["ab" * 32]).as_dict()
        self.assertEqual(entry["purl"], "pkg:pypi/scipy@1.18.1")
        self.assertEqual(entry["hashes"], [{"alg": "SHA-256", "content": "ab" * 32}])
        self.assertEqual(entry["licenses"], [{"license": {"id": "BSD-3-Clause"}}])

    def test_a_component_without_a_licence_omits_the_field(self):
        self.assertNotIn("licenses", sbom.Component("x", "1").as_dict())


class LockHashTest(unittest.TestCase):
    def test_hashes_are_read_from_the_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "uv.lock"
            lock.write_text(
                '[[package]]\nname = "scipy"\nversion = "1.18.1"\n'
                'wheels = [{ url = "u", hash = "sha256:' + "ab" * 32 + '" }]\n'
            )
            self.assertEqual(sbom.lock_hashes(lock), {"scipy": ["ab" * 32]})


class BuildTest(unittest.TestCase):
    def build(self, parts, pins=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "auto-router-pool"\nversion = "0.2.0"\n'
            )
            if pins is not None:
                (root / "uv.lock").write_text(pins)
            return sbom.build(root, [sbom.Component(p.name, p.version) for p in parts])

    def test_the_document_is_cyclonedx_and_stable(self):
        parts = [sbom.Component("scipy", "1.18.1"), sbom.Component("numpy", "2.5.5")]
        first = self.build(parts)
        second = self.build(parts)
        self.assertEqual(first["bomFormat"], "CycloneDX")
        self.assertEqual(first["specVersion"], "1.5")
        self.assertEqual(first["serialNumber"], second["serialNumber"])
        self.assertEqual([c["name"] for c in first["components"]], ["scipy", "numpy"])

    def test_a_package_outside_the_lock_fails_the_gate(self):
        bom = self.build([sbom.Component("scipy", "1.18.1")], pins="")
        self.assertEqual(sbom.check(bom), ["scipy@1.18.1 is not pinned in uv.lock"])

    def test_the_project_itself_is_not_a_pin_problem(self):
        bom = self.build([sbom.Component("auto-router-pool", "0.2.0")], pins="")
        self.assertEqual(sbom.check(bom), [])

    def test_a_pinned_package_passes_the_gate(self):
        pins = ('[[package]]\nname = "scipy"\nversion = "1.18.1"\n'
                'wheels = [{ url = "u", hash = "sha256:' + "cd" * 32 + '" }]\n')
        bom = self.build([sbom.Component("scipy", "1.18.1")], pins=pins)
        self.assertEqual(sbom.check(bom), [])
        self.assertEqual(len(bom["components"][0]["hashes"]), 1)


class MainTest(unittest.TestCase):
    def run_check(self, problems):
        bom = {"components": [], "metadata": {"component": {"name": "x"}}}
        with mock.patch.object(sbom, "build", return_value=bom), \
                mock.patch.object(sbom, "check", return_value=problems), \
                mock.patch("sys.stdout"):
            return sbom.main(["--check"])

    def test_a_clean_inventory_exits_zero(self):
        self.assertEqual(self.run_check([]), 0)

    def test_an_unpinned_package_fails_the_gate(self):
        self.assertEqual(self.run_check(["scipy is not pinned"]), 1)


if __name__ == "__main__":
    unittest.main()
