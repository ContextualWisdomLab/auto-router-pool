"""Client catalogue sync, ported from the loose script's embedded self-test.

The script this replaces carried its only test inside itself, run by hand.
These are the same assertions, plus the refusals that keep a bad catalogue
from reaching a client configuration: an empty model list, a non-loopback
endpoint, and a symlinked configuration file.
"""
import json
import sys
import tempfile
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
import unittest
from pathlib import Path

from auto_router_pool import client_catalog as cc

ORIGIN = "http://127.0.0.1:4000"
TEMPLATE = {
    "slug": "gpt-6.1-sol", "context_window": 1000000, "max_tokens": 128000,
    "base_instructions": "verified", "cost": 99,
    "supported_reasoning_levels": [{"effort": "high"}],
}

FAKE_EDITOR = """
import json, sys
payload = json.load(sys.stdin)
text = payload["text"]
comment = ""
lines = [line for line in text.splitlines() if not line.strip().startswith("//")]
if len(lines) != len(text.splitlines()):
    comment = "// keep comment\\n"
data = json.loads("\\n".join(lines))
for update in payload["updates"]:
    node = data
    for part in update["path"][:-1]:
        node = node.setdefault(part, {})
    if "value" in update:
        node[update["path"][-1]] = update["value"]
    else:
        node.pop(update["path"][-1], None)
sys.stdout.write(comment + json.dumps(data, indent=2) + "\\n")
"""


def models():
    info = {"data": [{"id": "auto"}, {"id": "new"},
                     {"id": "image", "mode": "image_generation"}]}
    return cc.metadata_models(info, {}, routers={"auto"})


class MetadataModelsTest(unittest.TestCase):
    def test_auto_limits_are_the_guaranteed_minimum(self):
        found = models()
        self.assertEqual(set(found), {"auto", "new"})
        self.assertIsNone(found["new"]["context"])
        self.assertEqual(found["auto"]["context"], 500000)
        self.assertEqual(found["auto"]["output"], 128000)
        self.assertIsNone(found["auto"]["input_price"])
        self.assertNotIn("API", cc.description("auto", found["auto"]))

    def test_router_handling_follows_registry_evidence_not_the_name(self):
        found = cc.metadata_models(
            {"data": [{"id": "auto"}, {"id": "renamed-router"}]}, {},
            routers={"renamed-router"})
        self.assertIsNone(found["auto"]["context"])
        self.assertEqual(found["renamed-router"]["context"], 500000)
        self.assertEqual(found["renamed-router"]["output"], 128000)

    def test_empty_catalogue_fails_closed(self):
        with self.assertRaises(ValueError):
            cc.metadata_models({"data": []}, {})

    def test_declared_limits_beat_metadata_and_prices_join(self):
        verified = cc.metadata_models(
            {"data": [{"id": "x", "max_input_tokens": 99, "max_output_tokens": 8}]},
            {"x": {"context": 1000, "pricing_key": "verified/x"}},
            {"verified/x": {"input_cost_per_token": 0.000002}},
        )
        self.assertEqual(verified["x"]["context"], 99)
        self.assertEqual(verified["x"]["input_price"], 0.000002)

    def test_non_loopback_endpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "client-endpoint.json").write_text(
                json.dumps({"origin": "https://example.com"}))
            with self.assertRaises(ValueError):
                cc.load_origin(base)
            (base / "client-endpoint.json").write_text(
                json.dumps({"origin": ORIGIN}))
            self.assertEqual(cc.load_origin(base), ORIGIN)


class RetainedNamesTest(unittest.TestCase):
    def test_two_observation_grace_then_retired(self):
        state = {"owned": ["old"], "misses": {}}
        for count in range(1, 4):
            keep, misses = cc.retained_names(state, {"new"})
            self.assertEqual("old" in keep, count < 3)
            state = {"owned": ["old"], "misses": misses}


class CodexCatalogTest(unittest.TestCase):
    def test_unknown_model_inherits_no_limits_or_prices(self):
        catalog = cc.codex_catalog(models(), {"models": [dict(TEMPLATE)]})
        unknown = next(row for row in catalog["models"] if row["slug"] == "new")
        self.assertNotIn("context_window", unknown)
        self.assertNotIn("cost", unknown)
        self.assertEqual(unknown["base_instructions"], "verified")
        auto = next(row for row in catalog["models"] if row["slug"] == "auto")
        self.assertEqual(auto["max_tokens"], 128000)
        self.assertEqual(auto["context_window"], 500000)

    def test_missing_template_fails_closed(self):
        with self.assertRaises(ValueError):
            cc.codex_catalog(models(), {"models": []})


class ValidatedLevelsTest(unittest.TestCase):
    def catalog_row(self, name, info, existing_levels):
        models = {name: {"name": name, "context": None, "output": None,
                         "reasoning": True, "input_price": None,
                         "output_price": None, "description": "", **info}}
        existing = {"models": [dict(TEMPLATE),
                               {"slug": name, "supported_reasoning_levels": existing_levels,
                                "default_reasoning_level": "low"}]}
        catalog = cc.codex_catalog(models, existing)
        return next(row for row in catalog["models"] if row["slug"] == name)

    def test_unsupported_none_and_low_are_excluded_for_sonnet_ladder(self):
        levels = [{"effort": effort} for effort in
                  ("none", "low", "medium", "high", "xhigh", "max", "ultra")]
        row = self.catalog_row(
            "claude-sonnet-5-6",
            {"efforts": ["minimal", "low", "medium", "high", "xhigh", "max"],
             "default_effort": "medium"},
            levels)
        efforts = [level["effort"] for level in row["supported_reasoning_levels"]]
        self.assertEqual(
            efforts, ["minimal", "low", "medium", "high", "xhigh", "max", "ultra"])
        self.assertNotIn("none", efforts)

    def test_none_that_is_the_default_is_labelled_default(self):
        row = self.catalog_row(
            "mistral",
            {"efforts": ["none", "high"], "default_effort": "none"},
            [{"effort": "low"}, {"effort": "high"}])
        levels = {level["effort"]: level for level in row["supported_reasoning_levels"]}
        self.assertEqual(sorted(levels), ["high", "none"])
        self.assertIn("Default", levels["none"]["description"])
        self.assertEqual(row["default_reasoning_level"], "none")

    def test_unknown_support_never_publishes_none(self):
        row = self.catalog_row(
            "mystery", {"efforts": None, "default_effort": None},
            [{"effort": "none"}, {"effort": "low"}])
        efforts = [level["effort"] for level in row["supported_reasoning_levels"]]
        self.assertEqual(efforts, ["low"])
        self.assertEqual(row["default_reasoning_level"], "low")

    def test_deployment_efforts_intersect_every_deployment(self):
        rows = [
            {"model_name": "sonnet", "model_info": {
                "blocked": True, "supports_reasoning": True,
                "reasoning_effort_levels": ["minimal", "low", "medium", "high"],
                "default_reasoning_effort": "medium"}},
            {"model_name": "sonnet", "model_info": {
                "supports_reasoning": True, "default_reasoning_effort": "medium"}},
            {"model_name": "bare", "model_info": {"supports_reasoning": True}},
        ]
        found = cc.deployment_efforts(rows)
        self.assertEqual(found["sonnet"], (["minimal", "low", "medium", "high"], "medium"))
        self.assertEqual(found["bare"], (None, None))


class PlanSyncTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.home = Path(self.directory.name)
        self.base = self.home / ".config/agent-gateway"
        self.base.mkdir(parents=True)
        (self.base / "client-codex-model-catalog.json").write_text(
            cc.dump({"models": [dict(TEMPLATE)]}))
        for folder in (".claude", ".codex", ".grok", ".config/opencode"):
            (self.home / folder).mkdir(parents=True, exist_ok=True)
        (self.home / ".claude/settings.json").write_text(cc.dump({
            "model": "chosen", "env": {"TOKEN": "keep"},
            "modelPicker": {"options": [{"model": "custom", "label": "keep"}],
                            "replaceBuiltInOptions": False}}))
        (self.home / ".codex/config.toml").write_text(
            'model = "chosen"\nmodel_provider = "litellm"\n\n[helpers]\na = "untouched"\n')
        alias = self.home / "Library/Application Support/orca/codex-duplicate/home/config.toml"
        alias.parent.mkdir(parents=True)
        alias.symlink_to(self.home / ".codex/config.toml")
        (self.home / ".grok/config.toml").write_text(
            '[models]\ndefault = "custom"\n\n[model."litellm/new"]\n'
            'model = "new"\nname = "old label"\napi_key = "keep"\n')
        (self.home / ".config/opencode/opencode.jsonc").write_text(
            '// keep comment\n{"model":"custom", "provider":{"litellm":'
            '{"options":{"apiKey":"keep"},"models":{"custom":{"name":"keep"}}}}}\n')
        self.editor = self.base / "edit-jsonc.py"
        self.editor.write_text(FAKE_EDITOR)

    def plan(self, found, state):
        desired, _ = cc.plan_sync(self.home, self.base, found, "test-only-key",
                                  state, self.editor, ORIGIN, sys.executable)
        return desired

    def test_sync_preserves_choices_and_credentials(self):
        found = models()
        plan = self.plan(found, {})
        codex_configs = [path for path, _ in plan
                         if path.name == "config.toml" and ".grok" not in str(path)]
        self.assertEqual(len(codex_configs), 1, "symlinked duplicate counted once")
        before = (self.home / ".claude/settings.json").read_text()
        self.assertTrue(cc.apply_plan(self.home, self.base, plan, True))
        self.assertEqual((self.home / ".claude/settings.json").read_text(), before,
                         "preview writes nothing")
        cc.apply_plan(self.home, self.base, plan, False)
        settings = json.loads((self.home / ".claude/settings.json").read_text())
        self.assertEqual(settings["model"], "chosen")
        self.assertEqual(settings["env"]["TOKEN"], "keep")
        self.assertEqual(settings["modelPicker"]["options"][0]["model"], "custom")
        grok = tomllib.loads((self.home / ".grok/config.toml").read_text())
        self.assertEqual(grok["models"]["default"], "custom")
        self.assertEqual(grok["model"]["litellm/new"]["api_key"], "keep")
        opencode = (self.home / ".config/opencode/opencode.jsonc").read_text()
        self.assertIn("// keep comment", opencode)
        self.assertIn('"keep"', opencode)
        state = json.loads((self.base / "client-catalog-sync-state.json").read_text())
        repeat = cc.apply_plan(self.home, self.base, self.plan(found, state), True)
        self.assertEqual(repeat, [], "second sync is a no-op")

    def test_retired_auto_leaves_after_grace(self):
        found = models()
        cc.apply_plan(self.home, self.base, self.plan(found, {}), False)
        remaining = {"new": found["new"]}
        for observation in range(1, 4):
            state = json.loads(
                (self.base / "client-catalog-sync-state.json").read_text())
            cc.apply_plan(self.home, self.base, self.plan(remaining, state), False)
            settings = json.loads((self.home / ".claude/settings.json").read_text())
            offered = any(row["model"] == "auto"
                          for row in settings["modelPicker"]["options"])
            self.assertEqual(offered, observation < 3)
            grok = tomllib.loads((self.home / ".grok/config.toml").read_text())
            self.assertEqual("litellm/auto" in grok["model"], observation < 3)
        self.assertIn('"custom"',
                      (self.home / ".config/opencode/opencode.jsonc").read_text())

    def test_symlinked_configuration_is_refused(self):
        target = self.home / "elsewhere.json"
        target.write_text("{}\n")
        link = self.home / ".claude/settings.json"
        link.unlink()
        link.symlink_to(target)
        with self.assertRaises(ValueError):
            cc.apply_plan(self.home, self.base, [(link, '{"x": 1}\n')], False)
        self.assertEqual(target.read_text(), "{}\n")


class ReviewFindingsTest(unittest.TestCase):
    def test_grok_stale_context_window_is_cleared(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            base = home / ".config/agent-gateway"
            base.mkdir(parents=True)
            (base / "client-codex-model-catalog.json").write_text(
                cc.dump({"models": [dict(TEMPLATE)]}))
            (home / ".grok").mkdir()
            (home / ".grok/config.toml").write_text(
                '[model."litellm/new"]\nmodel = "new"\nname = "new"\n'
                'api_key = "keep"\ncontext_window = 12345\n')
            editor = base / "edit-jsonc.py"
            editor.write_text(FAKE_EDITOR)
            desired, credentials = cc.plan_sync(
                home, base, models(), "test-only-key", {}, editor,
                ORIGIN, sys.executable)
            grok = next(text for path, text in desired
                        if ".grok" in str(path))
            self.assertNotIn("context_window = 12345", grok)
            self.assertTrue(credentials, "auto block writes the host key")


if __name__ == "__main__":
    unittest.main()
