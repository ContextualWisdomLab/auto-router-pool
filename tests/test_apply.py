import copy
import json
import tempfile
from unittest import mock
import unittest
from pathlib import Path

from auto_router_pool import apply, tiers

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    _HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - exercised in CI
    _HAS_HYPOTHESIS = False

TIERS = {tiers.T_SIMPLE: ["small", "large"]}


def model(name, cap, tiers=None, mode=None, blocked=False, **info):
    row_info = {"id": name + "-id", "max_input_tokens": cap, **info}
    if mode:
        row_info["mode"] = mode
    if blocked:
        row_info["blocked"] = True
    return {
        "model_name": name,
        "model_info": row_info,
        "litellm_params": {
            "complexity_router_config": {"tiers": tiers or {}, "tier_model_configs": {}}
        },
    }


def router(name, cap, tier_map, default=None):
    tiers, configs = apply.build(tier_map)
    row = model(name, cap, tiers)
    config = row["litellm_params"]["complexity_router_config"]
    config["tier_model_configs"] = configs
    if default:
        config["default_model"] = default
    return row


class FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.patches = []

    def patch(self, path, body) -> dict | None:
        self.patches.append(body)
        ident = path.split("/")[2]
        for row in self.rows:
            if row["model_info"]["id"] == ident:
                row["model_info"].update(body.get("model_info") or {})
                row["litellm_params"].update(body.get("litellm_params") or {})

    def get(self, path):
        return {"data": self.rows}


class FrozenClient(FakeClient):
    def patch(self, path, body):
        self.patches.append(body)


class CustomRouterLabelTest(unittest.TestCase):
    def test_fallback_override_replaces_a_custom_router_not_its_old_tiers(self):
        custom = router("my-controller", 400000,
                        {"SIMPLE": [("stale", "low")]}, "stale")
        rows = [custom, model("stale", 400000), model("fresh", 400000)]
        edges = apply.tier_fallback_targets(
            rows, tiers_override={"my-controller": {
                "SIMPLE": [("fresh", "low")],
            }},
        )
        self.assertFalse(any(source == "stale" for source, _ in edges))

    def test_cooling_source_keeps_its_fallback_edge(self):
        # #276 negative test: the first vision group is cooling down
        # (unavailable this tick). Its handoff to the next tier member is
        # the fallback the image request needs; only an unavailable
        # target may drop the edge.
        custom = router("auto", 400000,
                        {tiers.T_VISION: [("eye-a", "medium"),
                                          ("eye-b", "medium")]}, "eye-a")
        rows = [custom, model("eye-a", 400000), model("eye-b", 400000)]
        edges = apply.tier_fallback_targets(rows, unavailable={"eye-a"})
        self.assertIn(("eye-a", "eye-b"), edges)
        edges = apply.tier_fallback_targets(rows, unavailable={"eye-b"})
        self.assertNotIn(("eye-a", "eye-b"), edges)

class ReadbackTest(unittest.TestCase):
    def test_absent_output_cap_fails_closed_before_patch(self):
        client = FakeClient([model("auto", 400000, tiers={"SIMPLE": ["small"]})])
        change = {
            "model_name": "auto", "id": "auto-id",
            "model_info": {"max_input_tokens": 500000, "max_output_tokens": 16384},
            "previous_max_input_tokens": 400000,
            "previous_max_output_tokens": None,
        }
        with self.assertRaisesRegex(RuntimeError, "supported rollback removal"):
            apply.apply(client, [change])
        self.assertEqual(client.patches, [])

    def test_max_output_token_drift_is_rejected_and_rolled_back(self):
        row = model("auto", 400000, tiers={"SIMPLE": ["small"]}, max_output_tokens=8192)

        class OutputDriftClient(FakeClient):
            def patch(self, path, body):
                super().patch(path, body)
                if body.get("model_info", {}).get("max_output_tokens") == 16384:
                    self.rows[0]["model_info"]["max_output_tokens"] = 8192

        client = OutputDriftClient([row])
        change = {
            "model_name": "auto",
            "id": "auto-id",
            "model_info": {"max_input_tokens": 500000, "max_output_tokens": 16384},
            "previous_max_input_tokens": 400000,
            "previous_max_output_tokens": 8192,
        }
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            apply.apply(client, [change])
        self.assertEqual(client.patches[-1]["model_info"], {
            "max_input_tokens": 400000, "max_output_tokens": 8192,
        })


class EffortEvidenceTest(unittest.TestCase):
    def test_explicitly_unsupported_effort_does_not_leave_a_dangling_tier_member(self):
        tiers_map, configs = tiers.build(
            {"SIMPLE": [("unsupported", "max"), ("supported", "low")]},
            {"unsupported": set(), "supported": {"low"}},
        )
        self.assertEqual(tiers_map, {"SIMPLE": ["supported"]})
        self.assertEqual(
            configs["SIMPLE"],
            [{"model_name": "supported", "litellm_params": {
                "reasoning_effort": "low",
                "allowed_openai_params": ["reasoning_effort"],
            }}],
        )

    def test_plan_refuses_a_solved_effort_rejected_by_the_provider(self):
        """Serialization must not drop the only measured text-tier member."""
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model("small", 400000, supported_openai_params=["temperature"]),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("small", "max")]}}, "small",
            refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "unsupported_solved_effort")
        self.assertEqual(refused[0]["members"], [
            {"tier": tiers.T_CODE, "model": "small", "effort": "max", "allowed": []},
        ])

    def test_plan_never_clamps_a_solved_rung_to_an_unmeasured_rung(self):
        """An accepted nearby effort is not evidence for the selected effort."""
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model("small", 400000, reasoning_effort_levels=["low", "high"]),
        ]
        refused = {}
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("small", "max")]}}, "small",
            refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused["auto"]["reason"], "unsupported_solved_effort")
        self.assertEqual(refused["auto"]["members"][0]["effort"], "max")

    def test_one_unsupported_rung_refuses_the_router_instead_of_shrinking_it(self):
        """A safe sibling cannot hide an invalid solved member during publication."""
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("safe", "low")]}),
            model("safe", 400000, reasoning_effort_levels=["low"]),
            model("small", 400000, reasoning_effort_levels=["high"]),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("safe", "low"), ("small", "max")]}},
            "safe", refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "unsupported_solved_effort")

    def test_canonical_name_collision_cannot_drop_a_distinct_solved_rung(self):
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("safe", "low")]}),
            model("safe", 400000), model("small", 400000),
        ]
        for entries in (
            [("small-openrouter", "low"), ("small", "high")],
            [("small", "high"), ("small-openrouter", "low")],
            [("small", None), ("small-nim", "high"), ("small-openrouter", "low")],
        ):
            with self.subTest(entries=entries):
                refused = []
                changes = apply.plan(
                    rows, {"auto": {tiers.T_CODE: entries}}, "safe", refused=refused,
                )
                self.assertEqual(changes, [])
                self.assertEqual(refused[0]["reason"], "solved_rungs_changed_on_serialization")
                self.assertEqual(refused[0]["tiers"], [tiers.T_CODE])

    def test_publication_checks_availability_after_canonical_serialization(self):
        """A routing suffix must not hide that the serialized group is unavailable."""
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("safe", "low")]}),
            model("safe", 400000), model("small", 400000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("small-openrouter", "high")]}},
            "safe", refused=refused, unavailable={"small"},
        )
        self.assertEqual(changes, [])
        # Suffix is stripped before serialization, so the published name is the
        # canonical group 'small' and the refusal reason reflects that the
        # serialized text tier is unavailable, not a serialization mismatch.
        self.assertEqual(refused[0]["reason"], "no_serialized_text_tier")

    def test_canonical_name_and_alias_same_rung_applies_the_router(self):
        # A tier listing both ``nim`` and its alias ``nim-openrouter`` resolves
        # to one canonical member, so the serializer no longer reports a change
        # and the router update is applied (Graphify PRRT_kwDOV1FUMs7I8_-4).
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("safe", "low")]}),
            model("safe", 400000), model("nim", 400000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [
                ("nim", "high"), ("nim-openrouter", "high"),
            ]}}, "safe", refused=refused,
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(refused, [])
        config = changes[0]["config"]
        self.assertEqual(config["tiers"][tiers.T_CODE], ["nim"])
        [member] = config["tier_model_configs"][tiers.T_CODE]
        self.assertEqual(member["model_name"], "nim")
        self.assertEqual(member["litellm_params"]["reasoning_effort"], "high")

    def test_canonical_name_then_alias_with_effort_applies_without_refusal(self):
        # A tier entry with no effort followed by the same canonical group
        # with an effort must serialize identically to tiers.build and not
        # trigger a spurious refusal (Graphify PRRT_kwDOV1FUMs7I8_-2).
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("safe", "low")]}),
            model("safe", 400000), model("nim", 400000),
        ]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [
                ("nim", None), ("nim-openrouter", "high"),
            ]}}, "safe", refused=refused,
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(refused, [])


class MediaOnlyPlanTest(unittest.TestCase):
    """``auto`` is a chat router; a media tier never makes a map publishable."""

    def rows(self):
        return [
            router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}),
            model("small", 400000),
        ]

    def test_publishable_requires_a_live_text_tier_for_every_router(self):
        self.assertFalse(tiers.publishable("auto", {tiers.T_IMAGE: []}))
        self.assertTrue(
            tiers.publishable("auto", {tiers.T_CHAT: [("small", "low")], tiers.T_IMAGE: []})
        )
        self.assertFalse(tiers.publishable("auto-classify", {}))
        self.assertTrue(
            tiers.publishable("auto-classify", {"MEDIUM": [("small", "low")]})
        )
        self.assertFalse(
            tiers.publishable("auto-classify", {"MEDIUM": [("small", "low")]}, {"small"})
        )

    def test_a_media_only_auto_map_is_not_written(self):
        changes = apply.plan(
            self.rows(),
            {"auto": {tiers.T_IMAGE: [("image", "")]}},
            "small",
        )
        self.assertEqual(changes, [])

    def test_a_text_tier_keeps_the_map_publishable(self):
        changes = apply.plan(
            self.rows(),
            {"auto": {
                tiers.T_CHAT: [("small", "low")],
                tiers.T_IMAGE: [("image", "")],
            }},
            "small",
        )
        self.assertEqual(len(changes), 1)


class ContextCapTest(unittest.TestCase):
    def test_smallest_solver_window_wins(self):
        rows = [model("router", 500000, TIERS), model("small", 131072), model("large", 400000)]
        self.assertEqual(apply.context_cap(rows, TIERS), 131072)

    def test_undeclared_window_proves_no_floor(self):
        rows = [model("router", 500000, TIERS), model("small", None), model("large", 400000)]
        self.assertIsNone(apply.context_cap(rows, TIERS))

    def test_empty_tiers_have_no_floor(self):
        self.assertIsNone(apply.context_cap([model("router", 500000)], {}))

    def test_blocked_deployment_does_not_lower_context_cap(self):
        rows = [
            model("router", 500000, TIERS),
            {"model_name": "small", "model_info": {"id": "s-blocked", "max_input_tokens": 131072, "blocked": True}},
            {"model_name": "small", "model_info": {"id": "s-live", "max_input_tokens": 1048576, "blocked": False}},
            model("large", 524288),
        ]
        self.assertEqual(apply.context_cap(rows, TIERS), 524288)

    def test_drift_lists_routers_above_their_tiers(self):
        rows = [
            router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}),
            model("small", 131072),
            router("auto-advisor", 400000, {tiers.T_SIMPLE: [("large", "high")]}),
            model("large", 400000),
        ]
        self.assertEqual(apply.context_drift(rows, ("auto", "auto-advisor")), ["auto"])
        self.assertEqual(apply.context_drift(rows), ["auto"])


class SuffixDriftTest(unittest.TestCase):
    def legacy_row(self):
        # A registry row written before tiers.build() stripped suffixes: the
        # live config still names the suffixed group.
        row = router("auto", 500000, {tiers.T_SIMPLE: [("lfm-3-1.7b", "high")]})
        config = row["litellm_params"]["complexity_router_config"]
        config["tiers"][tiers.T_SIMPLE] = ["lfm-3-1.7b-openrouter"]
        config["tier_model_configs"][tiers.T_SIMPLE] = [
            {"model_name": "lfm-3-1.7b-openrouter", "litellm_params": {}}
        ]
        return row

    def test_suffixed_tier_entry_is_drift(self):
        rows = [self.legacy_row()]
        self.assertEqual(apply.suffix_drift(rows), ["auto"])
        self.assertEqual(apply.suffix_drift(rows, ("auto",)), ["auto"])
        self.assertEqual(apply.suffix_drift(rows, ("auto-advisor",)), [])

    def test_canonical_tier_entry_is_not_drift(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("lfm-3-1.7b", "high")]})]
        self.assertEqual(apply.suffix_drift(rows), [])

    def test_build_publishes_the_registered_public_name(self):
        # Tier publication strips the routing suffix and writes the canonical
        # group name, so a tier kept under a suffixed registered name is still
        # reached under its canonical public name (ADR 0008).
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("lfm-3-1.7b-openrouter", "high")]})]
        config = rows[0]["litellm_params"]["complexity_router_config"]
        self.assertEqual(config["tiers"][tiers.T_SIMPLE], ["lfm-3-1.7b"])
        self.assertEqual(config["tier_model_configs"][tiers.T_SIMPLE][0]["model_name"],
                         "lfm-3-1.7b")
        # No drift: the published tier carries only canonical names.
        self.assertEqual(apply.suffix_drift(rows), [])


class SuffixDefaultDriftTest(unittest.TestCase):
    def test_suffix_drift_flags_tier_and_default_names(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]})]
        rows[0]["litellm_params"]["complexity_router_config"]["default_model"] = "small-openrouter"
        self.assertEqual(apply.suffix_drift(rows), ["auto"])
        self.assertEqual(apply.suffix_drift(rows, ("other",)), [])


class OutputCompatibilityTest(unittest.TestCase):
    def test_initial_retry_and_default_never_contain_a_video_group(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000), model("video", 200000, mode="video_generation")]
        for tier_map, default in (
            ({tiers.T_SIMPLE: [("video", "low"), ("text", "low")]}, "text"),
            ({tiers.T_SIMPLE: [("text", "low"), ("video", "low")]}, "text"),
            ({tiers.T_SIMPLE: [("text", "low")]}, "video"),
        ):
            with self.subTest(tier_map=tier_map, default=default):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    apply.plan(rows, {"auto": tier_map}, default)

    def test_a_chat_and_responses_group_is_a_valid_text_tier(self):
        # group_kinds() labels this combination ``mixed``, but every active
        # deployment answers a text operation, so the tier is publishable and
        # the group may hold the default slot.
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000), model("responses", 200000, mode="responses")]
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("text", "low"), ("responses", "low")]}},
            "responses",
        )
        self.assertEqual(changes[0]["config"]["tiers"][tiers.T_SIMPLE],
                         ["text", "responses"])

    def test_a_chat_and_responses_group_can_hold_a_retained_default(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}, "both"),
                model("text", 200000), model("responses", 200000, mode="responses")]
        rows[-1]["model_name"] = "both"
        rows[-2]["model_name"] = "both"
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("both", "low")]}}, None)
        self.assertTrue(changes)

    def test_catalog_video_mode_rejects_a_chat_label(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000), model("mixed", 200000)]
        rows[-1]["litellm_params"]["model"] = "provider/video-upstream"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(
                rows, {"auto": {tiers.T_SIMPLE: [("text", "low"), ("mixed", "low")]}},
                "text", catalog={"video-upstream": {"mode": "video_generation"}},
            )

    def test_mixed_video_and_chat_group_is_not_an_eligible_retry(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000), model("mixed", 200000),
                model("mixed", 200000, mode="video_generation")]
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("text", "low"),
                                                        ("mixed", "low")]}}, "text")

    def test_a_chat_group_that_also_lists_search_is_a_text_member(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000),
                model("web", 200000, mode="chat",
                      supported_endpoints=["/v1/chat/completions", "/v1/search"])]
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("text", "low"), ("web", "low")]}}, "web",
        )
        self.assertEqual(changes[0]["config"]["tiers"][tiers.T_SIMPLE], ["text", "web"])

    def test_rejected_plan_does_not_mutate_existing_config(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("text", "low")]}),
                model("text", 200000), model("video", 200000, mode="video_generation")]
        previous = copy.deepcopy(rows[0]["litellm_params"]["complexity_router_config"])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("video", "low")]}}, "text")
        self.assertEqual(rows[0]["litellm_params"]["complexity_router_config"], previous)


class PlanTest(unittest.TestCase):
    def test_cap_only_change_leaves_params_alone(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["model_info"], {"max_input_tokens": 131072})
        self.assertNotIn("litellm_params", changes[0])
        self.assertEqual(changes[0]["previous_max_input_tokens"], 500000)

    def test_vision_tier_publishes_declaration_and_modality_routing(self):
        # #276: a published vision tier must declare image input on the
        # router row and route by modality, or clients cannot attach.
        tier_map = {
            tiers.T_SIMPLE: [("small", "low")],
            tiers.T_VISION: [("eye", "medium")],
        }
        rows = [
            router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]}),
            model("small", 131072),
            model("eye", 131072, supports_vision=True),
        ]
        changes = apply.plan(rows, {"auto": tier_map}, "small")
        self.assertEqual(len(changes), 1)
        self.assertTrue(changes[0]["config"]["modality_routing"])
        self.assertTrue(changes[0]["config"]["modality_pin_override"])
        self.assertEqual(changes[0]["model_info"]["supports_vision"], True)
        # input_modalities is absent from the live router row, so it is
        # not written: a field with no rollback removal must not refuse
        # the whole batch.
        self.assertNotIn("input_modalities", changes[0]["model_info"])

    def test_declaration_apply_rolls_back_to_explicit_null(self):
        # Live 2026-12-31: apply_incomplete, "cannot apply fields without
        # a supported rollback removal", because supports_vision was
        # present as null and the guard treated null as absent.
        row = router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]})
        row["model_info"]["supports_vision"] = None
        client = FakeClient([row])
        change = {
            "model_name": "auto", "id": "auto-id",
            "model_info": {"supports_vision": True},
            "previous_model_info": {"id": "auto-id", "supports_vision": None},
        }
        apply.apply(client, [change])
        self.assertIs(row["model_info"]["supports_vision"], True)

    def test_classifier_vision_only_for_a_vision_classifier(self):
        # #276: image parts go to the classifier only when its own
        # deployment declares vision; a text-only judge is left alone.
        tier_map = {
            tiers.T_SIMPLE: [("small", "low")],
            tiers.T_VISION: [("eye", "medium")],
        }
        for classifier, expected in (
            ("eye", {"enabled": True, "max_images": 10}),
            ("small", None),
        ):
            with self.subTest(classifier=classifier):
                rows = [
                    router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]}),
                    model("small", 131072),
                    model("eye", 131072, supports_vision=True),
                ]
                changes = apply.plan(
                    rows, {"auto": tier_map}, "small", classifier=classifier
                )
                llm = changes[0]["config"]["classifier_llm_config"]
                self.assertEqual(llm.get("vision"), expected)

    def test_matching_cap_is_unchanged(self):
        rows = [router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        self.assertEqual(apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small"), [])

    def test_a_retired_live_default_is_replaced_without_other_changes(self):
        tier_map = {tiers.T_SIMPLE: [("small", "low")]}
        for key in ("default_model", "complexity_router_default_model"):
            with self.subTest(key=key):
                row = router("auto", 131072, tier_map)
                if key == "default_model":
                    row["litellm_params"]["complexity_router_config"][key] = "old"
                else:
                    row["litellm_params"][key] = "old"
                rows = [row, model("small", 131072)]
                # An admissible incumbent is kept: a default-only difference is
                # not a change unless the live default is retired.
                self.assertEqual(apply.plan(rows, {"auto": tier_map}, "small"), [])
                changes = apply.plan(rows, {"auto": tier_map}, "small", retired={"old"})
                self.assertEqual(len(changes), 1)
                self.assertEqual(changes[0]["config"]["default_model"], "small")
                # The legacy top-level key is rewritten only where the live
                # row already carries it; it is never introduced.
                if key == "complexity_router_default_model":
                    self.assertEqual(
                        changes[0]["litellm_params"][key], "small")
                else:
                    self.assertNotIn(
                        "complexity_router_default_model",
                        changes[0]["litellm_params"])
        # The program's own choice is never "retired drift" against itself.
        rows = [router("auto", 131072, tier_map, default="small"), model("small", 131072)]
        self.assertEqual(apply.plan(rows, {"auto": tier_map}, "small", retired={"small"}), [])

    def test_a_retired_default_is_not_retained_when_no_default_is_admissible(self):
        """With no admissible default, only an admissible incumbent may stay live."""
        tier_map = {tiers.T_SIMPLE: [("small", "low")]}
        for key in ("default_model", "complexity_router_default_model"):
            with self.subTest(key=key):
                row = router("auto", 131072, tier_map)
                if key == "default_model":
                    row["litellm_params"]["complexity_router_config"][key] = "old"
                else:
                    row["litellm_params"]["complexity_router_config"]["default_model"] = "small"
                    row["litellm_params"][key] = "old"
                rows = [row, model("small", 131072), model("old", 131072, mode="chat")]
                refused = {}
                self.assertEqual(apply.plan(rows, {"auto": tier_map}, None, refused=refused), [])
                self.assertEqual(refused, {})
                changes = apply.plan(rows, {"auto": tier_map}, None, refused=refused,
                                     retired={"old"})
                self.assertEqual(changes, [])
                self.assertEqual(refused["auto"]["reason"], "default_violates_hard_rows")
                self.assertIn("retired:old", refused["auto"]["violations"])

    def test_context_compaction_model_is_unpinned(self):
        row = router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["context_compaction"] = {
            "model": "retired-model",
            "max_tokens": 4096,
            "trigger_ratio": 0.8,
        }
        rows = [row, model("small", 131072)]
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 1)
        compaction = changes[0]["config"]["context_compaction"]
        self.assertNotIn("model", compaction)
        self.assertEqual(compaction["max_tokens"], 4096)

    def test_disabled_context_compaction_stays_disabled(self):
        row = router("auto", 131072, {tiers.T_SIMPLE: [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["context_compaction"] = False
        rows = [row, model("small", 131072)]
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        self.assertEqual(len(changes), 0)


class ClassifierTest(unittest.TestCase):
    def row_with_classifier(self, model_name, timeout, tier_map=None):
        row = router("auto", 400000, tier_map or {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"] = {
            "model": model_name,
            "timeout_ms": timeout,
            "max_output_tokens": apply.CLASSIFIER_MAX_OUTPUT_TOKENS,
        }
        row["litellm_params"]["complexity_router_config"][
            "classifier_context_window_size"
        ] = apply.CLASSIFIER_CONTEXT_WINDOW_SIZE
        row["litellm_params"]["complexity_router_config"][
            "classifier_context_budget_chars"
        ] = apply.CLASSIFIER_CONTEXT_BUDGET_CHARS
        return row

    def test_plan_pins_classifier_to_budget(self):
        rows = [self.row_with_classifier("luna", 10000), model("small", 400000), model("budget", 400000)]
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}}, "small", "budget")
        self.assertEqual(len(changes), 1)
        classifier = changes[0]["config"]["classifier_llm_config"]
        self.assertEqual(classifier["model"], "budget")
        self.assertEqual(classifier["timeout_ms"], apply.CLASSIFIER_TIMEOUT_MS)
        self.assertEqual(
            classifier["max_output_tokens"], apply.CLASSIFIER_MAX_OUTPUT_TOKENS)

    def test_pinned_classifier_is_unchanged(self):
        rows = [self.row_with_classifier("budget", apply.CLASSIFIER_TIMEOUT_MS),
                model("small", 400000), model("budget", 400000)]
        self.assertEqual(
            apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}}, "small", "budget"),
            [],
        )

    def test_classifier_drift_flags_foreign_model(self):
        rows = [self.row_with_classifier("luna", 30000)]
        self.assertEqual(apply.classifier_drift(rows), ["auto"])

    def test_classifier_drift_flags_short_timeout(self):
        rows = [self.row_with_classifier("small", 10000)]
        self.assertEqual(apply.classifier_drift(rows), ["auto"])

    def test_classifier_drift_ignores_matching_config(self):
        rows = [
            self.row_with_classifier("small", apply.CLASSIFIER_TIMEOUT_MS),
            model("small", 400000),
        ]
        self.assertEqual(apply.classifier_drift(rows), [])

    def test_a_fully_blocked_llm_judge_is_classifier_drift(self):
        rows = [
            self.row_with_classifier("small", apply.CLASSIFIER_TIMEOUT_MS),
            model("small", 400000, blocked=True),
        ]

        self.assertEqual(apply.classifier_drift(rows), ["auto"])

    def test_a_partly_available_llm_judge_is_not_classifier_drift(self):
        rows = [
            self.row_with_classifier("small", apply.CLASSIFIER_TIMEOUT_MS),
            model("small", 400000, blocked=True),
            model("small", 400000),
        ]

        self.assertEqual(apply.classifier_drift(rows), [])

    def test_reasoning_llm_classifier_gets_lowest_proven_effort_and_drift_check(self):
        reasoning_model = model("budget", 400000)
        reasoning_model["model_info"]["supports_reasoning"] = True
        reasoning_model["model_info"]["reasoning_effort_levels"] = [
            "minimal", "low", "medium", "high", "xhigh", "max",
        ]
        rows = [
            self.row_with_classifier("budget", apply.CLASSIFIER_TIMEOUT_MS),
            model("small", 400000),
            reasoning_model,
        ]
        self.assertEqual(apply.classifier_reasoning_effort(rows, "budget"), "minimal")
        self.assertEqual(apply.classifier_drift(rows), ["auto"])
        changes = apply.plan(
            rows,
            {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}},
            "small",
            "budget",
        )
        self.assertEqual(len(changes), 1)
        self.assertEqual(
            changes[0]["config"]["classifier_llm_config"]["reasoning_effort"],
            "minimal",
        )
        rows[0]["litellm_params"]["complexity_router_config"]["classifier_llm_config"]["reasoning_effort"] = "minimal"
        self.assertEqual(apply.classifier_drift(rows), [])
        self.assertEqual(
            apply.plan(
                rows,
                {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}},
                "small",
                "budget",
            ),
            [],
        )

    def test_classifier_reasoning_effort_respects_explicit_disallowed_none(self):
        nano = model("nano", 400000)
        nano["model_info"]["supports_reasoning"] = True
        nano["model_info"]["supports_none_reasoning_effort"] = False
        nano["model_info"]["supports_minimal_reasoning_effort"] = False
        nano["model_info"]["reasoning_effort_levels"] = ["medium", "high", "xhigh"]
        self.assertIsNone(apply.classifier_reasoning_effort([nano], "nano"))

        minimal_only = model("min-judge", 400000)
        minimal_only["model_info"]["supports_reasoning"] = True
        minimal_only["model_info"]["supports_none_reasoning_effort"] = False
        minimal_only["model_info"]["reasoning_effort_levels"] = ["minimal", "low", "high"]
        self.assertEqual(apply.classifier_reasoning_effort([minimal_only], "min-judge"), "minimal")

        non_reasoning = model("plain", 400000)
        non_reasoning["model_info"]["supports_reasoning"] = False
        row = self.row_with_classifier("plain", apply.CLASSIFIER_TIMEOUT_MS, {tiers.T_SIMPLE: [("plain", None)]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"]["reasoning_effort"] = "none"
        self.assertEqual(apply.classifier_drift([row, non_reasoning]), ["auto"])
        changes = apply.plan([row, non_reasoning], {"auto": {tiers.T_SIMPLE: [("plain", None)]}}, "plain", "plain")
        self.assertEqual(len(changes), 1)
        self.assertNotIn("reasoning_effort", changes[0]["config"]["classifier_llm_config"])

    def test_classifier_reasoning_effort_rejects_mixed_or_param_excluded_and_medium_only_ladders(self):
        # Mixed supports_reasoning=True/False in the same group must reject.
        dep_yes = model("mixed", 400000)
        dep_yes["model_info"]["supports_reasoning"] = True
        dep_no = model("mixed", 400000)
        dep_no["model_info"]["supports_reasoning"] = False
        self.assertIsNone(apply.classifier_reasoning_effort([dep_yes, dep_no], "mixed"))

        # reasoning_effort_levels present, but supported_openai_params omits reasoning_effort.
        param_excluded = model("no-param", 400000)
        param_excluded["model_info"]["supports_reasoning"] = True
        param_excluded["model_info"]["reasoning_effort_levels"] = ["minimal", "low", "high"]
        param_excluded["model_info"]["supported_openai_params"] = ["temperature", "max_tokens"]
        self.assertIsNone(apply.classifier_reasoning_effort([param_excluded], "no-param"))

        # Ladder without none/minimal and without supports_none_reasoning_effort=True must not get "none".
        medium_only = model("med-only", 400000)
        medium_only["model_info"]["supports_reasoning"] = True
        medium_only["model_info"]["reasoning_effort_levels"] = ["medium", "high", "xhigh"]
        self.assertIsNone(apply.classifier_reasoning_effort([medium_only], "med-only"))

        # Switching to a model that forbids existing "none" must strip stale "none" and flag drift.
        nano = model("nano", 400000)
        nano["model_info"]["supports_reasoning"] = True
        nano["model_info"]["supports_none_reasoning_effort"] = False
        nano["model_info"]["supports_minimal_reasoning_effort"] = False
        nano["model_info"]["reasoning_effort_levels"] = ["medium", "high", "xhigh"]
        row = self.row_with_classifier("nano", apply.CLASSIFIER_TIMEOUT_MS, {tiers.T_SIMPLE: [("nano", "medium")]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"]["reasoning_effort"] = "none"
        self.assertEqual(apply.classifier_drift([row, nano]), ["auto"])
        changes = apply.plan([row, nano], {"auto": {tiers.T_SIMPLE: [("nano", "medium")]}}, "nano", "nano")
        self.assertEqual(len(changes), 1)
        self.assertNotIn("reasoning_effort", changes[0]["config"]["classifier_llm_config"])

        # Explicit supports_none_reasoning_effort=True overrides medium+ ladder (e.g. gpt-6-luna).
        luna = model("luna", 400000)
        luna["model_info"]["supports_reasoning"] = True
        luna["model_info"]["supports_none_reasoning_effort"] = True
        luna["model_info"]["reasoning_effort_levels"] = ["medium", "high", "xhigh", "max"]
        self.assertEqual(apply.classifier_reasoning_effort([luna], "luna"), "none")


    def test_none_is_never_inferred_from_a_minimal_ladder_or_absence(self):
        # The reported failure: a sonnet group whose blocked deployments
        # declare minimal..max (default medium) while the live deployment
        # declares no ladder. ``none`` is supported by no deployment, so
        # the classifier takes the adjacent proven rung, ``minimal``.
        blocked = model("sonnet", 1000000, blocked=True)
        blocked["model_info"].update(
            supports_reasoning=True,
            reasoning_effort_levels=["minimal", "low", "medium", "high", "xhigh", "max"],
            default_reasoning_effort="medium",
        )
        live = model("sonnet", 1000000)
        live["model_info"].update(supports_reasoning=True, default_reasoning_effort="medium")
        rows = [blocked, live]
        self.assertEqual(
            apply.effort_supports(rows)["sonnet"],
            {"minimal", "low", "medium", "high", "xhigh", "max"},
        )
        self.assertEqual(apply.classifier_reasoning_effort(rows, "sonnet"), "minimal")
        self.assertTrue(apply._forbids_reasoning_effort_value(rows, "sonnet", "none"))
        self.assertFalse(apply._forbids_reasoning_effort_value(rows, "sonnet", "minimal"))

        # A group that declares ``none`` on every deployment keeps it.
        mistral = model("mistral", 400000)
        mistral["model_info"].update(
            supports_reasoning=True, reasoning_effort_levels=["none", "high"])
        self.assertEqual(apply.classifier_reasoning_effort([mistral], "mistral"), "none")

        # No declaration anywhere proves nothing: omit the parameter so the
        # deployment default applies, and strip a stale assumed ``none``.
        bare = model("bare", 400000)
        bare["model_info"]["supports_reasoning"] = True
        self.assertIsNone(apply.classifier_reasoning_effort([bare], "bare"))
        self.assertTrue(apply._forbids_reasoning_effort_value([bare], "bare", "none"))

        # An explicit false flag on one deployment vetoes the rung for the
        # whole group even when a ladder lists it.
        vetoed = model("vetoed", 400000)
        vetoed["model_info"].update(
            supports_reasoning=True,
            reasoning_effort_levels=["none", "minimal", "low"],
            supports_none_reasoning_effort=False,
        )
        self.assertEqual(
            apply.effort_supports([vetoed])["vetoed"], {"minimal", "low"})
        self.assertEqual(
            apply.classifier_reasoning_effort([vetoed], "vetoed"), "minimal")

    def test_claims_reasoning_but_proves_no_rung_is_not_sent(self):
        """Azure DeepSeek-V4-Flash: supports reasoning but proves no rung.

        A deployment that claims ``supports_reasoning`` yet declares no
        ``reasoning_effort_levels`` must not be treated as unconstrained: no
        effort is proven safe for it, so ``reasoning_effort`` is never sent
        and the router is refused rather than publishing a rung the provider
        rejects as an unsupported parameter.
        """
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model(
                "small",
                400000,
                supported_openai_params=["reasoning_effort"],
                supports_reasoning=True,
            ),
        ]
        self.assertEqual(apply.effort_supports(rows)["small"], set())
        self.assertIsNone(apply.classifier_reasoning_effort(rows, "small"))
        for value in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertTrue(
                apply._forbids_reasoning_effort_value(rows, "small", value))
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("small", "max")]}}, "small",
            refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "unsupported_solved_effort")

    def test_value_absent_from_the_proven_ladder_is_not_sent(self):
        """Azure DeepSeek-V4.1-Flash-1017 rejects ``medium`` (issue #303).

        A stale catalogue ladder listing ``medium`` must not override the
        proven supported set: an effort outside it is forbidden and the router
        is refused rather than publishing the rejected value.
        """
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model(
                "small",
                400000,
                supported_openai_params=["reasoning_effort"],
                supports_reasoning=True,
                reasoning_effort_levels=["none", "low", "high", "max"],
            ),
        ]
        self.assertEqual(
            apply.effort_supports(rows)["small"], {"none", "low", "high", "max"})
        self.assertTrue(
            apply._forbids_reasoning_effort_value(rows, "small", "medium"))
        self.assertFalse(
            apply._forbids_reasoning_effort_value(rows, "small", "low"))
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CODE: [("small", "medium")]}}, "small",
            refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["reason"], "unsupported_solved_effort")

    def test_positive_flags_prove_rungs_when_the_claim_has_no_ladder(self):
        """Claim + no ladder + positive flags honours exactly those rungs.

        A deployment that claims ``reasoning_effort`` without a
        ``reasoning_effort_levels`` ladder used to drop even the rungs its
        positive ``supports_*_reasoning_effort`` flags prove. The flags are
        measured evidence, so those rungs are admitted and everything else
        stays refused.
        """
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model(
                "small",
                400000,
                supported_openai_params=["reasoning_effort"],
                supports_reasoning=True,
                supports_low_reasoning_effort=True,
                supports_max_reasoning_effort=True,
            ),
        ]
        self.assertEqual(apply.effort_supports(rows)["small"], {"low", "max"})
        self.assertFalse(apply._forbids_reasoning_effort_value(rows, "small", "low"))
        self.assertFalse(apply._forbids_reasoning_effort_value(rows, "small", "max"))
        for value in ("none", "minimal", "medium", "high", "xhigh"):
            self.assertTrue(
                apply._forbids_reasoning_effort_value(rows, "small", value))

    def test_claim_without_ladder_and_negative_flags_proves_nothing(self):
        """The Azure #303 case stays refused: no ladder, no positive flag.

        A negative flag is evidence against its rung, never for anything, so
        the claim still proves no rung and ``reasoning_effort`` is never sent.
        """
        rows = [
            router("auto", 400000, {tiers.T_CHAT: [("small", "low")]}),
            model(
                "small",
                400000,
                supported_openai_params=["reasoning_effort"],
                supports_reasoning=True,
                supports_low_reasoning_effort=False,
            ),
        ]
        self.assertEqual(apply.effort_supports(rows)["small"], set())
        for value in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertTrue(
                apply._forbids_reasoning_effort_value(rows, "small", value))

    def test_flag_proven_rungs_still_intersect_across_the_group(self):
        """Flags add a rung only when every deployment of the group proves it."""
        flagged = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            supports_low_reasoning_effort=True,
        )
        laddered = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            reasoning_effort_levels=["low", "high"],
        )
        self.assertEqual(
            apply.effort_supports([flagged, laddered])["small"], {"low"})
        silent = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
        )
        # A flagged rung must not survive a sibling that proves nothing.
        self.assertEqual(
            apply.effort_supports([flagged, silent])["small"], set())

    def test_ladder_omitting_a_flag_proven_rung_keeps_that_rung(self):
        """A ladder does not erase the rungs its own deployment's flags prove.

        One deployment declares a ladder that omits ``low`` while its
        ``supports_low_reasoning_effort`` flag proves ``low``; a sibling claims
        the parameter with no ladder and the same positive flag. The ladder
        used to be returned alone, so the group intersection collapsed to
        empty and the tier lost its solved effort entirely. Each deployment's
        non-empty ladder must be combined with that deployment's positive
        flag evidence before the group intersection.
        """
        laddered = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            reasoning_effort_levels=["high"],
            supports_low_reasoning_effort=True,
        )
        unladddered = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            supports_low_reasoning_effort=True,
        )
        self.assertEqual(apply._deployment_efforts(laddered["model_info"]), {"high", "low"})
        self.assertEqual(
            apply.effort_supports([laddered, unladddered])["small"], {"low"})

    def test_explicit_empty_ladder_still_proves_nothing(self):
        """An explicit empty ladder is negative evidence even with a flag.

        ``reasoning_effort_levels: []`` refutes the ladder, so the rungs stay
        empty and the group intersection keeps refusing ``reasoning_effort``;
        a positive flag must not resurrect the deployment the empty ladder
        refuted.
        """
        emptied = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            reasoning_effort_levels=[],
            supports_low_reasoning_effort=True,
        )
        unladddered = model(
            "small",
            400000,
            supported_openai_params=["reasoning_effort"],
            supports_reasoning=True,
            supports_low_reasoning_effort=True,
        )
        self.assertEqual(apply._deployment_efforts(emptied["model_info"]), set())
        self.assertEqual(
            apply.effort_supports([emptied, unladddered])["small"], set())

    def test_unclaimed_params_still_prove_nothing(self):
        """A deployment that does not claim ``reasoning_effort`` stays empty."""
        unclaimed = model(
            "small",
            400000,
            supported_openai_params=["temperature"],
            supports_reasoning=True,
            reasoning_effort_levels=["high"],
            supports_low_reasoning_effort=True,
        )
        self.assertEqual(apply._deployment_efforts(unclaimed["model_info"]), set())
        self.assertEqual(apply.effort_supports([unclaimed])["small"], set())

    def test_unmeasured_deployment_stays_unconstrained(self):
        """A deployment with no reasoning metadata keeps previous behaviour.

        Only a deployment that actively claims reasoning support is tightened;
        an entirely unmeasured group remains unconstrained so a catalogue that
        does not declare a ladder keeps its previous behaviour.
        """
        rows = [model("small", 400000)]
        self.assertNotIn("small", apply.effort_supports(rows))
        self.assertFalse(
            apply._forbids_reasoning_effort_value(rows, "small", "medium"))

    def test_verify_drift_catches_stale_classifier_reasoning_effort_readback(self):
        reasoning_model = model("budget", 400000)
        reasoning_model["model_info"]["supports_reasoning"] = True
        reasoning_model["model_info"]["reasoning_effort_levels"] = ["minimal", "low", "high"]
        row = self.row_with_classifier("budget", apply.CLASSIFIER_TIMEOUT_MS)
        rows = [row, model("small", 400000), reasoning_model]
        changes = apply.plan(
            rows,
            {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}},
            "small",
            "budget",
        )
        self.assertEqual(len(changes), 1)
        # Stale readback returning old row (missing reasoning_effort) must report drift.
        after = {item["model_info"]["id"]: item for item in rows}
        self.assertIn("auto:classifier_reasoning_effort", apply._verify_drift(after, changes))
        # Once readback matches the applied reasoning_effort, drift clears.
        after[changes[0]["id"]] = {**row, "litellm_params": changes[0]["litellm_params"]}
        self.assertEqual(apply._verify_drift(after, changes), [])

    def test_classifier_change_is_verified(self):
        rows = [self.row_with_classifier("luna", 10000), model("small", 400000), model("budget", 400000)]
        client = FakeClient(rows)
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("budget", "high")]}}, "small", "budget")
        apply.apply(client, changes)
        classifier = rows[0]["litellm_params"]["complexity_router_config"]["classifier_llm_config"]
        self.assertEqual(classifier["model"], "budget")


class RecoveryClient:
    def __init__(self, rows, fail_forward=None, fail_rollback=None, raise_rollback=False):
        self.rows = rows
        self.calls = []
        self.fail_forward = fail_forward
        self.fail_rollback = fail_rollback
        self.raise_rollback = raise_rollback

    def patch(self, path, body):
        ident = path.split("/")[2]
        value = (body.get("model_info") or {}).get("max_input_tokens")
        rollback = value in (500000, 600000)
        self.calls.append((ident, rollback))
        if not rollback and ident == self.fail_forward:
            return {"error_status": "rejected"}
        if rollback and ident == self.fail_rollback:
            if self.raise_rollback:
                raise TimeoutError("rollback timeout")
            return {"error_status": "unreachable"}
        for row in self.rows:
            if row["model_info"]["id"] == ident:
                row["model_info"].update(body.get("model_info") or {})
        return {}

    def get(self, path):
        return {"data": self.rows}


def recovery_change(name, ident, previous, target):
    return {
        "model_name": name, "id": ident,
        "previous_model_info": {"id": ident, "max_input_tokens": previous},
        "previous_max_input_tokens": previous,
        "model_info": {"max_input_tokens": target},
    }


class ApplyTest(unittest.TestCase):
    def test_later_forward_failure_compensates_in_reverse_order(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        client = RecoveryClient(rows, fail_forward="two-id")
        with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
            apply.apply(client, changes)
        self.assertEqual(client.calls, [("one-id", False), ("two-id", False),
                                       ("one-id", True)])
        self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [500000, 600000])

    def test_rollback_rejection_writes_immutable_receipt(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        client = RecoveryClient(rows, fail_forward="two-id", fail_rollback="one-id")
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            with self.assertRaisesRegex(RuntimeError, "rollback_incomplete"):
                apply.apply(client, changes, receipt)
            original = receipt.read_text()
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(original)["changes"], changes)
            with self.assertRaisesRegex(RuntimeError, "recovery_incomplete"):
                apply.apply(client, changes, receipt)
            self.assertEqual(receipt.read_text(), original)

    def test_existing_receipt_is_not_overwritten(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        client = RecoveryClient(rows, fail_forward="two-id", fail_rollback="one-id")
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            receipt.write_text('{"schema": 1, "changes": []}')
            with self.assertRaises(FileExistsError):
                apply._receipt_write(receipt, changes)
            self.assertEqual(client.calls, [])
            self.assertEqual(receipt.read_text(), '{"schema": 1, "changes": []}')

    def test_rollback_exception_is_incomplete(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        client = RecoveryClient(rows, fail_forward="two-id", fail_rollback="one-id", raise_rollback=True)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "rollback_incomplete"):
                apply.apply(client, changes, Path(tmp) / "recovery.json")

    def test_recovery_invocation_retries_each_target_and_removes_receipt(self):
        rows = [model("one", 131072), model("two", 262144)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, changes, attempted=len(changes))
            client = RecoveryClient(rows)
            apply.apply(client, [], receipt)
            self.assertFalse(receipt.exists())
            self.assertEqual(client.calls, [("two-id", True), ("one-id", True)])
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [500000, 600000])

    def test_crash_after_first_patch_leaves_complete_intent_for_restart(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            test = self

            class CrashingClient(RecoveryClient):
                def patch(self, path, body):
                    test.assertEqual(json.loads(receipt.read_text())["changes"], changes)
                    super().patch(path, body)
                    raise KeyboardInterrupt("process stopped after patch")

                def get(self, path):
                    test.fail("crash must happen before verification")

            client = CrashingClient(rows)
            with self.assertRaises(KeyboardInterrupt):
                apply.apply(client, changes, receipt)
            original = receipt.read_bytes()
            self.assertEqual(client.calls, [("one-id", False)])
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [131072, 600000])
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)

            # Partial recovery must retain the same plan, including restored targets.
            client = RecoveryClient(rows, fail_rollback="one-id")
            with self.assertRaisesRegex(RuntimeError, "recovery_incomplete"):
                apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [("one-id", True)])
            self.assertEqual(receipt.read_bytes(), original)

            client = RecoveryClient(rows)
            apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [("one-id", True)])
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [500000, 600000])
            self.assertFalse(receipt.exists())

    def test_success_keeps_intent_through_readback_then_removes_it(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            test = self

            class IntentCheckingClient(RecoveryClient):
                def patch(self, path, body):
                    test.assertEqual(json.loads(receipt.read_text())["changes"], changes)
                    return super().patch(path, body)

                def get(self, path):
                    test.assertTrue(receipt.exists())
                    return super().get(path)

            client = IntentCheckingClient(rows)
            apply.apply(client, changes, receipt)
            self.assertEqual(client.calls, [("one-id", False), ("two-id", False)])
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [131072, 262144])
            self.assertFalse(receipt.exists())

    def test_verified_rollback_clears_intent_after_forward_failure(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            client = RecoveryClient(rows, fail_forward="two-id")
            with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
                apply.apply(client, changes, receipt)
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows], [500000, 600000])
            self.assertEqual(client.calls, [("one-id", False), ("two-id", False),
                                           ("one-id", True)])
            self.assertFalse(receipt.exists())

    def test_patch_exception_after_write_is_compensated_before_clearing_intent(self):
        rows = [model("one", 500000)]
        changes = [recovery_change("one", "one-id", 500000, 131072)]

        class TimeoutAfterWriteClient(RecoveryClient):
            def patch(self, path, body):
                result = super().patch(path, body)
                if body["model_info"]["max_input_tokens"] == 131072:
                    raise TimeoutError("response lost after write")
                return result

        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            client = TimeoutAfterWriteClient(rows)
            with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
                apply.apply(client, changes, receipt)
            self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 500000)
            self.assertEqual(client.calls, [("one-id", False), ("one-id", True)])
            self.assertFalse(receipt.exists())

    def test_unverified_compensation_retains_intent(self):
        rows = [model("one", 500000), model("two", 600000)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]

        class UnverifiedRollbackClient(RecoveryClient):
            def patch(self, path, body):
                if body["model_info"]["max_input_tokens"] == 500000:
                    return {}
                return super().patch(path, body)

        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            client = UnverifiedRollbackClient(rows, fail_forward="two-id")
            with self.assertRaisesRegex(RuntimeError, "rollback_incomplete"):
                apply.apply(client, changes, receipt)
            self.assertEqual(json.loads(receipt.read_text())["changes"], changes)
            original = receipt.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "recovery_incomplete"):
                apply.apply(client, [], receipt)
            self.assertEqual(receipt.read_bytes(), original)

    def test_recovery_refuses_external_state_without_overwriting_it(self):
        changes = [recovery_change("one", "one-id", 500000, 131072)]
        rows = [model("one", 999999)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, changes, attempted=len(changes))
            original = receipt.read_bytes()
            client = RecoveryClient(rows)
            with self.assertRaisesRegex(RuntimeError, "recovery_incomplete"):
                apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [])
            self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 999999)
            self.assertEqual(receipt.read_bytes(), original)

    def test_forward_failure_preserves_external_edit_on_unreached_target(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144),
                   recovery_change("three", "three-id", 700000, 32768)]

        class ConcurrentEditClient(RecoveryClient):
            def patch(self, path, body):
                if path == "/model/two-id/update":
                    self.rows[2]["model_info"]["max_input_tokens"] = external
                return super().patch(path, body)

        for external in (999999, 32768):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / "recovery.json"
                rows = [model("one", 500000), model("two", 600000), model("three", 700000)]
                client = ConcurrentEditClient(rows, fail_forward="two-id")
                with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
                    apply.apply(client, changes, receipt)
                self.assertEqual(client.calls, [("one-id", False), ("two-id", False),
                                               ("one-id", True)])
                self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 500000)
                self.assertEqual(rows[2]["model_info"]["max_input_tokens"], external)
                self.assertFalse(receipt.exists())

    def test_restart_replays_only_attempted_targets_after_compensation_failure(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144),
                   recovery_change("three", "three-id", 700000, 32768)]
        rows = [model("one", 500000), model("two", 600000), model("three", 700000)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            client = RecoveryClient(rows, fail_forward="two-id", fail_rollback="one-id")
            with self.assertRaisesRegex(RuntimeError, "rollback_incomplete"):
                apply.apply(client, changes, receipt)
            rows[2]["model_info"]["max_input_tokens"] = 32768
            original = receipt.read_bytes()
            self.assertEqual(json.loads(original)["changes"], changes)
            client = RecoveryClient(rows)
            apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [("one-id", True)])
            self.assertEqual(rows[2]["model_info"]["max_input_tokens"], 32768)
            self.assertFalse(receipt.exists())

    def test_failed_progress_save_never_sends_patch(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        rows = [model("one", 500000)]
        client = RecoveryClient(rows)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            with mock.patch("auto_router_pool.apply._progress_write", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    apply.apply(client, [change], receipt)
            self.assertEqual(client.calls, [])
            self.assertTrue(receipt.exists())
            self.assertEqual(json.loads(receipt.read_bytes())["changes"], [change])
            # The coincidental planned value belongs to another actor.
            rows[0]["model_info"]["max_input_tokens"] = 131072
            recovery = RecoveryClient(rows)
            apply.apply(recovery, [], receipt)
            self.assertEqual(recovery.calls, [])
            self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 131072)

    def test_missing_progress_fails_closed_even_if_no_write_was_observed(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, [change], attempted=1)
            receipt.with_name(receipt.name + ".progress").unlink()
            client = RecoveryClient([model("one", 131072)])
            with self.assertRaisesRegex(ValueError, "missing recovery progress"):
                apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [])
            self.assertTrue(receipt.exists())

    def test_crash_between_the_two_initial_records_never_wedges_later_applies(self):
        """A crash while publishing the initial records sent no PATCH, so it must not block replay."""
        change = recovery_change("one", "one-id", 500000, 131072)
        for crash_at in ("second_record", "second_sync"):
            with self.subTest(crash_at=crash_at), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / "recovery.json"
                calls = {"n": 0}
                real = apply._atomic_record if crash_at == "second_record" else apply._sync_directory

                def crash_second(*args, **kwargs):
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise KeyboardInterrupt("process stopped between initial records")
                    return real(*args, **kwargs)

                target = "_atomic_record" if crash_at == "second_record" else "_sync_directory"
                client = RecoveryClient([model("one", 500000)])
                with mock.patch.object(apply, target, side_effect=crash_second):
                    with self.assertRaises(KeyboardInterrupt):
                        apply.apply(client, [change], receipt)
                self.assertEqual(client.calls, [])
                # Replay must neither fail nor touch the gateway, then a new batch must apply.
                apply.apply(client, [], receipt)
                self.assertEqual(client.calls, [])
                apply.apply(client, [change], receipt)
                self.assertEqual(client.rows[0]["model_info"]["max_input_tokens"], 131072)
                self.assertFalse(receipt.exists())

    def test_existing_receipt_keeps_its_own_progress_when_a_second_write_is_refused(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, [change], attempted=1)
            progress = receipt.with_name(receipt.name + ".progress")
            before = (receipt.read_bytes(), progress.read_bytes())
            with self.assertRaises(FileExistsError):
                apply._receipt_write(receipt, [change])
            self.assertEqual((receipt.read_bytes(), progress.read_bytes()), before)

    def test_progress_failure_after_first_patch_never_attempts_second(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        rows = [model("one", 500000), model("two", 600000)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            real_write = apply._progress_write

            def write_or_fail(path, batch, attempted, phase="active"):
                if attempted == 2:
                    raise OSError("disk full")
                return real_write(path, batch, attempted, phase)

            client = RecoveryClient(rows)
            with mock.patch.object(apply, "_progress_write", side_effect=write_or_fail):
                with self.assertRaisesRegex(OSError, "disk full"):
                    apply.apply(client, changes, receipt)
            self.assertEqual(client.calls, [("one-id", False)])
            rows[1]["model_info"]["max_input_tokens"] = 262144
            recovery = RecoveryClient(rows)
            apply.apply(recovery, [], receipt)
            self.assertEqual(recovery.calls, [("one-id", True)])
            self.assertEqual(rows[1]["model_info"]["max_input_tokens"], 262144)

    def test_cleanup_failure_never_replays_a_verified_outcome(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        for mode in ("success", "rollback", "replay"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / "recovery.json"
                rows = [model("one", 131072 if mode == "replay" else 500000)]
                client = RecoveryClient(rows, fail_forward="one-id" if mode == "rollback" else None)
                if mode == "replay":
                    apply._receipt_write(receipt, [change], attempted=1)
                with mock.patch.object(apply, "_receipt_clear", side_effect=OSError("disk error")):
                    with self.assertRaisesRegex(OSError, "disk error"):
                        apply.apply(client, [] if mode == "replay" else [change], receipt)
                self.assertTrue(receipt.exists())
                previous = rows[0]["model_info"]["max_input_tokens"]
                recovery = RecoveryClient(rows)
                apply.apply(recovery, [], receipt)
                self.assertEqual(recovery.calls, [])
                self.assertEqual(rows[0]["model_info"]["max_input_tokens"], previous)
                self.assertFalse(receipt.exists())

    def test_progress_from_different_batch_fails_closed(self):
        one = recovery_change("one", "one-id", 500000, 131072)
        other = recovery_change("two", "two-id", 600000, 262144)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            client = RecoveryClient([model("one", 500000)])
            class CrashBeforeReply(RecoveryClient):
                def patch(self, path, body):
                    super().patch(path, body)
                    raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):
                apply.apply(CrashBeforeReply([model("two", 600000)]), [other], first)
            apply._receipt_write(second, [one])
            second.with_name(second.name + ".progress").write_bytes(
                first.with_name(first.name + ".progress").read_bytes()
            )
            with self.assertRaisesRegex((ValueError, RuntimeError), "progress"):
                apply.apply(client, [], second)
            self.assertEqual(client.calls, [])
            self.assertTrue(second.exists())

    def test_preflight_rejects_unrestorable_model_info_and_parameter_additions(self):
        one = recovery_change("one", "one-id", 500000, 131072)
        for section, key in (("model_info", "max_input_tokens"),
                             ("model_info", "max_tokens"),
                             ("litellm_params", "complexity_router_default_model"),
                             ("litellm_params", "new_parameter")):
            with self.subTest(section=section, key=key), tempfile.TemporaryDirectory() as tmp:
                if section == "model_info":
                    two = {"id": "two-id", "model_name": "two", "model_info": {key: 7},
                           "previous_model_info": {"id": "two-id"}}
                else:
                    two = {"id": "two-id", "model_name": "two", "previous": {},
                           "litellm_params": {key: "small"}}
                receipt = Path(tmp) / "recovery.json"
                client = RecoveryClient([model("one", 500000), model("two", 600000)])
                with self.assertRaisesRegex(RuntimeError, "supported rollback removal"):
                    apply.apply(client, [one, two], receipt)
                self.assertEqual(client.calls, [])
                self.assertFalse(receipt.exists())

    def test_lost_rollback_response_uses_readback_as_proof(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        for raises in (True, False):
            with self.subTest(raises=raises):
                class LostRollbackReply(RecoveryClient):
                    def patch(self, path, body):
                        super().patch(path, body)
                        if raises:
                            raise TimeoutError()
                        return {"error_status": "unreachable"}
                client = LostRollbackReply([model("one", 131072)])
                self.assertEqual(apply._rollback(client, [change]), [])
                self.assertEqual(client.rows[0]["model_info"]["max_input_tokens"], 500000)

    def test_receipt_cleanup_syncs_parent_on_all_paths(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        for mode in ("success", "rollback", "replay"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / "recovery.json"
                client = RecoveryClient([model("one", 500000)])
                if mode == "replay":
                    apply._receipt_write(receipt, [change])
                if mode == "rollback":
                    client.fail_forward = "one-id"
                with mock.patch("auto_router_pool.apply._receipt_clear", wraps=apply._receipt_clear) as clear, \
                        mock.patch("auto_router_pool.apply._sync_directory", wraps=apply._sync_directory) as sync:
                    if mode == "rollback":
                        with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
                            apply.apply(client, [change], receipt)
                    else:
                        apply.apply(client, [] if mode == "replay" else [change], receipt)
                clear.assert_called_once_with(receipt)
                self.assertGreaterEqual(sync.call_count, 1)
                self.assertFalse(receipt.exists())

    def test_stale_reads_before_and_after_recovery_do_not_clear_intent_early(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        for converges in (True, False):
            with self.subTest(converges=converges), tempfile.TemporaryDirectory() as tmp:
                client = RecoveryClient([model("one", 131072)])
                receipt = Path(tmp) / "recovery.json"
                apply._receipt_write(receipt, [change], attempted=1)
                original = receipt.read_bytes()
                sleeps = []

                def replica(path):
                    if not sleeps:
                        cap = 500000  # predates the forward write
                    elif len(sleeps) == 1 or not converges:
                        cap = 131072
                    else:
                        cap = client.rows[0]["model_info"]["max_input_tokens"]
                    return {"data": [model("one", cap)]}

                client.get = replica
                try:
                    apply.apply(client, [], receipt, verify_delays=(0.5,), sleep=sleeps.append)
                except RuntimeError as error:
                    self.assertFalse(converges)
                    self.assertEqual(str(error), "recovery_incomplete: one-id")
                    self.assertEqual(receipt.read_bytes(), original)
                self.assertEqual(receipt.exists(), not converges)
                self.assertEqual(client.calls, [("one-id", True)])
                self.assertEqual(sleeps, [0.5, 0.5])

    def test_recovery_skips_already_restored_deployment(self):
        changes = [recovery_change("one", "one-id", 500000, 131072)]
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, changes)
            client = RecoveryClient([model("one", 500000)])
            apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [])
            self.assertFalse(receipt.exists())

    def test_rollback_verifies_exact_deployment_not_same_name_sibling(self):
        rows = [model("one", 500000), model("one", 131072, id="other-id")]
        change = recovery_change("one", "other-id", 500000, 131072)

        class IgnoredRollbackClient(RecoveryClient):
            def patch(self, path, body):
                return {}

        self.assertEqual(apply._rollback(IgnoredRollbackClient(rows), [change]),
                         ["other-id"])

    def test_recovery_receipt_with_non_object_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            receipt.write_text("[]")
            with self.assertRaisesRegex(ValueError, "invalid recovery receipt"):
                apply.apply(RecoveryClient([]), [], receipt)
            self.assertEqual(receipt.read_text(), "[]")

    def test_recovery_continues_after_external_conflict_and_reports_ids(self):
        rows = [model("one", 131072), model("two", 262144), model("three", 32768)]
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144),
                   recovery_change("three", "three-id", 700000, 32768)]
        rows[2]["model_info"]["max_input_tokens"] = 999999
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, changes, attempted=len(changes))
            client = RecoveryClient(rows)
            with self.assertRaisesRegex(RuntimeError, "recovery_incomplete.*three-id"):
                apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [("two-id", True), ("one-id", True)])
            self.assertEqual([r["model_info"]["max_input_tokens"] for r in rows],
                             [500000, 600000, 999999])
            self.assertTrue(receipt.exists())

    def test_replay_preserves_unrelated_metadata(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        change["previous_model_info"]["blocked"] = False
        row = model("one", 131072, blocked=True)
        client = FakeClient([row])
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            apply._receipt_write(receipt, [change], attempted=1)
            apply.apply(client, [], receipt)
            self.assertFalse(receipt.exists())
        self.assertEqual(client.patches, [{"model_info": {"max_input_tokens": 500000}}])
        self.assertTrue(row["model_info"]["blocked"])

    def test_replay_requires_standalone_default_restoration(self):
        key = "complexity_router_default_model"
        for previous in ({}, {key: "old"}):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as tmp:
                row = model("auto", 400000)
                row["litellm_params"].update(previous)
                changes = apply.plan([row, model("new", 400000)],
                                     {"auto": {tiers.T_SIMPLE: [("new", None)]}}, "new")
                params = row["litellm_params"]
                if not previous:
                    # A legacy receipt can include an added standalone default.
                    changes[0]["litellm_params"][key] = "new"
                params.update(changes[0]["litellm_params"])
                receipt = Path(tmp) / "recovery.json"
                apply._receipt_write(receipt, changes, attempted=len(changes))
                original = receipt.read_bytes()

                class IgnoresDefault(FakeClient):
                    def patch(self, path, body):
                        super().patch(path, body)
                        params[key] = "new"

                with self.assertRaisesRegex(RuntimeError, "recovery_incomplete: auto-id"):
                    apply.apply(IgnoresDefault([row]), [], receipt)
                self.assertEqual(receipt.read_bytes(), original)
                self.assertEqual(params["complexity_router_config"],
                                 changes[0]["previous"]["complexity_router_config"])
                if previous:
                    params.update(previous)
                else:
                    params.pop(key)
                apply.apply(FakeClient([row]), [], receipt)
                self.assertFalse(receipt.exists())

    def test_invalid_later_cap_prevents_all_writes(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]
        changes[1]["model_info"]["max_output_tokens"] = 4096
        client = RecoveryClient([model("one", 500000), model("two", 600000)])
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            with self.assertRaisesRegex(RuntimeError, "supported rollback removal"):
                apply.apply(client, changes, receipt)
            self.assertEqual(client.calls, [])
            self.assertFalse(receipt.exists())

    def test_output_only_patch_verifies_without_input_limit(self):
        row = model("one", 500000, max_output_tokens=4096, max_tokens=4096)
        change = {"model_name": "one", "id": "one-id", "previous_max_output_tokens": 4096,
                  "previous_max_tokens": 4096,
                  "model_info": {"max_output_tokens": 8192, "max_tokens": 8192}}
        apply.apply(FakeClient([row]), [change])
        self.assertEqual(row["model_info"]["max_output_tokens"], 8192)
        self.assertEqual(row["model_info"]["max_input_tokens"], 500000)

    def test_no_receipt_ambiguous_second_write_is_compensated_first(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]

        class LostResponse(RecoveryClient):
            def patch(self, path, body):
                result = super().patch(path, body)
                if body["model_info"]["max_input_tokens"] == 262144:
                    if raises:
                        raise TimeoutError()
                    return {"error_status": "unreachable"}
                return result

        for raises in (True, False):
            with self.subTest(raises=raises):
                client = LostResponse([model("one", 500000), model("two", 600000)])
                with self.assertRaisesRegex(RuntimeError, "forward patch failed"):
                    apply.apply(client, changes)
                self.assertEqual(client.calls, [("one-id", False), ("two-id", False),
                                               ("two-id", True), ("one-id", True)])
                self.assertEqual([r["model_info"]["max_input_tokens"] for r in client.rows],
                                 [500000, 600000])

    def test_failed_verification_compensates_and_reports_only_failed_ids(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]

        class FailedRead(RecoveryClient):
            reads = 0

            def get(self, path):
                self.reads += 1
                if self.reads == 1:
                    if raises:
                        raise TimeoutError()
                    return {"data": [model("one", 131072, id="sibling"), self.rows[1]]}
                return super().get(path)

        for raises in (True, False):
            with self.subTest(raises=raises), tempfile.TemporaryDirectory() as tmp:
                receipt = Path(tmp) / "recovery.json"
                client = FailedRead([model("one", 500000), model("two", 600000)],
                                    fail_rollback="two-id")
                with self.assertRaisesRegex(RuntimeError, "verification failed.*rollback_incomplete: two-id$"):
                    apply.apply(client, changes, receipt)
                self.assertEqual(client.calls[-2:], [("two-id", True), ("one-id", True)])
                self.assertTrue(receipt.exists())
                apply.apply(RecoveryClient(client.rows), [], receipt)
                self.assertFalse(receipt.exists())

    def test_replay_continues_after_failed_lookup(self):
        changes = [recovery_change("one", "one-id", 500000, 131072),
                   recovery_change("two", "two-id", 600000, 262144)]

        class FailedLookup(RecoveryClient):
            def get(self, path):
                self.get = super().get
                raise TimeoutError()

        client = FailedLookup([model("one", 131072), model("two", 262144)])
        self.assertEqual(apply._rollback(client, changes, recovery=True), ["two-id"])
        self.assertEqual(client.calls, [("one-id", True)])

    def test_recovery_restores_absent_limits_and_verifies_null_clear(self):
        for key in ("max_input_tokens", "max_output_tokens"):
            for ignores_null in (False, True):
                with self.subTest(key=key, ignores_null=ignores_null), tempfile.TemporaryDirectory() as tmp:
                    change = {"model_name": "one", "id": "one-id",
                              "previous_model_info": {"id": "one-id"},
                              "model_info": {key: 131072}}
                    rows = [{"model_name": "one", "model_info": {"id": "one-id", key: 131072}}]
                    receipt = Path(tmp) / "recovery.json"
                    apply._receipt_write(receipt, [change], attempted=1)
                    original = receipt.read_bytes()
                    test = self

                    class NullClearClient(RecoveryClient):
                        def patch(self, path, body):
                            test.assertEqual(body, {"model_info": {key: None}})
                            self.calls.append(path)
                            if not ignores_null:
                                rows[0]["model_info"].pop(key)
                            return {}

                    client = NullClearClient(rows)
                    if ignores_null:
                        with self.assertRaisesRegex(RuntimeError, "recovery_incomplete"):
                            apply.apply(client, [], receipt)
                        self.assertEqual(receipt.read_bytes(), original)
                    else:
                        apply.apply(client, [], receipt)
                        self.assertNotIn(key, rows[0]["model_info"])
                        self.assertFalse(receipt.exists())

    def test_legacy_receipt_uses_previous_input_limit(self):
        change = recovery_change("one", "one-id", 500000, 131072)
        change.pop("previous_model_info")
        self.assertEqual(apply._patch_body(change, rollback=True),
                         {"model_info": {"max_input_tokens": 500000}})

    def test_empty_changes_do_not_create_intent(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "recovery.json"
            client = RecoveryClient([])
            apply.apply(client, [], receipt)
            self.assertEqual(client.calls, [])
            self.assertFalse(receipt.exists())

    def test_apply_patches_cap_and_verifies(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        client = FakeClient(rows)
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        apply.apply(client, changes)
        self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 131072)
        self.assertEqual(client.patches, [{"model_info": {"max_input_tokens": 131072}}])

    def test_verification_failure_rolls_back(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        client = FrozenClient(rows)
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        with self.assertRaisesRegex(RuntimeError, "auto:max_input_tokens"):
            apply.apply(client, changes)
        self.assertEqual(
            client.patches,
            [
                {"model_info": {"max_input_tokens": 131072}},
                {"model_info": {"max_input_tokens": 500000}},
            ],
        )

    def test_apply_retries_stale_replica_readback_until_converged(self):
        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        stale = copy.deepcopy(rows)
        client = FakeClient(rows)
        calls = {"get": 0}
        orig_get = client.get

        def lagging_get(path):
            calls["get"] += 1
            if calls["get"] == 1:
                return {"data": stale}
            return orig_get(path)

        client.get = lagging_get
        sleeps = []
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        apply.apply(client, changes, verify_delays=(0.25, 0.5), sleep=sleeps.append)
        self.assertEqual(calls["get"], 2)
        self.assertEqual(sleeps, [0.25])
        self.assertEqual(len(client.patches), 1)

    def test_patch_error_rolls_back_earlier_router_updates(self):
        rows = [
            router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}),
            router("auto-classify", 500000, {"SIMPLE": [("small", "low")]}),
            model("small", 131072),
        ]
        client = FakeClient(rows)
        orig_patch = client.patch
        calls = []

        def failing_second(path, body):
            calls.append((path, body))
            if len(calls) == 2:
                return {"error_status": 400, "error_body": {
                    "detail": "Auto-router target 'auto' must be a configured model."}}
            return orig_patch(path, body)

        client.patch = failing_second
        changes = apply.plan(
            rows,
            {
                "auto": {tiers.T_SIMPLE: [("small", "low")]},
                "auto-classify": {"SIMPLE": [("small", "low")]},
            },
            "small",
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "patch failed for auto-classify: error_400: "
            "Auto-router target 'auto' must be a configured model",
        ):
            apply.apply(client, changes)
        # First router was rolled back to 500000; second failed before applying.
        self.assertEqual(rows[0]["model_info"]["max_input_tokens"], 500000)

    def test_plan_refuses_router_tier_member(self):
        # A router member rejects the whole gateway patch with HTTP 400;
        # the plan refuses that router and still publishes the others.
        rows = [
            router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}),
            router("auto-classify", 500000, {"SIMPLE": [("small", "low")]}),
            model("small", 131072),
        ]
        refused = {}
        changes = apply.plan(
            rows,
            {
                "auto": {tiers.T_VISION: [("auto", "medium")]},
                "auto-classify": {"SIMPLE": [("small", "low")]},
            },
            "small",
            refused=refused,
        )
        self.assertEqual(refused["auto"]["reason"], "router_tier_member")
        self.assertEqual(refused["auto"]["members"], ["auto"])
        self.assertNotIn("auto", [c["model_name"] for c in changes])

    def test_rollback_error_is_not_reported_as_restored(self):
        class RollbackRejectingClient(FakeClient):
            def patch(self, path, body):
                if body == {"model_info": {"max_input_tokens": 500000}}:
                    self.patches.append(body)
                    return {"error_status": "unreachable"}
                result = super().patch(path, body)
                # Force the forward readback to fail without restoring the cap.
                self.rows[0]["model_info"]["max_input_tokens"] = 262144
                return result

        rows = [router("auto", 500000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 131072)]
        client = RollbackRejectingClient(rows)
        changes = apply.plan(rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small")
        with self.assertRaisesRegex(RuntimeError, "rollback_incomplete"):
            apply.apply(client, changes)


class FallbackClient:
    def __init__(self, result):
        self.result = result
        self.posts = []

    def get(self, path):
        # /model/info names no complexity router in these fixtures; the read
        # succeeds, so an empty managed set is proven, not assumed.
        if path == "/model/info":
            return {"data": []}
        return self.result

    def post(self, path, body):
        self.posts.append((path, body))
        return {"ok": True}


class AutoFallbackTest(unittest.TestCase):
    def test_an_unreadable_registry_refuses_to_call_the_graph_clean(self):
        # /model/info failing is not evidence that no complexity-router edge
        # exists: clearing must be skipped loudly, not silently.
        client = FallbackClient({"current_values": {"fallbacks": [{"my-router": ["old"]}]}})

        def broken(path):
            if path == "/model/info":
                return {"error_status": 503}
            return client.result

        client.get = broken  # type: ignore[method-assign]
        with self.assertRaisesRegex(RuntimeError, "model info unavailable"):
            apply.clear_auto_fallback(client)
        self.assertEqual(client.posts, [])
        with self.assertRaisesRegex(RuntimeError, "model info unavailable"):
            apply.auto_fallback_edges(client)

    def test_removes_only_the_auto_edge(self):
        client = FallbackClient({"current_values": {"fallbacks": [
            {"auto": ["old"]}, {"other": ["keep"]}
        ]}})
        self.assertFalse(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts, [])

    def test_every_auto_router_edge_is_removed(self):
        # ``auto-security`` is the same kind of second router as ``auto``: leaving
        # it lets a failed tier retry outside the tier map.
        client = FallbackClient({"current_values": {"fallbacks": [
            {"auto": ["old"]}, {"auto-security": ["old"]},
            {"auto-classify": ["old"]}, {"other": ["keep"]},
        ]}})
        self.assertFalse(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts, [])

    def test_an_absent_auto_edge_is_not_rewritten(self):
        client = FallbackClient({"current_values": {"fallbacks": [
            {"other": ["keep"]}
        ]}})
        self.assertFalse(apply.clear_auto_fallback(client))
        self.assertEqual(client.posts, [])

    def test_settings_error_leaves_fallbacks_untouched(self):
        client = FallbackClient({"error_status": "unreachable"})
        with self.assertRaises(RuntimeError):
            apply.clear_auto_fallback(client)
        self.assertEqual(client.posts, [])

    def test_custom_operator_router_label_edge_is_removed(self):
        client = FallbackClient({"current_values": {"fallbacks": [
            {"my-router": ["old"]}, {"other": ["keep"]},
        ]}})
        self.assertTrue(apply.clear_auto_fallback(client, routers=["my-router"]))
        self.assertEqual(
            client.posts[0][1]["router_settings"]["fallbacks"],
            [{"other": ["keep"]}],
        )


class ContractTest(unittest.TestCase):
    def test_contract_is_written_with_the_tiers(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 400000)]
        contract = {
            "tier_definitions": [
                {"name": tiers.T_SIMPLE, "description": "d"},
                {"name": tiers.T_CHAT, "description": "d"},
            ],
            "fallback_tier": tiers.T_SIMPLE,
        }
        changes = apply.plan(
            rows,
            {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("small", "low")]}},
            "small",
            extras={"auto": contract},
        )
        self.assertTrue(changes)
        self.assertEqual(changes[0]["config"]["fallback_tier"], tiers.T_SIMPLE)

    def test_router_without_custom_definitions_drops_a_stale_fallback_tier(self):
        # The label is operator-chosen; missing tier_definitions is the reason,
        # not a gateway built-in router name.
        rows = [router("my-focus-router", 400000, {"SIMPLE": [("small", "low")]}, "small"),
                model("small", 400000)]
        rows[0]["litellm_params"]["complexity_router_config"].update({
            "fallback_tier": tiers.T_CHAT,
        })
        changes = apply.plan(
            rows, {"my-focus-router": {"SIMPLE": [("small", "low")]}},
            "small", extras=None,
        )
        self.assertTrue(changes)
        self.assertNotIn("fallback_tier", changes[0]["config"])

    def test_custom_tiers_drop_the_default_affinity_contract(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 400000)]
        rows[0]["litellm_params"]["complexity_router_config"].update(
            {"session_affinity": True, "classifier_fallback": "default_model"}
        )
        changes = apply.plan(
            rows,
            {"auto": {tiers.T_SIMPLE: [("small", "low")], tiers.T_CHAT: [("small", "low")]}},
            "small",
            extras={"auto": {"tier_definitions": [
                {"name": tiers.T_SIMPLE, "description": "d"},
                {"name": tiers.T_CHAT, "description": "d"},
            ]}},
        )
        config = changes[0]["config"]
        self.assertFalse(config["session_affinity"])
        self.assertNotIn("classifier_fallback", config)

    def test_a_single_tier_definition_is_refused_not_written(self):
        # The engine rejects fewer than two custom definitions. With media tiers
        # withheld from a chat router, one live text tier is a state this writer
        # must report and keep the live map for, not pad or push at the server.
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 400000)]
        refused = []
        changes = apply.plan(
            rows, {"auto": {tiers.T_CHAT: [("small", "low")]}}, "small",
            extras={"auto": {"tier_definitions": [
                {"name": tiers.T_CHAT, "description": "d"},
            ]}},
            refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused[0]["router"], "auto")
        self.assertEqual(refused[0]["reason"], "too_few_tier_definitions")
        self.assertEqual(refused[0]["definitions"], 1)

    def test_matching_contract_needs_no_write(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}), model("small", 400000)]
        contract = {"tier_definitions": [{"name": tiers.T_SIMPLE, "description": "d"}]}
        rows[0]["litellm_params"]["complexity_router_config"].update(contract)
        self.assertEqual(
            apply.plan(
                rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
                extras={"auto": contract},
            ),
            [],
        )


class ResponsesCapTest(unittest.TestCase):
    def test_a_responses_member_bounds_the_input_and_output_window(self):
        rows = [model("text", 200000, max_output_tokens=64000, mode="chat"),
                model("resp", 8000, max_output_tokens=4000, mode="responses")]
        tier_map = {"T": ["text", "resp"]}
        # Jointly feasible: advertised input leaves room for the
        # advertised output inside the weakest member total context.
        self.assertEqual(apply.context_cap(rows, tier_map), 4000)
        self.assertEqual(apply.context_output_cap(rows, tier_map), 4000)


class MediaCapTest(unittest.TestCase):
    def test_media_deployments_do_not_bound_the_window(self):
        rows = [
            {"model_name": "chatty", "model_info": {"id": "7b1c0e5a-3f2d-4a10-9c88-2f4f0d6a1b11", "mode": "chat", "max_input_tokens": 400000}},
            {"model_name": "painter", "model_info": {"id": "p", "mode": "image_generation"}},
        ]
        self.assertEqual(apply.context_cap(rows, {"T": ["chatty", "painter"]}), 400000)


class InfeasibleSlotRefusalTest(unittest.TestCase):
    """An unsolved classifier is refused, never published as an empty name."""

    def test_empty_llm_classifier_is_refused_for_every_router(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}),
                model("small", 400000)]
        refused = {}
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}, "auto2": {tiers.T_SIMPLE: [("small", "low")]}},
            "small", {"type": "llm", "model": None}, refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(
            refused, {"auto": {"reason": "classifier_infeasible"},
                      "auto2": {"reason": "classifier_infeasible"}})

    def test_empty_string_llm_classifier_is_refused(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}),
                model("small", 400000)]
        refused = {}
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
            {"type": "llm", "model": ""}, refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused["auto"]["reason"], "classifier_infeasible")

    def test_decision_classifier_without_model_still_refuses(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}),
                model("small", 400000)]
        refused = {}
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
            {"type": apply.DECISION_CLASSIFIER, "model": ""}, refused=refused,
        )
        self.assertEqual(changes, [])
        self.assertEqual(refused["auto"]["reason"], "classifier_infeasible")

    def test_refusal_without_a_collector_still_writes_nothing(self):
        rows = [router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]}),
                model("small", 400000)]
        self.assertEqual(apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
            {"type": "llm", "model": None},
        ), [])


class DecisionClassifierPlanTest(unittest.TestCase):
    def row(self):
        row = router("auto", 400000, {tiers.T_SIMPLE: [("small", "low")]})
        row["litellm_params"]["complexity_router_config"]["classifier_llm_config"] = {
            "model": "small", "timeout_ms": apply.CLASSIFIER_TIMEOUT_MS,
            "max_output_tokens": apply.CLASSIFIER_MAX_OUTPUT_TOKENS,
        }
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_context_window_size": apply.CLASSIFIER_CONTEXT_WINDOW_SIZE,
            "classifier_context_budget_chars": apply.CLASSIFIER_CONTEXT_BUDGET_CHARS,
        })
        return row

    def decision(self, blocked=False):
        return {"model_name": "clef", "litellm_params": {},
                "model_info": {"id": "1f0b6c33-9c1e-4f57-8a2c-6d2b9e7c4a55", "mode": "decision", "blocked": blocked}}

    def test_plan_writes_the_decision_classifier(self):
        rows = [self.row(), model("small", 400000), self.decision()]
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
            {"type": apply.DECISION_CLASSIFIER, "model": "clef"},
        )
        config = changes[0]["config"]
        self.assertEqual(config["classifier_type"], "oss_classifier")
        self.assertEqual(
            config["opensource_classifier_config"]["deployment_name"], "clef"
        )
        self.assertEqual(
            config["opensource_classifier_config"]["timeout_ms"],
            apply.DECISION_CLASSIFIER_TIMEOUT_MS,
        )

    def test_switching_back_to_the_llm_judge_changes_the_type(self):
        row = self.row()
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"deployment_name": "clef",
                                             "timeout_ms": 30000},
        })
        rows = [row, model("small", 400000)]
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small", "small"
        )
        config = changes[0]["config"]
        self.assertEqual(config["classifier_type"], "llm")
        self.assertEqual(config["classifier_llm_config"]["model"], "small")
        self.assertNotIn("opensource_classifier_config", config)

    def test_a_blocked_decision_deployment_is_drift(self):
        row = self.row()
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"deployment_name": "clef",
                                             "timeout_ms": 30000},
        })
        self.assertEqual(apply.classifier_drift([row, self.decision(True)]), ["auto"])

    def test_an_llm_judge_is_drift_while_a_decision_model_is_usable(self):
        self.assertEqual(
            apply.classifier_drift([self.row(), self.decision()]), ["auto"]
        )

    def test_the_decision_form_is_verified_on_read_back(self):
        rows = [self.row(), model("small", 400000), self.decision()]
        client = FakeClient(rows)
        changes = apply.plan(
            rows, {"auto": {tiers.T_SIMPLE: [("small", "low")]}}, "small",
            {"type": apply.DECISION_CLASSIFIER, "model": "clef"},
        )
        apply.apply(client, changes)
        config = rows[0]["litellm_params"]["complexity_router_config"]
        self.assertEqual(config["classifier_type"], "oss_classifier")
        self.assertEqual(config["opensource_classifier_config"]["deployment_name"], "clef")

    def test_unhealthy_or_free_only_under_demand_decision_does_not_force_llm_drift(self):
        free_dec = {
            "model_name": "gpt-6-luna-decisions:free",
            "litellm_params": {"model": "openai/gpt-6-luna-decisions:free"},
            "model_info": {"id": "el-dec-free", "mode": "decisions", "blocked": False, "is_free": True},
        }
        self.assertEqual(
            apply.classifier_drift([self.row(), model("small", 400000), free_dec], unhealthy_groups={"gpt-6-luna-decisions:free"}),
            [],
        )
        self.assertEqual(
            apply.classifier_drift([self.row(), model("small", 400000), free_dec], min_rpm=100.0),
            [],
        )

    def test_unhealthy_active_decision_classifier_is_drift(self):
        row = self.row()
        row["litellm_params"]["complexity_router_config"].update({
            "classifier_type": "oss_classifier",
            "opensource_classifier_config": {"deployment_name": "clef", "timeout_ms": 30000},
        })
        self.assertEqual(
            apply.classifier_drift([row, self.decision()], unhealthy_groups={"clef"}),
            ["auto"],
        )

    def test_cooled_decision_deployment_capacity_matches_full_selection_in_drift(self):
        dec_cooled = {
            "model_name": "clef",
            "litellm_params": {"model": "openai/clef"},
            "model_info": {"id": "dec-cooled", "mode": "decisions", "blocked": False, "rpm": 300},
        }
        dec_live = {
            "model_name": "clef",
            "litellm_params": {"model": "openai/clef"},
            "model_info": {"id": "dec-live", "mode": "decisions", "blocked": False, "rpm": 100},
        }
        rows = [self.row(), model("small", 400000), dec_cooled, dec_live]
        self.assertEqual(
            apply.classifier_drift(rows, cooled_ids={"dec-cooled"}, min_rpm=200.0),
            [],
        )
        self.assertEqual(
            apply.classifier_drift(rows, min_rpm=200.0),
            ["auto"],
        )

    def test_validate_surfaces_server_rejection_detail(self):
        class RejectingClient:
            def post(self, path, body):
                return {"valid": False, "error": "opensource_classifier_config invalid"}

        with self.assertRaisesRegex(ValueError, "server rejected auto: opensource_classifier_config invalid"):
            apply.validate(RejectingClient(), [{"model_name": "auto", "config": {}}])

    def test_validate_retries_gateway_overload(self):
        class FlakyClient:
            def __init__(self):
                self.calls = 0
            def post(self, path, body):
                self.calls += 1
                if self.calls < 3:
                    return {"error_status": 502, "error_body": None}
                return {"valid": True}
        client = FlakyClient()
        with mock.patch.object(apply.time, "sleep", return_value=None):
            apply.validate(client, [{"model_name": "auto", "config": {}}])
        self.assertEqual(client.calls, 3)


class RoutingClient:
    def __init__(self, rows, answers, settings=None):
        self.rows = rows
        self.answers = list(answers)
        self.settings = settings
        self.posts = []

    def get(self, path):
        if path == "/router/settings" and self.settings is not None:
            return {"current_values": self.settings}
        return {"data": self.rows}

    def post(self, path, body, **kwargs):
        self.posts.append((path, body))
        return self.answers.pop(0)

    def post_with_headers(self, path, body, **kwargs):
        payload = self.post(path, body)
        return payload, payload.pop("_headers", {})


def live_router(tiers, default=None, name="auto"):
    return {
        "model_name": name,
        "model_info": {"id": name, "blocked": False},
        "litellm_params": {"complexity_router_config": {
            "tiers": tiers,
            "default_model": default,
            "classifier_type": "llm",
        }},
    }


class RoutingCheckTest(unittest.TestCase):
    TIERS = {"SIMPLE": ["budget"], "COMPLEX": ["primary"]}

    def test_a_served_tier_member_is_proof_of_dispatch(self):
        client = RoutingClient(
            [live_router(self.TIERS)], [{"model": "budget", "choices": [{"finish_reason": "stop"}]}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")
        self.assertEqual(client.posts[0][1]["model"], "auto")
        self.assertTrue(client.posts[0][1]["cache"]["no-cache"])

    def test_one_router_429_is_partial_and_keeps_the_other_verdict(self):
        # #296 negative test: auto-advisor alone is rate-limited; auto's
        # proven dispatch must survive and the failure must name its router.
        class ByModel(RoutingClient):
            def post(self, path, body, **kwargs):
                self.posts.append((path, body))
                if body["model"] == "auto-advisor":
                    return {"error_status": 429}
                return {"model": "budget", "choices": [{"finish_reason": "stop"}]}

        rows = [live_router(self.TIERS), live_router(self.TIERS, name="auto-advisor")]
        result = apply.routing_check(ByModel(rows, []))
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["ok_routers"], ["auto"])
        self.assertEqual(
            result["failed_routers"],
            [{"router": "auto-advisor", "reason": "unavailable_429"}],
        )

    def test_every_router_failing_is_failed_not_partial(self):
        class AllDown(RoutingClient):
            def post(self, path, body, **kwargs):
                self.posts.append((path, body))
                return {"error_status": 429}

        rows = [live_router(self.TIERS), live_router(self.TIERS, name="auto-advisor")]
        result = apply.routing_check(AllDown(rows, []))
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["ok_routers"], [])
        self.assertEqual(len(result["failed_routers"]), 2)

    def test_classifier_fallback_is_not_proof_of_successful_classification(self):
        """A tier member may answer even though the classifier failed its job."""
        client = RoutingClient(
            [live_router(self.TIERS)],
            [{"model": "budget", "choices": [{"finish_reason": "stop"}],
              "_headers": {"x-litellm-complexity-router-cause": "classifier_fallback"}}],
        )
        result = apply.routing_check(client)
        entry = result["routers"][0]
        self.assertFalse(result["ok"])
        self.assertTrue(entry["dispatch_ok"])
        self.assertFalse(entry["classifier_ok"])
        self.assertEqual(entry["reason"], "classifier_fallback")
        self.assertEqual(entry["served"], "budget")

    def test_an_answer_outside_the_tiers_is_not_a_working_router(self):
        client = RoutingClient([live_router(self.TIERS)], [{"model": "foreign"}])
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "served_outside_tiers")

    def test_a_declared_fallback_of_a_tier_member_is_recorded(self):
        # A member can hand to a group the pool declared as its fallback; that is
        # a routed answer with a path, so it counts and the path is named.
        client = RoutingClient(
            [live_router(self.TIERS)],
            [{"model": "spare", "choices": [{}]}],
            settings={"fallbacks": [{"budget": ["spare"]}]},
        )
        result = apply.routing_check(client)
        entry = result["routers"][0]
        self.assertTrue(result["ok"])
        self.assertEqual(entry["reason"], "member_fallback")
        self.assertEqual(entry["via"], "budget")
        self.assertEqual(entry["tier"], "SIMPLE")

    def test_a_served_model_with_no_fallback_path_stays_outside_the_tiers(self):
        client = RoutingClient(
            [live_router(self.TIERS)],
            [{"model": "foreign"}],
            settings={"fallbacks": [{"budget": ["other"]}]},
        )
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "served_outside_tiers")

    def test_the_declared_default_model_counts_as_inside_the_router(self):
        client = RoutingClient(
            [live_router(self.TIERS, default="fallback")], [{"model": "fallback"}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "default_model")

    def test_video_result_is_not_proof_of_text_tier_default_or_fallback(self):
        video = {"model_name": "video", "model_info": {
            "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}
        for tiers_map, default, settings in (
            ({"SIMPLE": ["video"]}, None, None),
            ({"SIMPLE": ["budget"]}, "video", None),
            ({"SIMPLE": ["budget"]}, None, {"fallbacks": [{"budget": ["video"]}]}),
        ):
            with self.subTest(tiers_map=tiers_map, default=default):
                client = RoutingClient(
                    [live_router(tiers_map, default), video],
                    [{"model": "video", "choices": [{}]}], settings=settings,
                )
                result = apply.routing_check(client)
                self.assertFalse(result["ok"])
                self.assertEqual(result["routers"][0]["reason"], "incompatible_output")

    def test_video_spend_success_is_not_proof_of_text_dispatch(self):
        rows = [live_router({"SIMPLE": ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "video-id", "status": "success",
        }])
        self.assertFalse(result["ok"])

    def test_a_video_tier_member_does_not_answer_the_chat_probe(self):
        # The probe is a /v1/chat/completions request; a VIDEO tier's video
        # member answers a different operation, so a direct answer is not
        # proof of dispatch -- the same standard the non-member fallback uses.
        rows = [live_router({tiers.T_VIDEO: ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"model": "video", "choices": [{}]}])
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "incompatible_output")

    def test_video_spend_success_inside_a_video_tier_is_not_text_evidence(self):
        rows = [live_router({tiers.T_VIDEO: ["video"]}),
                {"model_name": "video", "model_info": {
                    "id": "video-id", "mode": "video_generation"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "video-id", "status": "success",
            "startTime": "2026-12-01T12:00:00+00:00",
        }])
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "unavailable_429")

    def test_a_text_member_of_a_video_tier_still_proves_the_probe(self):
        # The judgment is per operation, not per tier name: a group that
        # answers /v1/chat/completions proves the chat probe even when the
        # configured tier is the VIDEO slot of a stale map.
        rows = [live_router({tiers.T_VIDEO: ["text"]}),
                {"model_name": "text", "model_info": {
                    "id": "text-id"}, "litellm_params": {}}]
        client = RoutingClient(rows, [{"model": "text", "choices": [{}]}])
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])

    MIXED_TEXT = [
        {"model_name": "both", "model_info": {"id": "chat-id"}, "litellm_params": {}},
        {"model_name": "both", "model_info": {"id": "resp-id", "mode": "responses"},
         "litellm_params": {}},
    ]

    def test_a_chat_and_responses_group_proves_the_probe(self):
        # ``plan`` accepts this group as a text tier member; the probe must
        # accept the same group when it answers, not call it mixed output.
        rows = [live_router({"SIMPLE": ["both"]}), *self.MIXED_TEXT]
        client = RoutingClient(rows, [{"model": "both", "choices": [{}],
                                       "_headers": {"x-litellm-model-id": "resp-id"}}])
        result = apply.routing_check(client)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["routers"][0]["reason"], "tier")

    def test_chat_and_responses_spend_success_is_text_evidence(self):
        rows = [live_router({"SIMPLE": ["both"]}), *self.MIXED_TEXT]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "chat-id", "status": "success",
            "startTime": "2026-12-01T12:00:00+00:00",
        }])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["routers"][0]["reason"], "spend_logs")

    def test_a_blocked_video_siblings_success_is_not_text_evidence(self):
        # The group's live family is chat, but the logged success came from
        # its blocked video deployment: that request was a video operation.
        rows = [live_router(self.TIERS),
                {"model_name": "budget", "model_info": {"id": "chat-id"},
                 "litellm_params": {}},
                {"model_name": "budget", "model_info": {
                    "id": "video-id", "mode": "video_generation", "blocked": True},
                 "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "video-id", "status": "success",
            "startTime": "2026-12-01T12:00:00+00:00",
        }])
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "unavailable_429")

    def test_a_failed_request_reports_the_status(self):
        client = RoutingClient(
            [live_router(self.TIERS)], [{"error_status": 503}]
        )
        result = apply.routing_check(client)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "unavailable_503")

    def test_real_traffic_proves_dispatch_when_the_probe_is_rate_limited(self):
        rows = [live_router(self.TIERS),
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "dep-1", "status": "success",
            "startTime": "2026-12-01T12:00:00+00:00",
        }])
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "spend_logs")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")

    def test_failed_traffic_outside_the_tiers_is_not_proof(self):
        rows = [live_router(self.TIERS),
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(rows, [{"error_status": 429}])
        result = apply.routing_check(client, routes=[{
            "model_group": "auto", "model_id": "dep-1", "status": "failure",
        }])
        self.assertFalse(result["ok"])

    def test_the_deployment_id_header_names_the_serving_group(self):
        router = live_router(self.TIERS)
        rows = [router, {"model_name": "budget", "model_info": {"id": "dep-1", "blocked": False},
                         "litellm_params": {}}]
        client = RoutingClient(
            rows,
            [{"model": "auto", "choices": [{}],
              "_headers": {"x-litellm-model-id": "dep-1",
                           "x-litellm-attempted-retries": "0"}}],
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["served"], "budget")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")
        self.assertEqual(result["routers"][0]["retries"], "0")

    def test_a_deployment_listed_under_an_alias_still_counts(self):
        # model_group_alias repeats the same deployment id under a second name,
        # so the served group must be matched against every name of that id.
        router = live_router(self.TIERS)
        rows = [router,
                {"model_name": "budget", "model_info": {"id": "dep-1"},
                 "litellm_params": {}},
                {"model_name": "budget-preview", "model_info": {"id": "dep-1"},
                 "litellm_params": {}}]
        client = RoutingClient(
            rows, [{"model": "auto", "_headers": {"x-litellm-model-id": "dep-1"}}]
        )
        result = apply.routing_check(client)
        self.assertTrue(result["ok"])
        self.assertEqual(result["routers"][0]["served"], "budget")
        self.assertEqual(result["routers"][0]["tier"], "SIMPLE")

    def test_an_unreadable_model_info_is_reported_as_an_error(self):
        class Down:
            def get(self, path):
                return {"error_status": 503}

        self.assertEqual(
            apply.routing_check(Down())["error"], "model_info_503"
        )

    def test_a_tier_map_fallback_router_is_still_probed_without_discovery(self):
        router = live_router({"SIMPLE": ["member"]}, name="smart-pool")
        client = RoutingClient([router], [{"model": "foreign"}])
        from unittest.mock import patch

        with patch.object(apply, "discover_router_names", return_value=set()):
            result = apply.routing_check(client)
        self.assertEqual([call[1]["model"] for call in client.posts], ["smart-pool"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "served_outside_tiers")

    def test_a_malformed_fallback_target_is_not_a_clean_graph(self):
        client = RoutingClient(
            [live_router(self.TIERS)], [], settings={"fallbacks": [{"budget": "not-a-list"}]},
        )
        with self.assertRaisesRegex(RuntimeError, "invalid fallbacks"):
            apply.clear_auto_fallback(client, routers=["auto"])
        self.assertEqual(client.posts, [])

    def test_no_router_configured_is_not_a_pass(self):
        self.assertFalse(apply.routing_check(RoutingClient([], []))["ok"])


class TierIntegrityTest(unittest.TestCase):
    def test_missing_and_blocked_members_are_reported(self):
        rows = [
            live_router({"SIMPLE": ["budget", "ghost"],
                         "COMPLEX": ["blocked"]}, default="budget"),
            {"model_name": "budget", "model_info": {"id": "b", "blocked": False},
             "litellm_params": {}},
            {"model_name": "blocked", "model_info": {"id": "c", "blocked": True},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertFalse(result["ok"])
        self.assertIn("auto: unregistered tier members ['ghost']", result["issues"])
        blocked_issue = next(
            issue for issue in result["issues"] if "blocked tier members" in issue
        )
        self.assertIn("'blocked'", blocked_issue)
        self.assertIn("'ghost'", blocked_issue)

    def test_a_healthy_map_passes(self):
        rows = [
            live_router({"SIMPLE": ["budget"]}, default="budget"),
            # The default path answers without a tier, so it must prove the tool
            # round-trip a tool-bearing request needs.
            {"model_name": "budget",
             "model_info": {"id": "b", "mode": "chat", "blocked": False,
                            "tool_calling": {"status": "supported",
                                             "verified": True}},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertTrue(result["ok"])
        self.assertEqual(result["issues"], [])

    def test_a_tool_unverified_default_is_a_violation(self):
        rows = [
            live_router({"SIMPLE": ["budget"]}, default="budget"),
            {"model_name": "budget",
             "model_info": {"id": "b", "mode": "chat", "blocked": False},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertFalse(result["ok"])
        self.assertIn(
            "auto: default model budget violates the tool contract",
            result["issues"],
        )
        violation = result["routers"]["auto"]["contract_violations"]
        self.assertEqual(violation[0]["tier"], "default")
        self.assertTrue(violation[0]["reasons"][0].startswith("tools_unknown"))

    def test_a_tier_map_is_examined_even_when_discovery_names_no_router(self):
        # An operator label discovery missed still carries a tier map: the
        # static check must inspect it structurally, never pass by silence.
        rows = [
            live_router({"SIMPLE": ["budget", "ghost"]}, name="my-controller"),
            {"model_name": "budget", "model_info": {"id": "b", "blocked": False},
             "litellm_params": {}},
        ]
        result = apply.tier_integrity(rows)
        self.assertFalse(result["ok"])
        self.assertIn(
            "my-controller: unregistered tier members ['ghost']", result["issues"]
        )


class TierFallbackClient:
    def __init__(self, fallbacks):
        self.settings: dict = {"current_values": {"fallbacks": fallbacks}}
        self.posts = []

    def get(self, path):
        return self.settings

    def post(self, path, body):
        self.posts.append((path, body))
        self.settings = {"current_values": body["router_settings"]}
        return {"ok": True}


class AutoFallbackEdgesTest(unittest.TestCase):
    def test_reports_every_managed_router_source(self):
        client = TierFallbackClient([
            {"auto": ["premium"]}, {"auto-security": ["premium"]},
            {"auto-strix": ["premium"]},
            {"leaf": ["other"]},
        ])
        self.assertEqual(
            apply.auto_fallback_edges(client, routers=["auto", "auto-security"]),
            ["auto", "auto-security"],
        )
        self.assertEqual(apply.auto_fallback_edges(client, routers=[]), [])
        self.assertEqual(
            apply.auto_fallback_edges(client, routers=["auto", "auto-strix"]),
            ["auto", "auto-strix"],
        )

    def test_only_a_readable_clean_graph_reports_no_edges(self):
        clean = FallbackClient({"current_values": {"fallbacks": [{"leaf": ["x"]}]}})
        self.assertEqual(apply.auto_fallback_edges(clean), [])
        for response in ({"error_status": 500}, {}, None, {"current_values": []}):
            with self.subTest(response=response):
                client = FallbackClient(response)
                for operation in (apply.auto_fallback_edges, apply.clear_auto_fallback):
                    with self.assertRaisesRegex(RuntimeError, "router settings unavailable"):
                        operation(client)
                self.assertEqual(client.posts, [])


class TierFallbackTest(unittest.TestCase):
    def rows(self, entries):
        deployed = {
            "cheap", "mid", "premium", "old", "outside", "other",
            "solo", "operator-spare",
        }
        deployment_rows = [
            {"model_name": name, "litellm_params": {}, "model_info": {
                "id": f"dep-{name}", "mode": "chat", "blocked": False,
                "max_input_tokens": 200000,
            }}
            for name in sorted(deployed)
        ]
        return [live_router({"SIMPLE": entries}), *deployment_rows]

    def test_every_tier_member_gets_the_next_member_as_a_fallback(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid", "premium"]), apply=True
        )
        self.assertTrue(result["written"])
        self.assertEqual(
            result["added"],
            [
                {"source": "cheap", "target": "mid"},
                {"source": "cheap", "target": "premium"},
                {"source": "mid", "target": "premium"},
            ],
        )
        self.assertEqual(client.posts[0][0], "/config/update")

    def test_an_edge_with_a_missing_deployment_group_is_pruned(self):
        client = TierFallbackClient([{"ghost": ["cheap"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertIn({"source": "ghost", "target": "cheap"}, result["pruned"])
        self.assertTrue(result["written"])
        self.assertNotIn("ghost", [list(entry)[0] for entry in client.settings["current_values"]["fallbacks"]])

    def test_the_last_tier_member_gets_no_wrapping_edge(self):
        # Wrapping to the tier start closes a loop. The last member already has
        # the resort chain ``live.sanitize`` appends to every group.
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertNotIn({"source": "mid", "target": "cheap"}, result["added"])

    def test_a_single_member_tier_gets_no_edge(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, self.rows(["only"]), apply=True)
        self.assertEqual(result["added"], [])

    def test_an_alias_gets_no_handoff_and_loses_its_edge(self):
        # A retired name redirected by ``model_group_alias`` is not a deployment.
        client = TierFallbackClient([{"old-eol": ["cheap"]}])
        client.settings["current_values"]["model_group_alias"] = {"old-eol": "cheap"}
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["old-eol", "cheap"]), apply=True
        )
        self.assertIn({"source": "old-eol", "target": "cheap"}, result["pruned"])
        self.assertEqual(result["added"], [])
        self.assertTrue(result["written"])

    def test_a_blocked_tier_model_is_not_added_as_a_fallback_target(self):
        rows = self.rows(["cheap", "blocked"])
        rows.append({
            "model_name": "cheap",
            "model_info": {"id": "cheap-live", "mode": "chat", "blocked": False},
            "litellm_params": {},
        })
        rows.append({
            "model_name": "blocked",
            "model_info": {"id": "blocked-id", "mode": "chat", "blocked": True},
            "litellm_params": {},
        })
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertEqual(result["added"], [])
        self.assertFalse(client.posts)

    def test_old_tier_handoffs_are_reconciled_to_the_new_plan(self):
        rows = self.rows(["cheap", "mid"])
        previous_tiers = {"auto": {"SIMPLE": [["cheap", "low"], ["old", "low"]]}}
        planned_tiers = {"auto": {"SIMPLE": [("cheap", "low"), ("mid", "low")]}}
        client = TierFallbackClient([{"cheap": ["old", "operator-spare"]}])
        result = apply.ensure_tier_fallbacks(
            client, rows, apply=True, previous_tiers=previous_tiers,
            planned_tiers=planned_tiers,
        )
        self.assertIn({"source": "cheap", "target": "old"}, result["pruned"])
        self.assertIn({"source": "cheap", "target": "mid"}, result["added"])
        self.assertEqual(
            client.posts[0][1]["router_settings"]["fallbacks"],
            [{"cheap": ["operator-spare", "mid"]}],
        )

    def test_an_edge_into_another_request_family_is_pruned(self):
        # LiteLLM does not compare families, so an image group pointed at the
        # chat router is written and then tried: the retry is a 503 about an
        # endpoint the target never served. This pass owns the graph, so this is
        # where the request family of every edge is checked.
        rows = self.rows(["cheap", "mid"])
        rows.append({
            "model_name": "paint",
            "model_info": {"id": "paint", "blocked": False,
                           "mode": "image_generation"},
            "litellm_params": {"model": "openai/paint"},
        })
        client = TierFallbackClient([{"paint": ["auto"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertIn({"source": "paint", "target": "auto"}, result["pruned"])
        self.assertTrue(result["written"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertNotIn("paint", [next(iter(entry)) for entry in written])

    def test_a_tool_chain_cannot_reach_an_unverified_deployment(self):
        # ``toolsrc`` is a tool-tier member and ``mid`` is verified, but ``mid``
        # hands to ``plain``, which is not. LiteLLM applies the failed target's
        # own fallbacks next, so A -> B -> C is one request path: the edge out
        # of B has to be pruned even though B is not itself a tool source.
        verified = {"status": "supported", "verified": True}
        rows = [
            live_router({tiers.T_CODE: ["toolsrc"]}),
            {"model_name": "toolsrc",
             "model_info": {"id": "toolsrc-id", "mode": "chat",
                            "blocked": False, "tool_calling": verified},
             "litellm_params": {}},
            {"model_name": "mid",
             "model_info": {"id": "mid-id", "mode": "chat",
                            "blocked": False, "tool_calling": verified},
             "litellm_params": {}},
            {"model_name": "plain",
             "model_info": {"id": "plain-id", "mode": "chat", "blocked": False},
             "litellm_params": {}},
        ]
        client = TierFallbackClient([{"toolsrc": ["mid"]}, {"mid": ["plain"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertIn({"source": "mid", "target": "plain"}, result["pruned"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertIn({"toolsrc": ["mid"]}, written)

    def test_a_same_family_edge_is_kept(self):
        rows = self.rows(["cheap", "mid"])
        client = TierFallbackClient([{"mid": ["solo"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertEqual(result["pruned"], [])

    def test_video_fallback_from_a_text_group_is_pruned_and_read_back(self):
        rows = self.rows(["cheap", "mid"])
        rows.append(model("video", 200000, mode="video_generation"))
        client = TierFallbackClient([{"cheap": ["video"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertTrue(result["written"])
        self.assertIn({"source": "cheap", "target": "video"}, result["pruned"])
        self.assertEqual(result["lingering"], [])
        written = {
            source: targets
            for entry in client.settings["current_values"]["fallbacks"]
            for source, targets in entry.items()
        }
        self.assertNotIn("video", written.get("cheap", []))

    def test_a_mixed_source_keeps_no_fallback(self):
        rows = self.rows(["cheap", "mid"])
        rows.append(model("cheap", 200000, mode="video_generation"))
        client = TierFallbackClient([{"cheap": ["solo"]}])
        result = apply.ensure_tier_fallbacks(client, rows, apply=True)
        self.assertIn({"source": "cheap", "target": "solo"}, result["pruned"])

    def test_a_failed_readback_is_not_reported_as_written(self):
        class ReadbackFailing(TierFallbackClient):
            reads = 0

            def get(self, path):
                self.reads += 1
                if self.reads > 1:
                    return {"error_status": 503}
                return super().get(path)

        client = ReadbackFailing([])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertFalse(result["written"])
        self.assertEqual(result["error"], "readback_503")

    def test_a_cycle_that_leaves_the_tier_is_still_skipped(self):
        # ``mid`` already reaches ``cheap`` through a group outside the tier, so
        # closing it here would turn a price-equal handoff into a loop across
        # tiers -- which is the shape that produced premium redirects before.
        client = TierFallbackClient([{"mid": ["outside"]}, {"outside": ["cheap"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertNotIn({"source": "cheap", "target": "mid"}, result["added"])

    def test_the_old_wrap_edge_is_replaced_by_the_forward_handoff(self):
        # The wrap-around implementation left ``mid -> cheap``. Keeping it would
        # both close the loop and make ``_reaches`` veto ``cheap -> mid``, so the
        # reverse edge is dropped and the forward one written in the same pass.
        client = TierFallbackClient([{"mid": ["cheap"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertEqual(result["pruned"], [{"source": "mid", "target": "cheap"}])
        self.assertIn({"source": "cheap", "target": "mid"}, result["added"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertEqual(written, [{"cheap": ["mid"]}])

    def test_an_unmeasured_former_member_loses_its_tier_edge(self):
        client = TierFallbackClient([{"cheap": ["unmeasured"]}])
        result = apply.ensure_tier_fallbacks(
            client,
            self.rows(["cheap", "mid"]),
            apply=True,
            exploration_candidates={"unmeasured"},
        )
        self.assertEqual(
            result["pruned"], [{"source": "cheap", "target": "unmeasured"}]
        )
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertNotIn("unmeasured", written[0]["cheap"])

    def test_existing_edges_are_preserved_and_not_duplicated(self):
        client = TierFallbackClient([{"cheap": ["other"]}])
        result = apply.ensure_tier_fallbacks(
            client, self.rows(["cheap", "mid"]), apply=True
        )
        self.assertIn({"source": "cheap", "target": "mid"}, result["added"])
        written = client.posts[0][1]["router_settings"]["fallbacks"]
        self.assertIn({"cheap": ["other", "mid"]}, written)

    def test_a_preview_writes_nothing(self):
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, self.rows(["a", "b"]))
        self.assertEqual(result["added"], [{"source": "a", "target": "b"}])
        self.assertEqual(client.posts, [])

    def test_custom_operator_router_name_is_discovered_structurally(self):
        rows = [
            {
                "model_name": "smart-pool",
                "model_info": {"id": "smart-pool-id"},
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "tiers": {"SIMPLE": ["cheap", "mid"]},
                        "default_model": "cheap",
                        "classifier_type": "llm",
                        "classifier_llm_config": {"model": "cheap"},
                    },
                },
            },
            {
                "model_name": "cheap",
                "model_info": {
                    "id": "cheap-id", "mode": "chat", "max_input_tokens": 200000,
                    "tool_calling": {"status": "supported", "verified": True},
                },
                "litellm_params": {"model": "openai/cheap"},
            },
            {
                "model_name": "mid",
                "model_info": {"id": "mid-id", "mode": "chat", "max_input_tokens": 200000},
                "litellm_params": {"model": "openai/mid"},
            },
        ]
        client = TierFallbackClient([])
        result = apply.ensure_tier_fallbacks(client, rows)
        self.assertEqual(result["added"], [{"source": "cheap", "target": "mid"}])
        integrity = apply.tier_integrity(rows)
        self.assertIn("smart-pool", integrity["routers"])
        self.assertTrue(integrity["ok"])


class RoutingCheckCatalogTest(unittest.TestCase):
    def test_routing_check_uses_the_catalog_to_classify_the_served_group(self):
        # ``video-model`` is registered as chat; only the catalogue says it is a
        # video generator. The router serves it, so the catalogue must decide
        # its family: a video group is not a text tier member.
        rows = [
            {
                "model_name": "auto-router",
                "model_info": {"id": "router-id"},
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "tiers": {"SIMPLE": ["video-model"]},
                        "default_model": "video-model",
                        "classifier_type": "llm",
                        "classifier_llm_config": {"model": "video-model"},
                    },
                },
            },
            {
                "model_name": "video-model",
                "model_info": {"id": "video-id"},
                "litellm_params": {"model": "openai/video-model"},
            },
        ]

        class StubClient:
            def get(self, path):
                if path == "/model/info":
                    return {"data": rows}
                if path == "/router/settings":
                    return {"current_values": {}}
                return {}

            def post_with_headers(self, path, payload):
                return {"model": "video-model"}, {"x-litellm-model-id": "video-id"}

        catalog = {"openai/video-model": {"mode": "video_generation"}}
        result = apply.routing_check(StubClient(), router_names=("auto-router",), catalog=catalog)
        self.assertFalse(result["ok"])
        self.assertEqual(result["routers"][0]["reason"], "incompatible_output")
        plain = apply.routing_check(StubClient(), router_names=("auto-router",))
        self.assertTrue(plain["ok"], plain)


if _HAS_HYPOTHESIS:  # pragma: no cover - hypothesis is a dev dependency

    _RUNGS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

    class EffortSupportPropertyTest(unittest.TestCase):
        @given(
            supports_reasoning=st.booleans(),
            levels=st.one_of(
                st.none(),
                st.lists(st.sampled_from(_RUNGS), unique=True),
            ),
            claimed=st.booleans(),
            flags=st.dictionaries(
                st.sampled_from(sorted(apply.EFFORT_FLAGS.values())),
                st.sampled_from([True, False, None]),
                max_size=len(apply.EFFORT_FLAGS),
            ),
        )
        @settings(max_examples=300)
        def test_effort_support_is_exactly_the_proven_rung_set(
            self, supports_reasoning, levels, claimed, flags
        ):
            """Property: a rung is admitted only when proven (issue #303).

            ``effort_supports`` admits exactly the declared ladder for a
            deployment that claims reasoning support, the rungs proven by
            positive per-rung capability flags when the claim carries no
            ladder, admits nothing when it actively claims the parameter but
            proves no rung, and stays unconstrained for a deployment with no
            claim at all. An unsupported ``reasoning_effort`` value is
            therefore never admitted.
            """
            info = {
                "reasoning_effort_levels": levels,
                "supports_reasoning": supports_reasoning,
                **flags,
            }
            if claimed:
                info["supported_openai_params"] = ["reasoning_effort"]
            rows = [{"model_name": "m", "model_info": info}]
            supports = apply.effort_supports(rows).get("m")
            if supports_reasoning is False:
                expected = set()
            elif levels is not None:
                # An explicit empty ladder is measured negative evidence,
                # not absence: no rung is proven by the ladder itself.
                if not levels:
                    expected = set()
                else:
                    # A non-empty ladder is combined with this deployment's
                    # positive flag evidence before the group intersection
                    # (issue #303): a flag-proven rung the ladder omits still
                    # counts toward this deployment's proven set.
                    expected = set(levels)
                    expected |= {
                        rung
                        for rung, flag in apply.EFFORT_FLAGS.items()
                        if flags.get(flag) is True
                    }
            elif claimed:
                expected = {
                    rung
                    for rung, flag in apply.EFFORT_FLAGS.items()
                    if flags.get(flag) is True
                }
            else:
                expected = None
            if expected is None:
                assert "m" not in apply.effort_supports(rows)
                return
            for rung, flag in apply.EFFORT_FLAGS.items():
                if flags.get(flag) is False:
                    expected.discard(rung)
                elif expected and flags.get(flag) is True:
                    expected.add(rung)
            assert supports == expected, (supports, expected)


if __name__ == "__main__":
    unittest.main()
