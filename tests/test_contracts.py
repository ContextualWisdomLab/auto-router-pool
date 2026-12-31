import json
import unittest

from auto_router_pool import assign, audit, client, contracts, tiers
from auto_router_pool import apply
from auto_router_pool.apply import tier_integrity


def setUpModule():
    """The pool refuses to price a run without a measured mix."""
    assign.set_token_mix({"in": 24.0, "out": 6.0})


def row(name, identifier, mode="chat", **info):
    payload = {"id": identifier, "mode": mode}
    payload.update(info)
    return {"model_name": name, "model_info": payload}


def verified(status="supported"):
    return {"status": status, "verified": True, "method": "tool_roundtrip"}


def ladder(index=50.0):
    return {"high": {"index": index, "in": 1, "out": 1}}


class OutputContractTest(unittest.TestCase):
    def test_a_mixed_alias_is_not_a_text_deployment(self):
        # One group name, two deployments: the runtime can pick the video
        # deployment for a chat request, so the group cannot promise text.
        inventory = contracts.inventory([
            row("mixed", "chat-1"),
            row("mixed", "video-1", mode="video_generation"),
        ])
        reasons = contracts.verdict(contracts.text(), inventory["mixed"])
        self.assertTrue(reasons)
        self.assertTrue(any(item.startswith("output_mismatch:video-1") for item in reasons))

    def test_a_mixed_alias_is_not_a_video_deployment_either(self):
        inventory = contracts.inventory([
            row("mixed", "chat-1"),
            row("mixed", "video-1", mode="video_generation"),
        ])
        reasons = contracts.verdict(
            contracts.media(contracts.VIDEO, contracts.VIDEOS), inventory["mixed"]
        )
        self.assertTrue(any(item.startswith("output_mismatch:chat-1") for item in reasons))

    def test_a_chat_deployment_is_a_text_deployment(self):
        inventory = contracts.inventory([row("plain", "chat-1")])
        self.assertEqual(contracts.verdict(contracts.text(), inventory["plain"]), [])

    def test_image_input_with_text_output_is_a_text_deployment(self):
        inventory = contracts.inventory([
            row(
                "vision", "chat-1",
                supported_endpoints=["/v1/chat/completions"],
                output_modalities=["text"],
                input_modalities=["image", "text"],
            )
        ])
        self.assertEqual(contracts.verdict(contracts.text(), inventory["vision"]), [])

    def test_vision_contract_rejects_chat_only_deployment(self):
        inventory = contracts.inventory([row("plain", "chat-1")])
        reasons = contracts.verdict(contracts.text(vision=True), inventory["plain"])
        self.assertEqual(
            reasons, ["vision_unsupported:chat-1", "input_unknown:chat-1"])

    def test_vision_contract_accepts_image_only_input_modalities(self):
        # input_modalities naming only image is the direct evidence
        # supports_vision reads; the verdict must not then reject the
        # deployment as input_unknown for lacking a parameter token.
        for modalities in (["image"], ["text", "image"]):
            with self.subTest(modalities=modalities):
                inventory = contracts.inventory([
                    row("vision", "chat-1", input_modalities=modalities),
                ])
                self.assertTrue(
                    inventory["vision"]["deployments"][0]["vision"])
                self.assertEqual(
                    contracts.verdict(
                        contracts.text(vision=True), inventory["vision"]),
                    [],
                )

    def test_vision_contract_accepts_explicit_image_parameter(self):
        for key in ("supported_parameters", "supported_openai_params"):
            with self.subTest(key=key):
                inventory = contracts.inventory([row("vision", "chat-1", mode="chat", **{key: ["image"]})])
                self.assertEqual(
                    contracts.verdict(contracts.text(vision=True), inventory["vision"]), []
                )

    def test_image_parameter_counts_when_vision_and_modalities_are_unstated(self):
        # Secondary evidence fills a blank: no flag and no declared input
        # modality, so the explicit ``image`` parameter is what is known.
        for stated in ({}, {"supports_vision": None}, {"input_modalities": []}):
            with self.subTest(stated=stated):
                inventory = contracts.inventory([
                    row("vision", "chat-1", mode="chat", supported_openai_params=["image"], **stated),
                ])
                self.assertTrue(inventory["vision"]["deployments"][0]["vision"])

    def test_explicit_no_vision_declaration_beats_image_parameter(self):
        # Each guard alone must hold the declaration: an explicit ``False`` and
        # a declared text-only input are stronger than a parameter token.
        for stated in (
            {"supports_vision": False, "input_modalities": ["text"]},
            {"supports_vision": False},
            {"input_modalities": ["text"]},
        ):
            with self.subTest(stated=stated):
                inventory = contracts.inventory([
                    row("plain", "chat-1", mode="chat", supported_openai_params=["image"], **stated),
                ])
                # #276: the explicit declaration is now also an
                # input_unsupported verdict, not only vision_unsupported.
                self.assertEqual(
                    contracts.verdict(contracts.text(vision=True), inventory["plain"]),
                    ["vision_unsupported:chat-1", "input_unsupported:chat-1"],
                )

    def test_image_endpoint_parameter_is_not_vision_evidence(self):
        # Beside an image generation or edit endpoint the ``image`` parameter
        # can be that operation's input, so it says nothing about chat input.
        for mode, stated in (
            ("chat", {"supported_endpoints": [contracts.CHAT, contracts.IMAGES]}),
            ("chat", {"supported_endpoints": [contracts.CHAT, "/v1/images/edits"]}),
            ("image_generation", {}),
        ):
            with self.subTest(mode=mode, stated=stated):
                inventory = contracts.inventory([
                    row("mixed", "chat-1", mode=mode,
                        supported_openai_params=["image"], **stated),
                ])
                self.assertFalse(inventory["mixed"]["deployments"][0]["vision"])

    def test_image_parameter_needs_a_chat_operation_and_no_image_mode(self):
        # ``image_edit`` is a real mode in the engine's price map but has no
        # operation mapping. Its ``image`` parameter is the edit input, and a
        # non-chat operation has no chat image input to prove either.
        for mode, stated in (
            ("image_edit", {}),
            ("IMAGE_EDIT", {"supported_endpoints": [contracts.CHAT]}),
            ("audio_transcription", {}),
        ):
            with self.subTest(mode=mode, stated=stated):
                inventory = contracts.inventory([
                    row("edit", "edit-1", mode=mode,
                        supported_parameters=["image"], **stated),
                ])
                self.assertFalse(inventory["edit"]["deployments"][0]["vision"])
                reasons = contracts.verdict(contracts.text(vision=True), inventory["edit"])
                assert reasons is not None
                self.assertIn("vision_unsupported:edit-1", reasons)

    def test_vision_tier_excludes_explicit_no_vision_despite_image_parameter(self):
        # The same row shape with the declaration removed is admitted, so the
        # exclusion is the vision contract and not the floor or the ladder.
        cases = {
            "declared": {"supports_vision": False, "input_modalities": ["text"]},
            "unstated": {},
        }
        for label, stated in cases.items():
            with self.subTest(label=label):
                inventory = contracts.inventory([
                    row("m", "chat-1", mode="chat", supported_openai_params=["image"], **stated),
                ])
                gaps = []
                built = tiers.derived_tiers(
                    "auto",
                    {tiers.T_VISION: [("m", "high")]},
                    {"m": ladder(60.0)},
                    {"primary": 50.0},
                    {"in": 24.0, "out": 6.0},
                    lambda tier, model: True,
                    gaps=gaps,
                    evidence=inventory,
                )
                if label == "declared":
                    self.assertNotIn(tiers.T_VISION, built)
                    self.assertEqual(
                        gaps[0]["contract_rejected"][0]["reasons"],
                        ["vision_unsupported:chat-1", "input_unsupported:chat-1"],
                    )
                else:
                    self.assertEqual(built[tiers.T_VISION], [("m", "high")])
                    self.assertEqual(gaps, [])

    def test_vision_contract_ignores_parameters_without_image(self):
        inventory = contracts.inventory([
            row("plain", "chat-1", supported_parameters=["tools", "temperature"]),
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(vision=True), inventory["plain"]),
            ["vision_unsupported:chat-1", "input_unknown:chat-1"],
        )

    def test_vision_contract_accepts_vision_deployment(self):
        inventory = contracts.inventory([
            row("vision", "chat-1", supports_vision=True,
                supported_parameters=["image"]),
        ])
        self.assertEqual(contracts.verdict(contracts.text(vision=True), inventory["vision"]), [])

    def test_vision_contract_accepts_declared_supports_vision(self):
        # #276: supports_vision=True on a chat deployment is the declared
        # image-input evidence the catalogue publishes; no registration
        # path writes an image token, so requiring the token left the
        # vision tier unpublished.
        inventory = contracts.inventory([
            row("vision", "chat-1", supports_vision=True),
        ])
        reasons = contracts.verdict(contracts.text(vision=True), inventory["vision"])
        self.assertEqual(reasons, [])

    def test_missing_input_evidence_is_unknown_not_a_pass(self):
        evidence = {"deployments": [{
            "deployment": "chat-1", "blocked": False, "vision": True,
            "operations": {contracts.CHAT: {"output": "text", "conflict": False}},
            "tools": "unknown",
        }]}
        for contract in (contracts.text(input=contracts.IMAGE),
                         contracts.text(vision=True)):
            self.assertEqual(
                contracts.verdict(contract, evidence), ["input_unknown:chat-1"])

    def test_an_ambiguous_chat_output_is_not_a_text_deployment(self):
        inventory = contracts.inventory([
            row("ambiguous", "chat-1", output_modalities=["text", "image"])
        ])
        reasons = contracts.verdict(contracts.text(), inventory["ambiguous"])
        self.assertTrue(any("output_mismatch" in item for item in reasons))

    def test_a_group_with_no_deployment_evidence_is_unknown(self):
        reasons = contracts.verdict(contracts.text(), {"deployments": []})
        self.assertEqual(reasons, ["no_deployment_evidence"])

    def test_an_unaudited_group_does_not_pass_an_active_contract(self):
        # ``None`` evidence means the group has no inventory entry at all, not
        # that no contract applies. Callers without any inventory skip the
        # check before asking; here the inventory exists and this row is absent.
        self.assertEqual(
            contracts.verdict(contracts.text(), None),
            ["no_deployment_evidence"],
        )
        self.assertIsNone(contracts.verdict(None, None))

    def test_a_blocked_deployment_does_not_veto_the_group(self):
        inventory = contracts.inventory([
            row("plain", "chat-1"),
            row("plain", "video-1", mode="video_generation", blocked=True),
        ])
        self.assertEqual(contracts.verdict(contracts.text(), inventory["plain"]), [])


class ToolContractTest(unittest.TestCase):
    def test_an_advertised_flag_is_not_admitted_for_tool_contract(self):
        # The deployment round-trip was never observed, but the model card
        # affirmatively advertises function calling. That resolves the row at
        # the advertised level; it is not reported as a verified round-trip.
        inventory = contracts.inventory([
            row("flag", "chat-1", supports_function_calling=True)
        ])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["flag"])
        self.assertEqual(reasons, ["tools_unknown:chat-1"])
        self.assertEqual(
            inventory["flag"]["deployments"][0]["tool_evidence"],
            contracts.ADVERTISED,
        )
        self.assertEqual(
            contracts.group_tool_evidence(inventory["flag"]), contracts.ADVERTISED
        )

    def test_a_directory_only_claim_is_excluded_as_unknown_with_its_claim(self):
        """A directory claim alone yields ``tools_unknown`` but keeps its sources.

        docs/capability-contracts.md states the reason for an advertised-only
        deployment; this pins it to the verdict code, which has no separate
        ``tools_advertised`` reason.
        """
        claim = {
            "status": "supported",
            "verified": False,
            "sources": ["openrouter", "models.dev"],
            "checked_at": "2026-12-01T00:00:00Z",
        }
        inventory = contracts.inventory([
            row("dir", "chat-1", tool_calling_advertised=claim)
        ])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["dir"])
        self.assertEqual(reasons, ["tools_unknown:chat-1"])
        entry = inventory["dir"]["deployments"][0]
        self.assertEqual(entry["tool_evidence"], contracts.ADVERTISED)
        self.assertEqual(entry["tool_claim"]["sources"], ["models.dev", "openrouter"])

    def test_a_verified_round_trip_is_supported(self):
        inventory = contracts.inventory([
            row("tools", "chat-1", tool_calling=verified())
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(tools=True), inventory["tools"]), []
        )

    def test_an_unsupported_verification_is_excluded(self):
        inventory = contracts.inventory([
            row("no-tools", "chat-1", tool_calling=verified("unsupported"))
        ])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["no-tools"])
        self.assertEqual(reasons, ["tools_unsupported:chat-1"])

    def test_plain_text_tier_does_not_require_tools(self):
        inventory = contracts.inventory([row("plain", "chat-1")])
        self.assertEqual(contracts.verdict(contracts.text(), inventory["plain"]), [])

    def test_one_unverified_sibling_vetoes_the_group(self):
        inventory = contracts.inventory([
            row("mixed", "good", tool_calling=verified()),
            row("mixed", "bad"),
        ])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["mixed"])
        self.assertEqual(reasons, ["tools_unknown:bad"])


class ReasoningContractTest(unittest.TestCase):
    def test_reasoning_requirement_requires_every_live_deployment(self):
        inventory = contracts.inventory([
            row("mixed", "yes", supports_reasoning=True),
            row("mixed", "unknown"),
        ])
        reasons = contracts.verdict(
            contracts.text(reasoning=True), inventory["mixed"]
        )
        assert reasons is not None
        self.assertTrue(any(
            item.startswith("reasoning_unknown:unknown") for item in reasons
        ))

    def test_explicit_reasoning_false_is_a_measured_negative(self):
        inventory = contracts.inventory([
            row("no", "no-1", supports_reasoning=False),
        ])
        self.assertEqual(
            contracts.verdict(contracts.text(reasoning=True), inventory["no"]),
            ["reasoning_unsupported:no-1"],
        )

    def test_reasoning_is_not_required_by_quality_only_text_contract(self):
        inventory = contracts.inventory([row("plain", "chat-1")])
        self.assertEqual(contracts.verdict(contracts.text(), inventory["plain"]), [])


class SolverConstraintTest(unittest.TestCase):
    def test_reasoning_tier_rejects_cheaper_high_score_model_without_capability(self):
        ladders = {
            "capable": {"high": {"index": 50.0, "in": 10, "out": 10}},
            "cheap": {"high": {"index": 99.0, "in": 1, "out": 1}},
        }
        inventory = contracts.inventory([
            row("capable", "capable-1", tool_calling=verified(),
                supports_reasoning=True),
            row("cheap", "cheap-1", tool_calling=verified()),
        ])
        gaps = []
        built = tiers.derived_tiers(
            "auto-classify",
            {"REASONING": [("cheap", "high"), ("capable", "high")]},
            ladders, {"premium": 40.0}, {"in": 24.0, "out": 6.0},
            lambda tier, model: True, gaps=gaps, evidence=inventory,
        )
        self.assertEqual(built["REASONING"], [("capable", "high")])
        reasons = contracts.verdict(
            tiers.tier_contract("auto-classify", "REASONING"), inventory["cheap"],
        )
        assert reasons is not None
        self.assertTrue(any(
            reason.startswith("reasoning_unknown") for reason in reasons
        ))

    def test_an_incompatible_cheaper_higher_scoring_model_is_not_placed(self):
        # The video deployment is cheaper and scores higher, but it cannot
        # return text. It must not set the frontier floor either.
        ladders = {"chat": ladder(10.0), "video": ladder(99.0)}
        inventory = contracts.inventory([
            row("chat", "chat-1"),
            row("video", "video-1", mode="video_generation"),
        ])
        contract = contracts.text()
        admit = lambda model: contracts.verdict(contract, inventory.get(model))
        placed = assign.place(["chat", "video"], ladders, admit=admit)
        self.assertEqual([model for model, _, _ in placed["entries"]], ["chat"])
        self.assertEqual(placed["target"], 10.0)
        self.assertEqual([item["model"] for item in placed["excluded"]], ["video"])

    def test_no_compatible_candidate_leaves_an_explicit_gap(self):
        # Every deployment requires a tool round-trip that no one verified, so
        # the tool tier is withheld with the reasons instead of publishing a
        # degraded no-tool answer.
        ladders = {"plain": ladder(60.0)}
        inventory = contracts.inventory([row("plain", "chat-1")])
        gaps = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: [("plain", "high")]},
            ladders,
            {"primary": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
        )
        self.assertNotIn(tiers.T_CODE, built)
        self.assertEqual(gaps[0]["reason"], "no candidate satisfies output/tool contract and floor")
        self.assertEqual(gaps[0]["contract_rejected"][0]["model"], "plain")
        self.assertTrue(
            gaps[0]["contract_rejected"][0]["reasons"][0].startswith("tools_unknown")
        )

    def test_an_unverified_cheaper_higher_scoring_model_loses_a_tool_tier(self):
        # The cheap model is cheaper and scores 49 points higher, but its tool
        # support is unknown. Cost and score cannot buy the tool row.
        ladders = {
            "verified": {"high": {"index": 50.0, "in": 10, "out": 10}},
            "cheap": {"high": {"index": 99.0, "in": 1, "out": 1}},
        }
        inventory = contracts.inventory([
            row("verified", "v-1", tool_calling=verified()),
            row("cheap", "c-1"),
        ])
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: [("cheap", "high"), ("verified", "high")]},
            ladders,
            {"primary": 40.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            evidence=inventory,
        )
        self.assertEqual(built[tiers.T_CODE], [("verified", "high")])

    def test_a_dedicated_plain_text_tier_keeps_a_text_only_model(self):
        # A tier that is not a fallback destination only has to answer text, so
        # a model with no tool round-trip stays eligible. This is the tier
        # auto-advisor's SIMPLE band serves; `auto`'s catch-all is different
        # because every failed tool request is retried there.
        ladders = {"plain": ladder(60.0)}
        inventory = contracts.inventory([row("plain", "chat-1")])
        gaps = []
        built = tiers.derived_tiers(
            "auto-advisor",
            {"SIMPLE": [("plain", "high")]},
            ladders,
            {"budget": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
        )
        self.assertEqual(built["SIMPLE"], [("plain", "high")])
        self.assertEqual(gaps, [])

    def test_the_router_fallback_tier_requires_tools(self):
        # T_CHAT is `auto`'s fallback_tier. A tool-bearing request whose own
        # tier failed is retried there, so a text-only model may not hold it
        # even though it would qualify for a dedicated text tier.
        ladders = {"plain": ladder(60.0)}
        inventory = contracts.inventory([row("plain", "chat-1")])
        gaps = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CHAT: [("plain", "high")]},
            ladders,
            {"budget": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
        )
        self.assertNotIn(tiers.T_CHAT, built)
        self.assertEqual(
            gaps[0]["reason"],
            "no candidate satisfies output/tool contract and floor",
        )
        self.assertEqual(gaps[0]["contract_rejected"][0]["model"], "plain")

    def test_an_incompatible_anchor_may_not_set_the_floor(self):
        # The LP role that anchors the tier happens to be a model its own
        # contract rejects. Its measurement must not raise the bar the
        # compatible candidates are then measured against, so the tier is
        # withheld with the anchor named instead of certifying a bad floor.
        ladders = {
            "chat": ladder(60.0),
            "video": ladder(99.0),
        }
        inventory = contracts.inventory([
            row("chat", "chat-1"),
            row("video", "video-1", mode="video_generation"),
        ])
        gaps = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: [("chat", "high"), ("video", "high")]},
            ladders,
            {"primary": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
            anchors={"primary": "video"},
        )
        self.assertNotIn(tiers.T_CODE, built)
        self.assertEqual(gaps[0]["anchor"], "video")
        self.assertEqual(gaps[0]["reason"], "the anchor model violates the tier contract")

    def test_a_vision_gap_in_the_anchor_does_not_withhold_the_vision_tier(self):
        # #276: the live primary anchor declared no vision, and the whole
        # vision tier was withheld even though a declared-vision candidate
        # was measured. The anchor's floor still applies; membership is
        # judged per candidate.
        ladders = {"eye": ladder(60.0), "plain": ladder(55.0)}
        inventory = contracts.inventory([
            row("eye", "eye-1", supports_vision=True),
            row("plain", "plain-1"),
        ])
        gaps = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_VISION: [("eye", "high")]},
            ladders,
            {"primary": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
            anchors={"primary": "plain"},
        )
        self.assertIn(tiers.T_VISION, built)
        self.assertEqual([model for model, _ in built[tiers.T_VISION]], ["eye"])

    def test_a_verified_unsupported_roundtrip_beats_the_model_card(self):
        inventory = contracts.inventory([
            row(
                "card", "chat-1",
                supports_function_calling=True,
                tool_calling=verified("unsupported"),
            ),
        ])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["card"])
        self.assertTrue(any(item.startswith("tools_unsupported") for item in reasons))
        self.assertEqual(
            contracts.group_tool_evidence(inventory["card"]),
            contracts.UNSUPPORTED,
        )

    def test_an_unadvertised_unknown_tool_capability_is_still_rejected(self):
        inventory = contracts.inventory([row("plain", "chat-1")])
        reasons = contracts.verdict(contracts.text(tools=True), inventory["plain"])
        self.assertTrue(any(item.startswith("tools_unknown") for item in reasons))
        self.assertEqual(
            contracts.group_tool_evidence(inventory["plain"]), contracts.UNKNOWN
        )

    def test_a_declared_only_receipt_keeps_a_verified_unsupported_record(self):
        # A declared-only audit has no new cell evidence, but the row's earlier
        # verified record is still stronger than the model card. The card must
        # not turn an unsupported deployment back on in the projection.
        receipt = audit.run(
            [
                row(
                    "card", "chat-1",
                    supports_function_calling=True,
                    tool_calling=verified("unsupported"),
                ),
            ],
            declared_only=True,
        )
        evidence = audit.evidence(receipt)
        deployment = evidence["card"]["deployments"][0]
        self.assertEqual(deployment["tool_evidence"], contracts.UNSUPPORTED)
        reasons = contracts.verdict(contracts.text(tools=True), evidence["card"])
        self.assertTrue(any(item.startswith("tools_unsupported") for item in reasons))

    def test_a_tier_rejects_a_member_with_only_model_card_evidence(self):
        ladders = {"card": ladder(60.0)}
        inventory = contracts.inventory([
            row("card", "chat-1", supports_function_calling=True),
        ])
        constraints = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: []},
            ladders,
            {"primary": 55.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=[],
            evidence=inventory,
            constraints=constraints,
        )
        self.assertNotIn(tiers.T_CODE, built)
        self.assertEqual(constraints[0]["members"][0]["reasons"], ["tools_unknown:chat-1"])

    def test_a_placed_frontier_rejects_advertised_tool_evidence(self):
        # FRONTIER is placed by ``_top`` and never enters ``derived_tiers``, so
        # the receipt pass must read the final tier map, not only floored tiers.
        ladders = {
            "premium": ladder(90.0),
            "primary": ladder(80.0),
            "runner_up": ladder(70.0),
            "budget": ladder(60.0),
        }
        inventory = contracts.inventory([
            row(name, name + "-1", supports_function_calling=True,
                supports_reasoning=True)
            for name in ladders
        ])
        constraints = []
        built = tiers.routers(
            "primary", "premium", "budget", "runner_up", (),
            ladders=ladders,
            gaps=[],
            evidence=inventory,
            constraints=constraints,
        )
        self.assertNotIn(tiers.FRONTIER, built["auto"])
        self.assertFalse([
            item for item in constraints
            if item.get("router") == "auto" and item.get("tier") == tiers.FRONTIER
        ])
        # With verified tool support, FRONTIER is placed with premium.
        verified_inventory = contracts.inventory([
            row(name, name + "-1", tool_calling=verified(), supports_reasoning=True)
            for name in ladders
        ])
        built_verified = tiers.routers(
            "primary", "premium", "budget", "runner_up", (),
            ladders=ladders,
            gaps=[],
            evidence=verified_inventory,
            constraints=[],
        )
        self.assertEqual(
            [name for name, _ in built_verified["auto"].get(tiers.FRONTIER, [])],
            ["premium"],
        )

    def test_a_tool_blind_anchor_does_not_withhold_a_tool_tier(self):
        # The role anchor is a chat model whose tool round-trip was never
        # verified. Its quality vector is still a valid floor for a tool tier;
        # only its own membership is barred. Withholding the tier here removed
        # every compatible, measured candidate from routing.
        ladders = {"plain": ladder(60.0), "armed": ladder(58.0)}
        inventory = contracts.inventory([
            row("plain", "chat-1"),
            row("armed", "chat-2", tool_calling=verified()),
        ])
        constraints = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: []},
            ladders,
            {"primary": 58.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=[],
            evidence=inventory,
            anchors={"primary": "plain"},
            constraints=constraints,
        )
        # The tool-capable candidate is published, and the tool-blind anchor is
        # rejected by the same per-candidate admission program.
        self.assertEqual(
            [model for model, _ in built[tiers.T_CODE]], ["armed"]
        )
        receipt = constraints[0]
        self.assertTrue(receipt["feasible"])
        self.assertEqual(receipt["anchor_contract"]["model"], "plain")
        self.assertTrue(
            receipt["anchor_contract"]["reasons"][0].startswith("tools_")
        )
        plain = [
            member for member in receipt["members"]
            if member["model"] == "plain"
        ][0]
        self.assertFalse(plain["admitted"])
        self.assertEqual(plain["reason"], "contract")

    def test_an_output_mismatched_anchor_still_withholds_the_tier(self):
        # A video deployment's index is not a code measurement. The tool case
        # above is not a licence to anchor every tier on any contract failure.
        ladders = {"chat": ladder(60.0), "video": ladder(99.0)}
        inventory = contracts.inventory([
            row("chat", "chat-1", tool_calling=verified()),
            row("video", "video-1", mode="video_generation"),
        ])
        gaps = []
        built = tiers.derived_tiers(
            "auto",
            {tiers.T_CODE: []},
            ladders,
            {"primary": 50.0},
            {"in": 24.0, "out": 6.0},
            lambda tier, model: True,
            gaps=gaps,
            evidence=inventory,
            anchors={"primary": "video"},
        )
        self.assertNotIn(tiers.T_CODE, built)
        self.assertEqual(
            gaps[0]["reason"], "the anchor model violates the tier contract"
        )

    def test_a_media_tier_never_accepts_a_chat_deployment(self):
        built = tiers._enforce_contracts(
            "auto",
            {tiers.T_IMAGE: [("chat", "high"), ("painter", None)]},
            contracts.inventory([
                row("chat", "chat-1"),
                row("painter", "image-1", mode="image_generation"),
            ]),
        )
        self.assertEqual(built[tiers.T_IMAGE], [("painter", None)])

    def test_tier_integrity_flags_a_live_contract_violation(self):
        rows = [
            row("mixed", "chat-1"),
            {
                "model_name": "auto",
                "litellm_params": {
                    "complexity_router_config": {
                        "tiers": {tiers.T_CODE: ["mixed"]},
                    }
                },
                "model_info": {"mode": "chat"},
            },
        ]
        report = tier_integrity(rows, ("auto",))
        self.assertFalse(report["ok"])
        self.assertTrue(
            any("output/tool contract" in issue for issue in report["issues"])
        )
        self.assertEqual(
            report["routers"]["auto"]["contract_violations"][0]["model"], "mixed"
        )



class ToolRoundtripProbeTest(unittest.TestCase):
    class Server:
        """A deterministic stub of chat completions with one tool."""

        def __init__(self, first=None, final=None):
            self.first = first or {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": client.TOOL_PROBE_NAME,
                                "arguments": json.dumps(
                                    {"nonce": client.TOOL_PROBE_NONCE}
                                ),
                            },
                        }],
                    }
                }]
            }
            self.final = final or {
                "choices": [{"message": {"role": "assistant", "content": "done"}}]
            }
            self.posts = []

        def post(self, path, body, timeout=None):
            self.posts.append(body)
            return self.first if len(self.posts) == 1 else self.final

    def test_a_full_roundtrip_is_verified_supported(self):
        server = self.Server()
        record = client.probe_tool_roundtrip(server, "model")
        self.assertEqual(record["status"], "supported")
        self.assertTrue(record["verified"])
        # The result is supplied under the same call identity the model used.
        tool_message = server.posts[1]["messages"][-1]
        self.assertEqual(tool_message["tool_call_id"], "call-1")
        self.assertEqual(tool_message["role"], "tool")

    def test_a_plain_text_answer_is_unproven_not_unsupported(self):
        # The adapter accepted the tools field; the model simply did not emit a
        # call. Calling that "unsupported" dropped free models from every tool
        # tier on a behavioural miss, not an API rejection.
        server = self.Server(first={
            "choices": [{"message": {"role": "assistant", "content": "I would call it."}}]
        })
        record = client.probe_tool_roundtrip(server, "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["reason"], "no_tool_call")
        self.assertEqual(record["cause"], "behaviour_unproven")
        self.assertEqual(record["attempts"],
                         list(client.TOOL_PROBE_METHODS))

    def test_a_wrong_argument_is_unproven_not_a_denial(self):
        server = self.Server(first={
            "choices": [{"message": {"tool_calls": [{
                "id": "call-1",
                "function": {
                    "name": client.TOOL_PROBE_NAME,
                    "arguments": json.dumps({"nonce": "wrong"}),
                },
            }]}}]
        })
        record = client.probe_tool_roundtrip(server, "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["reason"], "bad_arguments")

    def test_a_key_budget_error_is_not_a_capability_verdict(self):
        # LiteLLM returns a spent key budget as an ordinary 400/422 body. Storing
        # "unsupported" would drop a tool-capable deployment from every tool
        # tier, so an unattributable budget failure stays unknown.
        class Server:
            def post(self, path, body, timeout=None):
                return {
                    "error_status": 400,
                    "error_body": {"error": {"message": "Budget has been exceeded"}},
                }

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["reason"], "budget_exceeded")

    def test_a_litellm_block_condition_is_not_a_tool_denial(self):
        # LiteLLM's own "no healthy deployments" 400 is router state. Storing
        # it as unsupported would strip a capable group from tool tiers, and
        # it must never read as a withdrawal either.
        class Server:
            calls = 0

            def post(self, path, body, timeout=None):
                Server.calls += 1
                return {
                    "error_status": 400,
                    "error_body": {"error": {"message": (
                        "You passed in model=m. There are no healthy "
                        "deployments for this model"
                    )}},
                }

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["reason"], "litellm_block_condition")
        self.assertEqual(Server.calls, 1)

    def test_a_model_gone_400_is_unknown_with_model_not_found(self):
        class Server:
            def post(self, path, body, timeout=None):
                return {
                    "error_status": 400,
                    "error_body": {"error": {
                        "message": "unknown provider for model grok-3",
                        "code": "model_not_found",
                    }},
                }

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertEqual(record["reason"], "http_400")
        self.assertEqual(record["cause"], "model_not_found")

    def test_a_malformed_message_is_unknown_not_a_crash(self):
        class Server:
            def post(self, path, body, timeout=None):
                return {"choices": [{"message": "bad"}]}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["reason"], "malformed_response")

    def test_a_malformed_tool_call_entry_is_unknown(self):
        class Server:
            def post(self, path, body, timeout=None):
                return {"choices": [{"message": {"tool_calls": ["bad"]}}]}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["reason"], "malformed_response")

    def test_a_validation_error_is_a_verified_negative(self):
        class Server:
            def post(self, path, body, timeout=None):
                return {"error_status": 400}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unsupported")
        self.assertTrue(record["verified"])

    def test_a_rate_limit_leaves_the_status_unknown(self):
        class Server:
            def post(self, path, body, timeout=None):
                return {"error_status": 429}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])

    def test_a_transport_failure_does_not_crash_the_classifier(self):
        # The transport reports a connection failure as the string sentinel
        # "unreachable"; coercing it with int() raised ValueError and lost the
        # probe's evidence.
        class Server:
            def post(self, path, body, timeout=None):
                return {"error_status": "unreachable"}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "unknown")
        self.assertFalse(record["verified"])
        self.assertEqual(record["cause"], "http_unreachable")

    def test_a_rejected_method_falls_through_to_the_next(self):
        # A provider can refuse a named tool_choice and still accept
        # ``tool_choice: "required"``. One rejected shape is not a denial.
        class Server:
            def __init__(self):
                self.posts = []

            def post(self, path, body, timeout=None):
                self.posts.append(body)
                if len(self.posts) == 1:
                    return {"error_status": 400, "error_body": {"error": {
                        "message": "tool_choice function is not supported"}}}
                if len(self.posts) == 2:
                    return {"choices": [{"message": {"tool_calls": [{
                        "id": "call-1",
                        "function": {
                            "name": client.TOOL_PROBE_NAME,
                            "arguments": json.dumps(
                                {"nonce": client.TOOL_PROBE_NONCE}),
                        },
                    }]}}]}
                return {"choices": [{"message": {"content": "done"}}]}

        record = client.probe_tool_roundtrip(Server(), "model")
        self.assertEqual(record["status"], "supported")
        self.assertTrue(record["verified"])
        self.assertEqual(record["probe_method"], "required")
        self.assertEqual(record["attempts"], ["forced", "required"])

    def test_a_tool_specialist_proves_itself_on_the_call(self):
        # scaledown/toolcall is a constrained decoder: it always returns a call
        # and may leave the follow-up empty. Requiring prose would reverse its
        # documented contract.
        class Server:
            def post(self, path, body, timeout=None):
                return {"choices": [{"message": {"tool_calls": [{
                    "id": "call-1",
                    "function": {
                        "name": client.TOOL_PROBE_NAME,
                        "arguments": json.dumps(
                            {"nonce": client.TOOL_PROBE_NONCE}),
                    },
                }], "content": None}}]}

        record = client.probe_tool_roundtrip(
            Server(), "openrouter/scaledown/toolcall")
        self.assertEqual(record["status"], "supported")
        self.assertTrue(record["verified"])
        self.assertEqual(record["reason"], "tool_specialist")
        self.assertFalse(record["roundtrip"])

    def test_an_unreachable_probe_carries_the_blocker(self):
        # A status alone cannot tell an operator what to fix: an expired
        # credential and a spent balance both answer 5xx/429.
        cases = {
            "auth_unavailable: no auth available (providers=cursor)":
                ("http_503", "auth_unavailable"),
            "insufficient_credits: no available platform credits":
                ("http_429", "credits_exhausted"),
            "usage_limit_reached: the usage limit has been reached":
                ("http_429", "usage_limit"),
            "rate limit exceeded, try again":
                ("http_429", "rate_limited"),
            "upstream exploded":
                ("http_500", "http_500"),
        }
        for message, (reason, cause) in cases.items():
            server = type("Server", (), {"post":
                lambda self, path, body, timeout=None, _m=message: {
                    "error_status": int(reason.split("_")[-1]),
                    "error_body": {"error": {"message": _m}},
                },
            })()
            record = client.probe_tool_roundtrip(server, "model")
            self.assertEqual(record["reason"], reason, message)
            self.assertEqual(record["cause"], cause, message)


class FallbackContractTest(unittest.TestCase):
    class Client:
        def __init__(self):
            self.settings = {"current_values": {"fallbacks": []}}
            self.posts = []

        def get(self, path):
            return self.settings

        def post(self, path, body):
            self.posts.append((path, body))
            self.settings = {"current_values": body["router_settings"]}
            return {"ok": True}

    def rows(self):
        return [
            {
                "model_name": "auto",
                "model_info": {"id": "auto", "blocked": False},
                "litellm_params": {
                    "complexity_router_config": {
                        "tiers": {tiers.T_CODE: ["tool", "plain", "tool2"]},
                        "classifier_type": "llm",
                    }
                },
            },
            row("tool", "tool-1", tool_calling=verified()),
            row("plain", "plain-1"),
            row("tool2", "tool2-1", tool_calling=verified()),
        ]

    def test_a_tool_required_source_does_not_hand_to_an_unverified_target(self):
        client = self.Client()
        result = apply.ensure_tier_fallbacks(client, self.rows(), apply=True)
        pairs = [(item["source"], item["target"]) for item in result["added"]]
        self.assertIn(("tool", "tool2"), pairs)
        self.assertNotIn(("tool", "plain"), pairs)
        self.assertNotIn(("tool2", "plain"), pairs)

    def test_transitive_tool_fallback_prunes_existing_card_only_sibling(self):
        gateway = self.Client()
        gateway.settings["current_values"]["fallbacks"] = [
            {"tool": ["tool2"]}, {"tool2": ["mixed"]},
        ]
        rows = self.rows()
        rows[0]["litellm_params"]["complexity_router_config"]["tiers"][tiers.T_CODE] = ["tool"]
        rows += [
            row("mixed", "verified-mixed", tool_calling=verified()),
            row("mixed", "card-mixed", supports_function_calling=True),
        ]
        result = apply.ensure_tier_fallbacks(gateway, rows, apply=True)
        self.assertIn({"source": "tool2", "target": "mixed"}, result["pruned"])
        self.assertIn({"tool": ["tool2"]}, gateway.settings["current_values"]["fallbacks"])




class TextContractPositionalArgsTest(unittest.TestCase):
    def test_fourth_positional_argument_remains_reasoning(self):
        contract = contracts.text(True, contracts.CHAT, contracts.CONTRACT_VERSION, True)
        self.assertTrue(contract["reasoning"])
        self.assertFalse(contract["vision"])


class ImageInputContractTest(unittest.TestCase):
    """Regression tests for the ``input=IMAGE`` deployment contract.

    These tests confirm that image-input support requires explicit evidence
    (``image`` token in ``supported_parameters`` or
    ``supported_openai_params``) together with a chat endpoint, and that
    ``supports_vision`` alone is insufficient.
    """

    def test_image_input_accepted_with_explicit_parameter_evidence(self):
        """Explicit ``image`` token in ``supported_parameters`` + chat endpoint → supported."""
        row_data = {
            "model_name": "test-image-supported",
            "model_info": {"id": "test-image-supported", "mode": "chat", "supported_parameters": ["image"]},
        }
        inventory = contracts.inventory([row_data])
        rid = list(inventory.keys())[0]
        reasons = contracts.verdict(contracts.text(input="image"), inventory[rid])
        self.assertEqual(reasons, [], f"Expected no reasons, got {reasons}")

    def test_supports_vision_alone_is_image_input(self):
        """#276: declared ``supports_vision`` on chat is image-input evidence."""
        row_data = {
            "model_name": "test-vision-only",
            "model_info": {"id": "test-vision-only", "mode": "chat", "supports_vision": True},
        }
        inventory = contracts.inventory([row_data])
        rid = list(inventory.keys())[0]
        reasons = contracts.verdict(contracts.text(input="image"), inventory[rid])
        self.assertEqual(reasons, [])

    def test_image_input_unsupported_on_endpoint_mismatch(self):
        """No chat endpoint (image generation only) → ``input_unsupported``."""
        row_data = {
            "model_name": "test-img-gen",
            "model_info": {"id": "test-img-gen", "mode": "image_generation", "supported_parameters": ["image"]},
        }
        inventory = contracts.inventory([row_data])
        rid = list(inventory.keys())[0]
        reasons = contracts.verdict(contracts.text(input="image"), inventory[rid])
        self.assertIn("input_unsupported:test-img-gen", reasons)

    def test_scalar_input_modalities_is_vision_evidence(self):
        """input_modalities: "image" (scalar) qualifies like the list form."""
        row_data = {
            "model_name": "test-scalar",
            "model_info": {"id": "test-scalar", "mode": "chat",
                           "input_modalities": "image"},
        }
        inventory = contracts.inventory([row_data])
        reasons = contracts.verdict(
            contracts.text(vision=True, input="image"),
            inventory["test-scalar"],
        )
        self.assertEqual(reasons, [])

    def test_bare_image_parameter_beside_image_generation_is_not_vision(self):
        """supported_parameters image on a chat+image-generation deployment
        names the generation input, so input stays unknown."""
        from auto_router_pool.capabilities import CHAT, IMAGES

        row_data = {
            "model_name": "test-mixed",
            "model_info": {"id": "test-mixed", "mode": "chat",
                           "supported_endpoints": [CHAT, IMAGES],
                           "supported_parameters": ["image"]},
        }
        inventory = contracts.inventory([row_data])
        reasons = contracts.verdict(
            contracts.text(input="image"), inventory["test-mixed"]
        )
        self.assertIn("input_unknown:test-mixed", reasons)


if __name__ == "__main__":
    unittest.main()
