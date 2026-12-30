import json
import unittest
from unittest import mock

from auto_router_pool import assign, pool


def setUpModule():
    """Install the measured token mix every price in these tests is weighted by.

    The pool refuses to price a run without a measurement, so the fixture is a
    mix a log would have produced: no module writes a default of its own.
    """
    assign.set_token_mix({"in": 24.0, "out": 6.0})

VARIANTS = {
    "max": {"index": 57.3, "in": 2, "out": 10},
    "high": {"index": 54.9, "in": 2, "out": 10},
    "medium": {"index": 52.7, "in": 2, "out": 10},
}

class ScoreTest(unittest.TestCase):
    def test_missing_effort_falls_back_to_max(self):
        result = pool.score(VARIANTS, "xhigh")
        if result is None:
            self.fail("expected a scored rung")
        index, value, entry = result
        self.assertEqual(index, 57.3)
        self.assertAlmostEqual(value, 57.3 / 6)

    def test_unknown_model_scores_none(self):
        self.assertIsNone(pool.score({}, "high"))


class DeploymentFlakinessTest(unittest.TestCase):
    def test_only_mixed_samples_are_flaky(self):
        samples = {
            "mixed": ["ok", "rate_limited", "ok"],
            "down": ["rate_limited", "rate_limited", "rate_limited"],
            "healthy": ["ok", "ok", "ok"],
        }
        self.assertEqual(pool.flaky_deployments(samples), ["mixed"])

    def test_stable_requires_every_sample_to_answer(self):
        samples = {
            "mixed": ["ok", "rate_limited", "ok"],
            "healthy": ["ok", "ok", "ok"],
            "unknown": ["unknown", "unknown", "unknown"],
        }
        self.assertEqual(pool.stable_deployments(samples), {"healthy"})


class FingerprintTest(unittest.TestCase):
    def rows(self, blocked):
        return [
            {"model_name": "model-primary", "model_info": {"blocked": blocked}},
            {"model_name": "model-budget", "model_info": {"blocked": False}},
        ]

    def test_blocked_flip_changes_fingerprint(self):
        self.assertNotEqual(
            pool.fingerprint(self.rows(False), ["model-primary"]),
            pool.fingerprint(self.rows(True), ["model-primary"]),
        )

    def test_context_floor_change_invalidates_watch_fingerprint(self):
        rows, names = self.rows(False), ["model-primary"]
        previous = pool.fingerprint(rows, names)
        with mock.patch.object(pool, "MIN_INPUT_TOKENS", pool.MIN_INPUT_TOKENS + 1):
            current = pool.fingerprint(rows, names)
            self.assertNotEqual(current, previous)
            self.assertEqual(current, pool.fingerprint(rows, names))

    def test_catalogue_change_changes_fingerprint(self):
        self.assertNotEqual(
            pool.fingerprint(self.rows(False), ["model-primary"]),
            pool.fingerprint(self.rows(False), ["model-primary", "model-premium"]),
        )

    def test_identity_evidence_change_invalidates_watch_fingerprint(self):
        """A role fold rests on upstream routes and card metadata; a change to
        either must re-plan the roles on the next watch tick."""
        rows = [{"model_name": "base-high",
                 "litellm_params": {"model": "anthropic/base-high"},
                 "model_info": {}}]
        previous = pool.fingerprint(rows, ["base-high"])
        # Same upstream route under a different spelling: identity evidence.
        rerouted = [{"model_name": "base-high",
                     "litellm_params": {"model": "anthropic/base"},
                     "model_info": {}}]
        self.assertNotEqual(pool.fingerprint(rerouted, ["base-high"]), previous)
        # Card metadata arriving later, on the same upstream route: identity
        # evidence too -- the comparison must differ from `rerouted` only by
        # the card, or the assertion would pass on the upstream change alone.
        carded = [{"model_name": "base-high",
                   "litellm_params": {"model": "anthropic/base"},
                   "model_info": {"base_model": "anthropic/base"}}]
        self.assertNotEqual(pool.fingerprint(carded, ["base-high"]),
                            pool.fingerprint(rerouted, ["base-high"]))
        self.assertEqual(
            pool.fingerprint(carded, ["base-high"]),
            pool.fingerprint([dict(c) for c in carded], ["base-high"]),
        )

    def test_alias_map_change_invalidates_watch_fingerprint(self):
        """An alias added for a name already excluded from discovery does not
        change names or row identity, but variant_witnesses depends on it --
        the watch fast path must re-plan instead of keeping the stale plan."""
        rows = [{"model_name": "base-high",
                 "litellm_params": {"model": "anthropic/base-high"},
                 "model_info": {}}]
        self.assertNotEqual(
            pool.fingerprint(rows, ["base-high"], aliases={"base-high:free": "base-high"}),
            pool.fingerprint(rows, ["base-high"]),
        )
        self.assertEqual(
            pool.fingerprint(rows, ["base-high"], aliases={"base-high:free": "base-high"}),
            pool.fingerprint(rows, ["base-high"], aliases={"base-high:free": "base-high"}),
        )
    def test_policy_change_changes_watch_fingerprint(self):
        from auto_router_pool.policy import Policy

        rows, names = self.rows(False), ["model-primary"]
        previous = pool.fingerprint(rows, names)
        with mock.patch.object(pool.policy, "CURRENT", Policy(tier_min_members=3)):
            current = pool.fingerprint(rows, names)
        self.assertNotEqual(current, previous)
        # Reverting the patch restores the original digest.
        self.assertEqual(previous, pool.fingerprint(rows, names))


class ScoreHashTest(unittest.TestCase):
    def test_fetch_timestamp_does_not_count_as_a_score_change(self):
        first = {"brand-2-sol": {"fetched": 1, "variants": {"max": {"index": 1, "in": 1, "out": 1}}}}
        second = {"brand-2-sol": {"fetched": 2, "variants": {"max": {"index": 1, "in": 1, "out": 1}}}}
        self.assertEqual(pool.score_hashes(first), pool.score_hashes(second))
        self.assertEqual(
            pool.changed_scores(pool.score_hashes(second), pool.score_hashes(first)), []
        )

    def test_number_change_is_reported(self):
        first = {"brand-2-sol": {"fetched": 1, "variants": {"max": {"index": 1, "in": 1, "out": 1}}}}
        second = {"brand-2-sol": {"fetched": 1, "variants": {"max": {"index": 2, "in": 1, "out": 1}}}}
        self.assertEqual(
            pool.changed_scores(pool.score_hashes(second), pool.score_hashes(first)),
            ["brand-2-sol"],
        )


class GroupStateTest(unittest.TestCase):
    def test_all_blocked(self):
        rows = [{"model_name": "m", "model_info": {"blocked": True}}]
        self.assertEqual(pool.group_state(rows, "m"), (False, "all_blocked"))

    def test_one_unblocked_deployment_is_enough(self):
        rows = [
            {"model_name": "m", "model_info": {"blocked": True, "max_input_tokens": 400000}},
            {"model_name": "m", "model_info": {"blocked": False, "max_input_tokens": 400000}},
        ]
        self.assertTrue(pool.group_state(rows, "m")[0])

    def test_unregistered(self):
        self.assertEqual(pool.group_state([], "m"), (False, "unregistered"))


class ChatCapableTest(unittest.TestCase):
    def row(self, mode, name="m", model=None):
        return {
            "model_name": name,
            "litellm_params": {"model": model or name},
            "model_info": {"mode": mode, "blocked": False},
        }

    def test_a_chat_model_is_probed(self):
        self.assertTrue(pool.chat_capable([self.row("chat")], "m"))

    def test_a_completion_model_is_also_chat(self):
        self.assertTrue(pool.chat_capable([self.row("completion")], "m"))

    def test_an_embedding_model_is_not_chat(self):
        # Every chat probe of an embedding model is a 400 on the server, and a
        # local server may try to load it for the attempt.
        self.assertFalse(pool.chat_capable([self.row("embedding")], "m"))

    def test_a_decision_model_is_not_chat(self):
        self.assertFalse(pool.chat_capable([self.row("decisions")], "m"))

    def test_a_search_model_is_not_chat(self):
        self.assertFalse(pool.chat_capable([self.row("search")], "m"))

    def test_a_generator_is_not_chat(self):
        self.assertFalse(pool.chat_capable([self.row("image_generation")], "m"))
        self.assertFalse(pool.chat_capable([self.row("video_generation")], "m"))

    def test_a_batch_group_is_not_chat(self):
        self.assertFalse(pool.chat_capable([self.row("chat", name="m-batch")], "m-batch"))

    def test_the_price_map_corrects_a_chat_label(self):
        # a local embedding model can be registered as chat; the reference says
        # what it actually is.
        rows = [self.row("chat", name="gemma-embed", model="lm_studio/gemma-embed")]
        self.assertFalse(pool.chat_capable(
            rows, "gemma-embed", {"gemma-embed": {"mode": "embedding"}}
        ))

    def test_a_generator_labelled_chat_is_not_chat(self):
        row = self.row("chat", name="gpt-image-2", model="openai/gpt-image-2")
        row["model_info"]["output_modalities"] = ["image"]
        self.assertFalse(pool.chat_capable([row], "gpt-image-2"))

    def test_a_mixed_group_cannot_send_text_to_its_nonchat_sibling(self):
        rows = [self.row("video_generation"), self.row("chat")]
        self.assertFalse(pool.chat_capable(rows, "m"))
        rows[0]["model_info"]["blocked"] = True
        self.assertTrue(pool.chat_capable(rows, "m"))

    def test_an_unregistered_group_is_not_chat(self):
        self.assertFalse(pool.chat_capable([], "m"))

    def test_a_chat_model_that_also_searches_is_chat_family(self):
        # chat_capable admits it, so row_kind must not call it search: a
        # solver-chosen member would otherwise fail the apply family check.
        row = self.row("chat")
        row["model_info"]["supported_endpoints"] = ["/v1/chat/completions", "/v1/search"]
        self.assertTrue(pool.chat_capable([row], "m"))
        self.assertEqual(pool.row_kind(row), "chat")

    def test_a_search_only_endpoint_list_is_search_family(self):
        row = self.row("chat")
        row["model_info"]["supported_endpoints"] = ["/v1/search"]
        self.assertEqual(pool.row_kind(row), "search")


class CatalogEntryTest(unittest.TestCase):
    """The catalogue is the reference, so the row must be this model's own."""

    def test_exact_and_bare_tail_matches_are_kept(self):
        catalog = {"gemma-embed": {"mode": "embedding"}}
        self.assertIs(pool.catalog_entry("gemma-embed", catalog), catalog["gemma-embed"])
        self.assertIs(
            pool.catalog_entry("lm_studio/gemma-embed", catalog),
            catalog["gemma-embed"],
        )

    def test_a_same_provider_row_is_matched_by_tail(self):
        catalog = {"openai/gpt-x": {"mode": "chat"}}
        self.assertIs(
            pool.catalog_entry("openrouter/openai/gpt-x", catalog),
            catalog["openai/gpt-x"],
        )

    def test_another_provider_same_tail_entry_is_not_used(self):
        # ``other/foo`` being video_generation says nothing about
        # ``provider/foo``: classifying one provider's default by another
        # provider's row can block a valid plan on invented evidence.
        catalog = {"other/foo": {"mode": "video_generation"}}
        self.assertIsNone(pool.catalog_entry("provider/foo", catalog))

    def test_an_ambiguous_bare_tail_is_not_guessed(self):
        catalog = {
            "one/foo": {"mode": "chat"},
            "two/foo": {"mode": "video_generation"},
        }
        self.assertIsNone(pool.catalog_entry("provider/foo", catalog))

    def test_the_providers_own_row_outranks_an_earlier_bare_key(self):
        # The bare row comes first in insertion order; the provider's own
        # row is still the evidence for ``openai/gpt-x``.
        catalog = {"gpt-x": {"mode": "chat"}, "openai/gpt-x": {"mode": "evaluation"}}
        self.assertIs(
            pool.catalog_entry("openrouter/openai/gpt-x", catalog),
            catalog["openai/gpt-x"],
        )

    def test_a_bare_key_is_the_fallback_when_the_provider_has_no_row(self):
        catalog = {"gpt-x": {"mode": "chat"}, "other/gpt-x": {"mode": "evaluation"}}
        self.assertIs(pool.catalog_entry("openai/gpt-x", catalog), catalog["gpt-x"])

    def test_same_provider_rows_that_disagree_are_not_guessed(self):
        catalog = {
            "openai/gpt-x": {"mode": "chat"},
            "azure/openai/gpt-x": {"mode": "video_generation"},
        }
        self.assertIsNone(pool.catalog_entry("openrouter/openai/gpt-x", catalog))

    def test_a_bare_upstream_with_disagreeing_provider_rows_is_not_guessed(self):
        catalog = {"one/foo": {"mode": "chat"}, "two/foo": {"mode": "video_generation"}}
        self.assertIsNone(pool.catalog_entry("foo:free", catalog))

    def test_a_free_suffix_still_finds_its_row(self):
        catalog = {"foo": {"mode": "chat"}}
        self.assertIs(pool.catalog_entry("openai/foo:free", catalog), catalog["foo"])

    def test_same_mode_rows_that_disagree_on_endpoints_drop_the_endpoints(self):
        # Supports_decisions reads the row's endpoints, so two same-mode rows
        # with different endpoint lists must not let catalogue order decide: the
        # mode evidence is kept and the endpoint list is dropped.
        decide = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}
        plain = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"]}
        row = {"model_name": "m", "litellm_params": {"model": "foo"}, "model_info": {}}
        answers = set()
        entries = set()
        for catalog in ({"one/foo": decide, "two/foo": plain},
                        {"two/foo": plain, "one/foo": decide}):
            entry = pool.catalog_entry("foo", catalog)
            self.assertEqual(entry, {"mode": "chat"})
            entries.add(json.dumps(entry, sort_keys=True))
            answers.add(pool.supports_decisions(row, catalog))
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(answers), 1)

    def test_same_mode_rows_listing_endpoints_in_another_order_agree(self):
        # Endpoint order inside one row is not disagreement between rows.
        first = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}
        second = {"mode": "chat", "supported_endpoints": ["/v1/decisions", "/v1/chat/completions"]}
        entry = pool.catalog_entry("foo", {"one/foo": first, "two/foo": second})
        self.assertEqual(entry, first)

    def test_a_null_catalogue_row_on_the_fallback_path_is_skipped(self):
        # An exact-key null returns early; only a tail match reaches the loop
        # that ranks rows, so the null must be a *bare-key* row for an upstream
        # that is not itself a key.
        self.assertIsNone(pool.catalog_entry("openai/foo", {"foo": None}))
        # A malformed row never hides a valid one that matches the same rank.
        good = {"mode": "chat"}
        self.assertIs(
            pool.catalog_entry("openrouter/openai/foo",
                               {"openai/foo": None, "azure/openai/foo": good}),
            good,
        )
        self.assertIs(pool.catalog_entry("foo", {"a/foo": None, "b/foo": good}), good)
        # The callers that reach it keep working instead of raising.
        row = {"model_name": "foo", "litellm_params": {"model": "provider/foo"},
               "model_info": {"mode": "chat"}}
        self.assertTrue(pool.chat_capable([row], "foo", {"foo": None}))
        self.assertIsNone(pool.model_price(row, [row], {"foo": None}))

    def test_same_mode_rows_that_disagree_on_endpoints_keep_a_shared_price(self):
        # The merged row is the evidence ``model_price`` reads: a price every
        # row states identically is not in dispute, only the endpoint list is.
        prices = {"input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}
        listed = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
                  **prices}
        bare = {"mode": "chat", **prices}
        row = {"model_name": "gpt-x", "litellm_params": {"model": "openrouter/openai/gpt-x"},
               "model_info": {"mode": "chat"}}
        for catalog in ({"openai/gpt-x": listed, "azure/openai/gpt-x": bare},
                        {"azure/openai/gpt-x": bare, "openai/gpt-x": listed}):
            self.assertEqual(
                pool.catalog_entry("openrouter/openai/gpt-x", catalog),
                {"mode": "chat", **prices},
            )
            self.assertEqual(pool.model_price(row, [row], catalog), 2e-06)

    def test_a_shared_input_price_survives_a_row_that_omits_the_output_price(self):
        listed = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
                  "input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}
        sparse = {"mode": "chat", "input_cost_per_token": 2e-06}
        row = {"model_name": "gpt-x", "litellm_params": {"model": "openrouter/openai/gpt-x"},
               "model_info": {"mode": "chat"}}
        for catalog in ({"openai/gpt-x": listed, "azure/openai/gpt-x": sparse},
                        {"azure/openai/gpt-x": sparse, "openai/gpt-x": listed}):
            self.assertEqual(
                pool.catalog_entry("openrouter/openai/gpt-x", catalog),
                {"mode": "chat", "input_cost_per_token": 2e-06},
            )
            self.assertEqual(pool.model_price(row, [row], catalog), 2e-06)

    def test_same_endpoints_and_disagreeing_prices_give_no_price_either_order(self):
        # P4: even when endpoints agree, catalogue order must not let one row's
        # price win. ``model_price`` must stay None both orders.
        a = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
             "input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}
        b = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
             "input_cost_per_token": 3e-06, "output_cost_per_token": 4e-06}
        row = {"model_name": "gpt-x", "litellm_params": {"model": "openrouter/openai/gpt-x"},
               "model_info": {"mode": "chat"}}
        for catalog in ({"openai/gpt-x": a, "azure/openai/gpt-x": b},
                        {"azure/openai/gpt-x": b, "openai/gpt-x": a}):
            self.assertEqual(pool.catalog_entry("openrouter/openai/gpt-x", catalog), {"mode": "chat"})
            self.assertIsNone(pool.model_price(row, [row], catalog))

    def test_an_output_only_price_every_row_states_is_kept(self):
        # No row states an input price, so nothing is disputed: the agreed
        # output price is what ``model_price`` already used for one row.
        listed = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
                  "output_cost_per_token": 4e-06}
        bare = {"mode": "chat", "output_cost_per_token": 4e-06}
        row = {"model_name": "gpt-x", "litellm_params": {"model": "openrouter/openai/gpt-x"},
               "model_info": {"mode": "chat"}}
        catalog = {"openai/gpt-x": listed, "azure/openai/gpt-x": bare}
        self.assertEqual(pool.model_price(row, [row], catalog), 4e-06)

    def test_a_malformed_unhashable_price_is_a_disagreement_not_a_crash(self):
        listed = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
                  "input_cost_per_token": []}
        bare = {"mode": "chat", "input_cost_per_token": []}
        entry = pool.catalog_entry(
            "openrouter/openai/gpt-x", {"openai/gpt-x": listed, "azure/openai/gpt-x": bare}
        )
        self.assertEqual(entry, {"mode": "chat"})

    def test_same_mode_rows_that_disagree_on_endpoints_and_price_keep_no_price(self):
        # ``rank[0]``'s price would let catalogue order decide again, and the
        # output price they still agree on must not survive alone: without an
        # input price ``model_price`` would read it as one.
        listed = {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"],
                  "input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}
        other = {"mode": "chat", "input_cost_per_token": 3e-06, "output_cost_per_token": 4e-06}
        row = {"model_name": "gpt-x", "litellm_params": {"model": "openrouter/openai/gpt-x"},
               "model_info": {"mode": "chat"}}
        for catalog in ({"openai/gpt-x": listed, "azure/openai/gpt-x": other},
                        {"azure/openai/gpt-x": other, "openai/gpt-x": listed}):
            self.assertEqual(
                pool.catalog_entry("openrouter/openai/gpt-x", catalog), {"mode": "chat"}
            )
            self.assertIsNone(pool.model_price(row, [row], catalog))

    def test_media_mode_rows_keep_mode_when_endpoints_disagree(self):
        # row_kind must still see video_generation so the model stays out of
        # text tiers; endpoints are dropped, not the mode evidence.
        catalog = {
            "openai/sora-x": {"mode": "video_generation", "supported_endpoints": ["/v1/videos"]},
            "azure/openai/sora-x": {"mode": "video_generation"},
        }
        row = {"model_name": "sora-x", "litellm_params": {"model": "openrouter/openai/sora-x"},
               "model_info": {"mode": "chat", "supported_endpoints": ["/v1/chat/completions"]}}
        entry = pool.catalog_entry("openrouter/openai/sora-x", catalog)
        self.assertEqual(entry, {"mode": "video_generation"})
        self.assertEqual(pool.row_kind(row, catalog), "video")


class ContextFloorTest(unittest.TestCase):
    def rows(self, *windows):
        return [
            {"model_name": "m", "model_info": {"blocked": False, "max_input_tokens": window}}
            for window in windows
        ]

    def test_window_uses_largest_deployment(self):
        self.assertEqual(pool.input_window(self.rows(131072, 400000), "m"), 400000)

    def test_undeclared_window_is_zero(self):
        self.assertEqual(pool.input_window([{"model_name": "m", "model_info": {}}], "m"), 0)

    def test_smaller_than_floor_is_unusable(self):
        self.assertEqual(pool.group_state(self.rows(65536), "m"), (False, "context_below_floor"))

    def test_floor_is_inclusive(self):
        self.assertTrue(pool.group_state(self.rows(128000), "m")[0])
        self.assertEqual(pool.group_state(self.rows(127999), "m"), (False, "context_below_floor"))

    def test_blocked_deployment_does_not_inflate_active_window(self):
        rows = [
            {"model_name": "m", "model_info": {"max_input_tokens": 65536, "blocked": False}},
            {"model_name": "m", "model_info": {"max_input_tokens": 1000000, "blocked": True}},
        ]
        self.assertEqual(pool.input_window(rows, "m"), 65536)
        self.assertEqual(pool.group_state(rows, "m"), (False, "context_below_floor"))

    def test_custom_floor(self):
        self.assertEqual(
            pool.group_state(self.rows(400000), "m", minimum=500000),
            (False, "context_below_floor"),
        )


class FreeModelsTest(unittest.TestCase):
    def row(self, name, upstream, info=None):
        return {
            "model_name": name,
            "litellm_params": {"model": upstream},
            "model_info": info or {},
        }

    def test_a_free_tier_is_recognised_by_its_upstream_id(self):
        rows = [
            self.row("free-model", "openrouter/google/gemma-4-31b-it:free"),
            self.row("paid-model", "openai/gpt-6.2-sol"),
        ]
        self.assertEqual(pool.declared_free_models(rows), {"free-model"})

    def test_a_free_tier_with_configured_costs_is_still_free(self):
        # A free tier may still carry a price, so cost must not decide this.
        rows = [self.row(
            "free-model", "openrouter/x/y:free",
            {"input_cost_per_token": 2e-06, "output_cost_per_token": 1e-05},
        )]
        self.assertEqual(pool.declared_free_models(rows), {"free-model"})

    def test_an_unpriced_group_is_not_free(self):
        # Costs left unset declare zero (or nothing); that is not a free model.
        rows = [
            self.row("zero", "openai/paid-model",
                     {"input_cost_per_token": 0, "output_cost_per_token": 0}),
            self.row("unset", "openai/other-model",
                     {"input_cost_per_token": None, "output_cost_per_token": None}),
            self.row("absent", "openai/third-model"),
        ]
        self.assertEqual(pool.declared_free_models(rows), set())

    def test_one_paid_deployment_makes_the_group_paid(self):
        # The router may reach any deployment of the group, so a mixed group is
        # not free and must not jump the queue.
        rows = [
            self.row("mixed", "openai/gpt-6-luna:free"),
            self.row("mixed", "openai/devin/gpt-6-luna"),
        ]
        self.assertEqual(pool.declared_free_models(rows), set())

    def test_an_operator_tag_can_mark_a_group_free(self):
        rows = [self.row("tagged", "openai/custom", {"tags": ["free"]})]
        self.assertEqual(pool.declared_free_models(rows), {"tagged"})
        self.assertEqual(
            pool.declared_free_models(
                [self.row("flagged", "openai/custom", {"is_free": True})]
            ),
            {"flagged"},
        )


class DecisionModelTest(unittest.TestCase):
    def row(self, name, info):
        return {"model_name": name, "model_info": info}

    def test_a_decision_mode_is_recognised(self):
        rows = [self.row("dec", {"mode": "decision"}), self.row("chatty", {"mode": "chat"})]
        self.assertEqual(pool.decision_models(rows), ["dec"])

    def test_an_evaluation_mode_is_recognised(self):
        # The price catalogue files the jev variants under 'evaluation'.
        self.assertEqual(pool.decision_models([self.row("judge", {"mode": "evaluation"})]),
                         ["judge"])

    def test_a_decision_endpoint_is_recognised(self):
        rows = [self.row("clef", {"mode": "chat",
                                   "supported_endpoints": ["/v1/systemone"]})]
        self.assertEqual(pool.decision_models(rows), ["clef"])

    def test_a_described_decision_model_is_recognised(self):
        rows = [self.row("clef-flash", {"mode": "chat", "description":
                          "a 9B decision model returning probabilities; not a chat model"})]
        self.assertEqual(pool.decision_models(rows), ["clef-flash"])

    def test_a_chat_model_with_a_decisions_endpoint_is_not_a_decision_model(self):
        # gpt-6-luna lists /v1/chat/completions and /v1/decisions: it is a chat
        # model that can also decide, not a decision-only endpoint.
        rows = [self.row("luna", {"mode": "chat", "supported_endpoints": [
            "/v1/chat/completions", "/v1/batch", "/v1/decisions"]})]
        self.assertEqual(pool.decision_models(rows), [])

    def test_a_plain_chat_model_is_not_a_decision_model(self):
        rows = [self.row("gpt", {"mode": "chat", "description": "general chat model"})]
        self.assertEqual(pool.decision_models(rows), [])


class FreeGapsTest(unittest.TestCase):
    def row(self, name, upstream, blocked=False, window=400000, info=None):
        return {
            "model_name": name,
            "litellm_params": {"model": upstream},
            "model_info": dict({"blocked": blocked, "max_input_tokens": window}, **(info or {})),
        }

    def test_a_blocked_free_group_is_reported_with_its_reason(self):
        rows = [self.row("free-blocked", "openrouter/x/y:free", blocked=True)]
        self.assertEqual(
            pool.free_gaps(rows, {}),
            [{"model": "free-blocked", "reason": "all_blocked"}],
        )

    def test_a_usable_free_group_without_a_score_is_unmeasured(self):
        rows = [self.row("free-unrated", "openrouter/x/y:free")]
        self.assertEqual(
            pool.free_gaps(rows, {}),
            [{"model": "free-unrated", "reason": "unmeasured"}],
        )

    def test_a_small_context_free_group_is_reported_below_the_floor(self):
        rows = [self.row("free-small", "openrouter/x/y:free", window=65536)]
        self.assertEqual(
            pool.free_gaps(rows, {}),
            [{"model": "free-small", "reason": "context_below_floor"}],
        )

    def test_a_scored_free_group_is_not_a_gap(self):
        rows = [self.row("free-scored", "openrouter/x/y:free")]
        self.assertEqual(pool.free_gaps(rows, {"free-scored": {}}), [])

    def test_a_paid_group_is_never_reported(self):
        self.assertEqual(pool.free_gaps([self.row("paid", "openai/paid")], {}), [])


class PickMicroTest(unittest.TestCase):
    def test_taken_roles_are_excluded(self):
        candidates = {
            "primary": {"max": {"index": 50.0, "in": 1, "out": 2}},
            "cheap": {"max": {"index": 20.0, "in": 0.1, "out": 0.2}},
        }
        self.assertEqual(pool.pick_micro(candidates, ["primary"]), ["cheap"])

    def test_cheapest_two_win(self):
        candidates = {
            "cheap": {"max": {"index": 20.0, "in": 0.10, "out": 0.20}},
            "cheaper": {"max": {"index": 15.0, "in": 0.05, "out": 0.10}},
            "dear": {"max": {"index": 60.0, "in": 5.0, "out": 20.0}},
            "free": {"max": {"index": 25.0, "in": 0, "out": 0}},
        }
        self.assertEqual(pool.pick_micro(candidates, ["dear"]), ["cheaper", "cheap"])

    def test_price_tie_prefers_higher_index(self):
        candidates = {
            "low": {"max": {"index": 10.0, "in": 1, "out": 1}},
            "high": {"max": {"index": 30.0, "in": 1, "out": 1}},
        }
        self.assertEqual(pool.pick_micro(candidates), ["high", "low"])

    def test_models_without_a_priced_rung_are_skipped(self):
        self.assertEqual(pool.pick_micro({"ghost": {}, "empty": {"low": {}}}), [])


class DefaultModelTest(unittest.TestCase):
    """The default path has no tier config, so it runs at the model's own effort."""

    SHARP_AT_MAX = {
        "max": {"index": 60.0, "in": 1, "out": 1},
        "low": {"index": 30.0, "in": 1, "out": 1},
    }
    STRONG_ANYWHERE = {
        "max": {"index": 55.0, "in": 1, "out": 1},
        "low": {"index": 45.0, "in": 1, "out": 1},
    }

    def test_a_declared_default_effort_is_scored_at_that_rung(self):
        rows = [{"model_name": "a", "litellm_params": {"reasoning_effort": "max"}}]
        picked, note = pool.pick_default(
            rows, {"a": self.SHARP_AT_MAX, "b": self.STRONG_ANYWHERE}, ["a", "b"]
        )
        self.assertEqual((picked, note["basis"], note["effort"]), ("a", "declared", "max"))
        self.assertEqual(note["index"], 60.0)

    def test_without_a_declared_default_the_floor_decides(self):
        picked, note = pool.pick_default(
            [], {"a": self.SHARP_AT_MAX, "b": self.STRONG_ANYWHERE}, ["a", "b"]
        )
        self.assertEqual((picked, note["basis"], note["effort"]), ("b", "floor", None))
        self.assertEqual(note["index"], 45.0)

    def test_siblings_that_disagree_declare_nothing(self):
        rows = [
            {"model_name": "a", "litellm_params": {"reasoning_effort": "high"}},
            {"model_name": "a", "litellm_params": {"reasoning_effort": "low"}},
        ]
        self.assertIsNone(pool.declared_effort(rows, "a"))

    def test_a_tie_keeps_the_pool_preference(self):
        same = {"max": {"index": 50.0, "in": 1, "out": 1}}
        picked, _ = pool.pick_default([], {"a": same, "b": same}, ["a", "b"])
        self.assertEqual(picked, "a")

    def test_an_unmeasured_model_never_beats_a_measured_one(self):
        picked, _ = pool.pick_default([], {"a": {}, "b": self.STRONG_ANYWHERE}, ["a", "b"])
        self.assertEqual(picked, "b")

    def test_a_cheaper_model_above_the_floor_beats_the_frontier(self):
        cheap = {"low": {"index": 40.0, "in": 0.1, "out": 0.1}}
        premium = {"low": {"index": 60.0, "in": 10.0, "out": 30.0}}
        picked, note = pool.pick_default(
            [], {"premium": premium, "cheap": cheap}, ["premium", "cheap"], floor=30.0
        )
        self.assertEqual(picked, "cheap")
        self.assertEqual(note["index"], 40.0)

    def test_a_model_below_the_floor_is_never_the_default(self):
        tiny = {"low": {"index": 10.0, "in": 0.0, "out": 0.0}}
        solid = {"low": {"index": 35.0, "in": 1.0, "out": 1.0}}
        picked, _ = pool.pick_default([], {"tiny": tiny, "solid": solid}, [], floor=30.0)
        self.assertEqual(picked, "solid")

    def test_an_unreachable_floor_relaxes_to_cheapest_sufficient(self):
        tiny = {"low": {"index": 10.0, "in": 0.0, "out": 0.0}}
        picked, note = pool.pick_default([], {"tiny": tiny}, [], floor=30.0)
        self.assertEqual(picked, "tiny")
        self.assertEqual(note["basis"], "relaxed_quality_floor")
        self.assertEqual(note["quality_floor"], 30.0)

    def test_separate_quality_floors_keep_a_cheaper_qualifying_model(self):
        cheap = {"low": {"index": 40.0, "dims": {"suitability": 0.8,
                          "task_completion": 0.9, "instruction_adherence": 0.85},
                          "in": 0.1, "out": 0.1}}
        premium = {"low": {"index": 60.0, "dims": {"suitability": 0.95,
                            "task_completion": 0.98, "instruction_adherence": 0.97},
                            "in": 10.0, "out": 30.0}}
        picked, _ = pool.pick_default(
            [], {"premium": premium, "cheap": cheap}, [],
            quality_floors={"suitability": 0.8, "task_completion": 0.8,
                           "instruction_adherence": 0.8},
        )
        self.assertEqual(picked, "cheap")

    def test_missing_quality_is_infeasible_even_at_zero_floor(self):
        picked, note = pool.pick_default(
            [], {"missing": {"low": {"index": 40.0, "in": 1, "out": 1}}}, [],
            quality_floors={"suitability": 0.0},
        )
        self.assertEqual(picked, "")
        self.assertEqual(note["basis"], "infeasible")

    def test_an_unmeasured_candidate_cannot_fill_an_infeasible_default_slot(self):
        picked, note = pool.pick_default(
            [], {"unmeasured": {}}, ["unmeasured"], floor=30.0
        )
        self.assertEqual(picked, "")
        self.assertEqual(note["basis"], "infeasible")


class ClassifierPickTest(unittest.TestCase):
    def test_the_cheapest_model_above_the_floor_classifies(self):
        cheap = {"low": {"index": 40.0, "in": 0.1, "out": 0.1}}
        premium = {"low": {"index": 60.0, "in": 10.0, "out": 30.0}}
        self.assertEqual(
            pool.pick_classifier([], {"premium": premium, "cheap": cheap}, 30.0),
            "cheap",
        )

    def test_separate_quality_floors_select_the_cheapest_qualifying_classifier(self):
        cheap = {"low": {"index": 40.0, "dims": {"suitability": 0.8,
                          "task_completion": 0.9, "instruction_adherence": 0.85},
                          "in": 0.1, "out": 0.1}}
        expensive = {"low": {"index": 60.0, "dims": {"suitability": 0.95,
                              "task_completion": 0.98, "instruction_adherence": 0.97},
                              "in": 10.0, "out": 30.0}}
        self.assertEqual(
            pool.pick_classifier(
                [], {"expensive": expensive, "cheap": cheap},
                quality_floors={"suitability": 0.8, "task_completion": 0.8,
                           "instruction_adherence": 0.8},
            ), "cheap"
        )

    def test_unreachable_floor_relaxes_to_cheapest_sufficient(self):
        # Serving rungs sit below the floor, but the cheap model proves
        # the floor at its best rung. The frontier model must not win
        # merely for the highest serving index.
        cheap = {"low": {"index": 25.0, "in": 0.1, "out": 0.1},
                 "max": {"index": 53.8, "in": 0.2, "out": 0.2}}
        frontier = {"low": {"index": 45.0, "in": 8.0, "out": 40.0},
                    "max": {"index": 61.5, "in": 8.0, "out": 40.0}}
        model, note = pool.select_classifier(
            [], {"cheap": cheap, "frontier": frontier}, 53.8,
        )
        self.assertEqual(model, "cheap")
        self.assertEqual(note["relaxed_constraint"], "quality_floor")
        self.assertEqual(note["quality_floor"], 53.8)

    def test_nothing_proving_the_floor_relaxes_to_cheapest(self):
        low = {"low": {"index": 10.0, "in": 0.1, "out": 0.1}}
        higher = {"low": {"index": 20.0, "in": 1.0, "out": 1.0}}
        model, note = pool.select_classifier(
            [], {"low": low, "higher": higher}, 30.0,
        )
        self.assertEqual(model, "low")
        self.assertEqual(note["relaxed_constraint"], "quality_floor")
        self.assertEqual(note["quality_floor"], 30.0)

    def test_unavailable_candidate_cannot_be_the_classifier(self):
        cheap = {"low": {"index": 40.0, "in": 0.1, "out": 0.1}}
        solid = {"low": {"index": 45.0, "in": 1.0, "out": 1.0}}
        self.assertEqual(
            pool.pick_classifier(
                [], {"blocked": cheap, "live": solid}, 30.0,
                unavailable={"blocked"},
            ),
            "live",
        )

    def test_no_available_classifier_returns_none(self):
        cheap = {"low": {"index": 40.0, "in": 0.1, "out": 0.1}}
        self.assertIsNone(
            pool.pick_classifier([], {"blocked": cheap}, 30.0,
                                 unavailable={"blocked"})
        )

    def test_classifier_skips_group_whose_bounded_rpm_is_below_demand(self):
        cheap = {"low": {"index": 40.0, "in": 0.0, "out": 0.0}}
        high_cap = {"low": {"index": 42.0, "in": 0.5, "out": 1.0}}
        rows = [
            {"model_name": "cheap", "model_info": {"id": "c1", "rpm": 48}, "litellm_params": {}},
            {"model_name": "cheap", "model_info": {"id": "c2", "rpm": 31}, "litellm_params": {}},
            {"model_name": "high_cap", "model_info": {"id": "h1", "rpm": 2000}, "litellm_params": {}},
            {"model_name": "high_cap", "model_info": {"id": "h2", "rpm": 2000}, "litellm_params": {}},
        ]
        self.assertEqual(
            pool.pick_classifier(
                rows, {"cheap": cheap, "high_cap": high_cap}, 30.0, min_rpm=367.0,
            ),
            "high_cap",
        )

    def test_classifier_allows_unbounded_rpm_group_under_demand(self):
        cheap = {"low": {"index": 40.0, "in": 0.0, "out": 0.0}}
        high_cap = {"low": {"index": 42.0, "in": 0.5, "out": 1.0}}
        rows = [
            {"model_name": "cheap", "model_info": {"id": "c1"}, "litellm_params": {}},
            {"model_name": "high_cap", "model_info": {"id": "h1", "rpm": 2000}, "litellm_params": {}},
        ]
        self.assertEqual(
            pool.pick_classifier(
                rows, {"cheap": cheap, "high_cap": high_cap}, 30.0, min_rpm=367.0,
            ),
            "cheap",
        )

    def test_classifier_falls_back_when_no_group_meets_min_rpm(self):
        cheap = {"low": {"index": 40.0, "in": 0.0, "out": 0.0}}
        other = {"low": {"index": 45.0, "in": 1.0, "out": 2.0}}
        rows = [
            {"model_name": "cheap", "model_info": {"id": "c1", "rpm": 50}, "litellm_params": {}},
            {"model_name": "other", "model_info": {"id": "o1", "rpm": 80}, "litellm_params": {}},
        ]
        self.assertEqual(
            pool.pick_classifier(
                rows, {"cheap": cheap, "other": other}, 30.0, min_rpm=367.0,
            ),
            "cheap",
        )

    def test_group_rpm_capacity_excludes_blocked_and_cooled_deployments(self):
        rows = [
            {"model_name": "g", "model_info": {"id": "d1", "rpm": 40}, "litellm_params": {}},
            {"model_name": "g", "model_info": {"id": "d2", "rpm": 30, "blocked": True}, "litellm_params": {}},
            {"model_name": "g", "model_info": {"id": "d3", "rpm": 50}, "litellm_params": {}},
        ]
        self.assertEqual(pool.group_rpm_capacity(rows, "g", cooled_ids={"d3"}), 40.0)

    def test_classifier_demand_rpm_sums_router_groups_from_measured_limits(self):
        measured = {
            "auto": {"rpm": 367, "turns": 6979},
            "auto-security": {"rpm": 12, "turns": 100},
            "gpt-6-luna": {"rpm": 200, "turns": 500},
        }
        self.assertEqual(
            pool.classifier_demand_rpm(measured, {"auto", "auto-security", "auto-advisor"}),
            379.0,
        )

    def test_select_classifier_reports_satisfied_and_relaxed_capacity(self):
        cheap = {"low": {"index": 40.0, "in": 0.2, "out": 0.4}}
        larger = {"low": {"index": 40.0, "in": 1.0, "out": 2.0}}
        rows = [
            {"model_name": "cheap", "model_info": {"id": "c1", "rpm": 50}},
            {"model_name": "larger", "model_info": {"id": "l1", "rpm": 80}},
        ]
        model, note = pool.select_classifier(
            rows, {"cheap": cheap, "larger": larger}, 30.0, min_rpm=70.0,
        )
        self.assertEqual(model, "larger")
        self.assertEqual(note["capacity_status"], "satisfied")
        self.assertFalse(note["capacity_relaxed"])
        self.assertEqual(note["required_rpm"], 70.0)
        self.assertEqual(note["capacity_rpm"], 80.0)

        model, note = pool.select_classifier(
            rows, {"cheap": cheap, "larger": larger}, 30.0, min_rpm=367.0,
        )
        self.assertEqual(model, "cheap")
        self.assertEqual(note["capacity_status"], "relaxed")
        self.assertTrue(note["capacity_relaxed"])
        self.assertEqual(note["relaxed_constraint"], "min_rpm")
        self.assertEqual(note["required_rpm"], 367.0)
        self.assertEqual(note["capacity_rpm"], 50.0)

    def test_select_classifier_names_quality_floor_when_it_is_the_blocker(self):
        # With no index floor given, unsatisfiable dimension floors are the
        # blocker: no model is chosen, nothing is reported relaxed, and the
        # note names quality_floor rather than availability. (An unreachable
        # index floor itself is relaxed to the cheapest sufficient model
        # since ADR 0022; see the relaxation tests above.)
        ladder = {"low": {"index": 40.0, "dims": {"suitability": 0.2},
                          "in": 0.2, "out": 0.4}}
        rows = [{"model_name": "a", "model_info": {"id": "a1", "rpm": 10}}]
        for demand in (None, 367.0):
            model, note = pool.select_classifier(
                rows, {"a": ladder}, None,
                quality_floors={"suitability": 0.8}, min_rpm=demand,
            )
            self.assertIsNone(model)
            self.assertEqual(note["capacity_status"], "infeasible")
            self.assertFalse(note["capacity_relaxed"])
            self.assertNotIn("relaxed_constraint", note)
            self.assertEqual(note["infeasible_constraint"], "quality_floor")

    def test_select_classifier_names_availability_when_nothing_is_admissible(self):
        ladder = {"low": {"index": 40.0, "in": 0.2, "out": 0.4}}
        rows = [{"model_name": "a", "model_info": {"id": "a1", "rpm": 10}}]
        for demand in (None, 50.0):
            model, note = pool.select_classifier(
                rows, {"a": ladder}, 30.0, unavailable={"a"}, min_rpm=demand,
            )
            self.assertIsNone(model)
            self.assertEqual(note["capacity_status"], "infeasible")
            self.assertFalse(note["capacity_relaxed"])
            self.assertNotIn("relaxed_constraint", note)
            self.assertEqual(note["infeasible_constraint"], "availability")

    def test_select_classifier_accepts_a_one_shot_unavailable_iterator(self):
        # ``unavailable`` is documented as any iterable. A generator consumed
        # by the first solve must not reach a later solve empty, which would
        # admit the barred group as the classifier.
        ladder = {"low": {"index": 40.0, "in": 0.2, "out": 0.4}}
        rows = [{"model_name": "a", "model_info": {"id": "a1", "rpm": 10}}]
        for demand in (None, 50.0):
            model, note = pool.select_classifier(
                rows, {"a": ladder}, 99.0,
                unavailable=(name for name in ("a",)), min_rpm=demand,
            )
            self.assertIsNone(model)
            self.assertEqual(note["infeasible_constraint"], "availability")
            self.assertFalse(note["capacity_relaxed"])
            self.assertNotIn("relaxed_constraint", note)

    def test_pick_default_accepts_a_one_shot_unavailable_iterator(self):
        # The relaxed solve must not admit a group the strict solve barred
        # just because ``unavailable`` was a one-shot iterator.
        ladder = {"low": {"index": 40.0, "in": 0.2, "out": 0.4}}
        picked, note = pool.pick_default(
            [], {"a": ladder}, [], floor=99.0,
            unavailable=(name for name in ("a",)),
        )
        self.assertEqual(picked, "")
        self.assertEqual(note["basis"], "infeasible")

    def test_select_classifier_infeasibility_is_never_reported_as_min_rpm_relaxed(self):
        # Seeded sweep (no hypothesis dependency): whatever the ladders,
        # floor, demand and availability, a ``None`` model names its blocker
        # and never claims a constraint was relaxed to choose it.
        import random
        rng = random.Random(1128)
        none_seen = 0
        for _ in range(400):
            count = rng.randint(1, 4)
            lows = [rng.uniform(1, 100) for _ in range(count)]
            lift = rng.uniform(0, 50)
            floor = rng.uniform(1, 100)
            demand = rng.choice([None, rng.uniform(1, 1000)])
            candidates, rows = {}, []
            for position, low in enumerate(lows):
                name = f"m{position}"
                price = 0.1 * (position + 1)
                candidates[name] = {
                    "low": {"index": low, "in": price, "out": 0.2},
                    "max": {"index": low + lift, "in": price, "out": 0.2},
                }
                rows.append({"model_name": name, "model_info": {
                    "id": f"id{position}", "rpm": rng.randint(1, 500)}})
            unavailable = (
                set(candidates) if rng.random() < 0.3
                else {name for name in candidates if rng.random() < 0.3}
            )
            model, note = pool.select_classifier(
                rows, candidates, floor, unavailable=unavailable, min_rpm=demand,
            )
            if model is None:
                none_seen += 1
                self.assertFalse(note["capacity_relaxed"])
                self.assertNotIn("relaxed_constraint", note)
                self.assertEqual(note["capacity_status"], "infeasible")
                self.assertIn(note["infeasible_constraint"],
                              ("quality_floor", "availability"))
                self.assertEqual(set(candidates), unavailable)
            else:
                self.assertNotIn(model, unavailable)
                self.assertNotIn("infeasible_constraint", note)
        self.assertGreater(none_seen, 0)

    def test_classifier_target_routers_excludes_unmanaged_and_refused(self):
        from auto_router_pool import cli, tiers
        text_tier = next(iter(tiers.TIER_CONTRACTS["auto"]))
        security_tier = next(iter(tiers.TIER_CONTRACTS["auto-security"]))
        advisor_tier = next(iter(tiers.TIER_CONTRACTS["auto-advisor"]))
        rows = [
            {"model_name": "auto", "litellm_params": {"complexity_router_config": {}}},
            {"model_name": "auto-security", "litellm_params": {"complexity_router_config": {}}},
            {"model_name": "smart-pool", "litellm_params": {"complexity_router_config": {}}},
        ]
        router_map = {
            "auto": {text_tier: [("m1", "low")]},
            "auto-security": {security_tier: [("m1", "low")]},
            "auto-advisor": {advisor_tier: [("m1", "low")]},
        }
        targets = cli.classifier_target_routers(
            rows,
            router_map,
            task_anchor_gaps={"auto-security": [security_tier]},
            task_ladders={"auto-security": {}},
        )
        self.assertEqual(targets, ["auto"])
        measured = {
            "auto": {"rpm": 367, "turns": 1000},
            "auto-security": {"rpm": 90, "turns": 300},
            "smart-pool": {"rpm": 4000, "turns": 9000},
        }
        self.assertEqual(pool.classifier_demand_rpm(measured, targets), 367.0)

    def test_rows_with_written_limits_applies_only_succeeded_writes(self):
        from auto_router_pool import cli
        cheap = {"low": {"index": 40.0, "in": 0.2, "out": 0.4}}
        expensive = {"low": {"index": 40.0, "in": 2.0, "out": 4.0}}
        rows = [
            {"model_name": "cheap", "model_info": {"id": "c1", "rpm": 50}},
            {"model_name": "expensive", "model_info": {"id": "e1", "rpm": 4000}},
        ]
        # Before write (or when write failed and is omitted from written):
        unchanged = cli.rows_with_written_limits(rows, [])
        self.assertEqual(
            pool.pick_classifier(unchanged, {"cheap": cheap, "expensive": expensive}, 30.0, min_rpm=367.0),
            "expensive",
        )
        # After succeeded write raises cheap to 500 RPM:
        updated = cli.rows_with_written_limits(
            rows, [{"model": "cheap", "id": "c1", "fields": {"rpm": 500}}],
        )
        self.assertEqual(rows[0]["model_info"]["rpm"], 50)
        model, note = pool.select_classifier(
            updated, {"cheap": cheap, "expensive": expensive}, 30.0, min_rpm=367.0,
        )
        self.assertEqual(model, "cheap")
        self.assertEqual(note["capacity_status"], "satisfied")
        self.assertEqual(note["capacity_rpm"], 500.0)

    def test_vision_breaks_a_cost_tie(self):
        same = {"low": {"index": 40.0, "in": 1.0, "out": 1.0}}
        rows = [{"model_name": "text", "model_info": {}},
                {"model_name": "eyes", "model_info": {"supports_vision": True}}]
        self.assertEqual(
            pool.pick_classifier(rows, {"text": same, "eyes": same}), "eyes"
        )


class DecisionClassifierTest(unittest.TestCase):
    def rows(self, blocked):
        return [{"model_name": "clef", "litellm_params": {},
                 "model_info": {"id": "1f0b6c33-9c1e-4f57-8a2c-6d2b9e7c4a55", "mode": "decision", "blocked": blocked}}]

    def test_a_usable_decision_model_becomes_the_classifier(self):
        self.assertEqual(pool.decision_classifier(self.rows(False)), "clef")

    def test_a_blocked_decision_model_is_not_usable(self):
        self.assertIsNone(pool.decision_classifier(self.rows(True)))

    def test_a_chat_model_is_never_a_decision_classifier(self):
        rows = [{"model_name": "luna", "litellm_params": {},
                 "model_info": {"mode": "chat", "blocked": False}}]
        self.assertIsNone(pool.decision_classifier(rows))


class DecisionCapabilityTest(unittest.TestCase):
    """Capability (can it answer a decision?) is not exclusivity (is it only a decider?)."""

    def test_a_chat_model_that_serves_decisions_is_capable(self):
        row = {"model_name": "luna", "litellm_params": {},
               "model_info": {"mode": "chat", "blocked": False,
                              "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}}
        self.assertTrue(pool.supports_decisions(row))
        self.assertFalse(pool.is_decision(row))

    def test_capability_is_used_for_the_classifier_even_when_not_exclusive(self):
        rows = [{"model_name": "luna", "litellm_params": {},
                 "model_info": {"mode": "chat", "blocked": False,
                                "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}}]
        self.assertEqual(pool.decision_classifier(rows), "luna")

    def test_a_decision_only_model_is_preferred_over_a_capable_chat_model(self):
        rows = [
            {"model_name": "luna", "litellm_params": {},
             "model_info": {"mode": "chat", "blocked": False,
                            "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}},
            {"model_name": "clef", "litellm_params": {},
             "model_info": {"id": "c1", "mode": "decisions", "blocked": False}},
        ]
        self.assertEqual(pool.decision_classifier(rows), "clef")

    def test_a_plain_chat_model_stays_ineligible(self):
        row = {"model_name": "sol", "litellm_params": {},
               "model_info": {"mode": "chat", "blocked": False,
                              "supported_endpoints": ["/v1/chat/completions"]}}
        self.assertFalse(pool.supports_decisions(row))


class ClassifierCandidateTest(unittest.TestCase):
    def rows(self):
        return [
            {"model_name": "clef", "litellm_params": {},
             "model_info": {"id": "5c9a1d20-8e7b-4c3a-9f10-3a2b6d4e8c77", "mode": "decisions", "blocked": True}},
            {"model_name": "luna", "litellm_params": {},
             "model_info": {"mode": "chat", "blocked": False,
                            "supported_endpoints": ["/v1/chat/completions", "/v1/decisions"]}},
            {"model_name": "sol", "litellm_params": {},
             "model_info": {"mode": "chat", "blocked": False,
                            "supported_endpoints": ["/v1/chat/completions"]}},
        ]

    def test_candidates_report_capability_and_usability(self):
        self.assertEqual(
            pool.classifier_candidates(self.rows()),
            [{"model": "clef", "exclusive": True, "usable": False},
             {"model": "luna", "exclusive": False, "usable": True}],
        )

    def test_the_unblocked_capable_model_wins(self):
        self.assertEqual(pool.decision_classifier(self.rows()), "luna")

    def test_a_measured_index_is_reported(self):
        entries = pool.classifier_candidates(self.rows(), scores={"luna": 66.0})
        self.assertEqual(entries[1]["decision_index"], 66.0)
        self.assertNotIn("decision_index", entries[0])


class FreeObservationTest(unittest.TestCase):
    def row(self, name, free=False):
        return {
            "model_name": name,
            "litellm_params": {"model": name + (":free" if free else "")},
            "model_info": {"is_free": True} if free else {},
        }

    def test_a_measured_free_call_adds_a_single_deployment_group(self):
        self.assertEqual(
            pool.free_models([self.row("paid")], {"paid": {"free": True}}),
            {"paid"},
        )

    def test_a_measured_paid_call_overrides_a_free_marker(self):
        self.assertEqual(
            pool.free_models([self.row("free", free=True)], {"free": {"free": False}}),
            set(),
        )

    def test_one_free_call_does_not_make_a_multi_deployment_group_free(self):
        rows = [self.row("mixed"), {**self.row("mixed"), "litellm_params": {"model": "x"}}]
        self.assertEqual(pool.free_models(rows, {"mixed": {"free": True}}), set())

    def test_a_marker_without_an_observation_is_not_free(self):
        self.assertEqual(
            pool.free_models([self.row("free", free=True)], {}), set()
        )

    def test_an_unknown_observation_is_not_free(self):
        self.assertEqual(
            pool.free_models([self.row("free", free=True)], {"free": None}), set()
        )


class SpecializedTest(unittest.TestCase):
    def row(self, name, mode, cost=None, blocked=False, upstream=None, outputs=None):
        params = {"model": upstream or name}
        if cost is not None:
            params["input_cost_per_token"] = cost
        info = {"mode": mode, "blocked": blocked}
        if outputs:
            info["output_modalities"] = outputs
        return {"model_name": name, "litellm_params": params, "model_info": info}

    def test_score_per_original_price_orders_a_family(self):
        rows = [
            self.row("quality", "image_generation", cost=4e-6),
            self.row("value", "image_generation", cost=1e-6),
        ]
        found = pool.specialized_models(
            rows, scores={"image": {"quality": 100.0, "value": 50.0}}
        )
        self.assertEqual(found["image"], ["value", "quality"])

    def test_a_model_without_a_measured_score_cannot_claim_the_floor(self):
        # Cheaper is not better when nothing measured the quality: it is not a
        # member of the tier, it is reported as excluded.
        rows = [
            self.row("measured", "video_generation", cost=2e-6),
            self.row("unmeasured", "video_generation", cost=1e-7),
        ]
        found, plans = pool.media_plan(rows, scores={"video": {"measured": 1000.0}})
        self.assertEqual(found["video"], ["measured"])
        self.assertEqual(plans["video"]["unscored"], ["unmeasured"])
        self.assertEqual(plans["video"]["basis"], "measured")

    def test_a_model_below_the_measured_step_is_excluded(self):
        # The step is the family's own resolution: 1200 and 1210 differ by less
        # than nothing measurable, 1100 does not.
        scores = {"image": {"top": 1210.0, "same": 1200.0, "worse": 1100.0}}
        rows = [
            self.row("top", "image_generation", cost=3e-6),
            self.row("same", "image_generation", cost=1e-6),
            self.row("worse", "image_generation", cost=1e-7),
        ]
        found, plans = pool.media_plan(rows, scores=scores)
        self.assertEqual(found["image"], ["same", "top"])
        self.assertEqual(plans["image"]["floor"], 1200.0)
        self.assertEqual(plans["image"]["below_floor"], ["worse"])

    def test_a_video_family_is_priced_per_second(self):
        # A video run bills by the second, not by the token: the token price the
        # chat pool uses is not a price for this family at all.
        rows = [
            {"model_name": "slow", "litellm_params": {
                "model": "x", "output_cost_per_second": 0.07}, "model_info": {
                "mode": "video_generation"}},
            {"model_name": "cheap", "litellm_params": {
                "model": "y", "output_cost_per_second": 0.05}, "model_info": {
                "mode": "video_generation"}},
        ]
        found, plans = pool.media_plan(rows)
        self.assertEqual(found["video"], ["cheap", "slow"])
        self.assertEqual(plans["video"]["unit"], "output_cost_per_second")

    def test_a_member_billed_in_another_unit_is_not_compared(self):
        # 0.05 per second and 0.001 per second are different units from 2e-6
        # per token; adding them would be a made-up comparison.
        rows = [
            {"model_name": "per-second", "litellm_params": {
                "model": "x", "output_cost_per_second": 0.05}, "model_info": {
                "mode": "video_generation"}},
            {"model_name": "per-second-2", "litellm_params": {
                "model": "y", "output_cost_per_second": 0.07}, "model_info": {
                "mode": "video_generation"}},
            self.row("per-token", "video_generation", cost=1e-9),
        ]
        found, plans = pool.media_plan(rows)
        self.assertEqual(found["video"], ["per-second", "per-second-2"])
        self.assertEqual(plans["video"]["other_unit"], ["per-token"])

    def test_a_family_with_no_score_says_it_is_priced_only(self):
        rows = [self.row("ocr-model", "ocr", cost=1e-6)]
        found, plans = pool.media_plan(rows)
        self.assertEqual(found["ocr"], ["ocr-model"])
        self.assertEqual(plans["ocr"]["basis"], "price_only")
        self.assertIsNone(plans["ocr"]["floor"])

    def test_price_map_mode_finds_audio(self):
        rows = [self.row("asr", "chat", cost=2.5e-6,
                         upstream="gpt-4o-transcribe")]
        catalog = {"gpt-4o-transcribe": {
            "mode": "audio_transcription", "input_cost_per_token": 2.5e-6,
        }}
        found = pool.specialized_models(rows, catalog, {"audio": {"asr": 96.0}})
        self.assertEqual(found["audio"], ["asr"])

    def test_a_blocked_family_is_not_listed(self):
        rows = [self.row("img", "image_generation", blocked=True)]
        self.assertEqual(pool.specialized_models(rows)["image"], [])

    def test_all_kinds_are_reported(self):
        self.assertEqual(
            set(pool.specialized_models([])), {"image", "video", "audio", "ocr"}
        )

    def test_every_mode_says_what_the_pool_does_with_it(self):
        # A tier can only name a chat group or a media family; an embedding or a
        # search group is registered on purpose and never in a tier.
        rows = [
            self.row("chat", "chat"),
            self.row("img", "image_generation"),
            self.row("embed", "embedding"),
            self.row("web", "search"),
            self.row("batch", "batch"),
            self.row("asr", "audio_transcription"),
        ]
        report = pool.mode_report(rows)
        self.assertEqual(report["chat"]["fate"], "tiered")
        self.assertEqual(report["image"]["fate"], "media_tier")
        self.assertEqual(report["embedding"]["fate"], "named_only:embedding")
        self.assertEqual(report["search"]["fate"], "named_only:search")
        self.assertEqual(report["batch"]["fate"], "named_only:batch")
        self.assertEqual(report["audio"]["fate"], "media_report_only")

    def test_a_transcription_model_registered_as_chat_is_still_audio(self):
        # The catalogue is the reference; counting registration modes would file
        # it under chat and hide that the family has no tier.
        rows = [self.row("asr", "chat", upstream="openai/gpt-4o-transcribe")]
        catalog = {"openai/gpt-4o-transcribe": {"mode": "audio_transcription"}}
        report = pool.mode_report(rows, catalog)
        self.assertEqual(report["audio"]["groups"], 1)
        self.assertNotIn("chat", report)

    def test_a_single_unit_group_reports_unmarked_blocks(self):
        # One live deployment is one cooldown away from "no deployments
        # available"; a block this pool did not write is not ours to undo.
        rows = [
            self.row("lonely", "chat"),
            self.row("lonely", "chat", blocked=True),
            self.row("ours", "chat"),
            {"model_name": "ours", "litellm_params": {},
             "model_info": {"mode": "chat", "blocked": True,
                            "auto_pool_triage_blocked": True}},
        ]
        found = {entry["model"]: entry for entry in pool.single_unit_groups(rows)}
        self.assertEqual(found["lonely"]["blocked_without_marker"], 1)
        self.assertEqual(found["ours"]["blocked_without_marker"], 0)

    def test_a_batch_model_is_not_a_chat_candidate(self):
        rows = [{"model_name": "batch", "litellm_params": {}, "model_info": {
            "mode": "batch", "max_input_tokens": 400000,
        }}]
        self.assertEqual(pool.group_state(rows, "batch"), (False, "batch_model"))
        self.assertEqual(pool.batch_models(rows), ["batch"])

    def test_a_batch_name_wins_over_a_stale_chat_mode(self):
        rows = [{"model_name": "gpt-5.4-batch", "litellm_params": {
            "model": "openai/gpt-5.4",
        }, "model_info": {"mode": "chat", "max_input_tokens": 400000}}]
        self.assertEqual(
            pool.group_state(rows, "gpt-5.4-batch"), (False, "batch_model")
        )
        self.assertEqual(pool.batch_models(rows), ["gpt-5.4-batch"])


class DecisionCatalogTest(unittest.TestCase):
    CATALOG = {
        "typesafe/jev-latest": {"mode": "evaluation", "max_input_tokens": 32000},
        "openrouter/typesafe/jev-router": {"mode": "chat"},
        "cloudflare/clef": {"mode": "decisions", "max_input_tokens": 131072},
        "openai/gpt-6.1-sol": {"mode": "chat", "max_input_tokens": 1000000},
    }

    def test_the_catalogue_lists_what_can_classify(self):
        self.assertEqual(
            [entry["model"] for entry in pool.decision_catalog(self.CATALOG)],
            ["cloudflare/clef", "typesafe/jev-latest"],
        )

    def test_a_catalogue_entry_is_matched_by_upstream_name(self):
        row = {"model_name": "jev", "litellm_params": {"model": "typesafe/jev-latest"},
               "model_info": {"mode": "chat"}}
        self.assertTrue(pool.supports_decisions(row, self.CATALOG))
        chat_row = {"model_name": "jev", "litellm_params": {"model": "openrouter/typesafe/jev-router"},
                    "model_info": {"mode": "chat", "supported_endpoints": ["/v1/decisions"]}}
        self.assertFalse(pool.supports_decisions(chat_row, self.CATALOG))


class DecisionCandidateOrderTest(unittest.TestCase):
    def rows(self):
        return [
            {"model_name": "luna", "litellm_params": {},
             "model_info": {"mode": "chat", "blocked": False,
                            "supported_endpoints": ["/v1/decisions"]}},
            {"model_name": "clef", "litellm_params": {"model": "openai/clef"},
             "model_info": {"id": "834d2f18-cd52-4a4a-9c4e-c6af91ee5a4a", "mode": "decision", "blocked": False,
                            "description": "decision model; not a chat"}},
            {"model_name": "jev", "litellm_params": {"model": "openrouter/typesafe/jev-1.13"},
             "model_info": {"id": "b08f4d11-1869-440d-ae44-72f94902e4f9", "mode": "decision", "blocked": False}},
        ]

    def test_decision_only_models_come_first_then_capable_chat_models(self):
        self.assertEqual(pool.decision_candidates(self.rows()), ["clef", "jev", "luna"])

    def test_a_blocked_group_is_not_a_candidate(self):
        rows = self.rows()
        rows[1]["model_info"]["blocked"] = True
        self.assertEqual(pool.decision_candidates(rows), ["jev", "luna"])


class DecisionPriorityTest(unittest.TestCase):
    def row(self, name, cost=None, free=False, upstream=None):
        params = {"model": upstream or name}
        if cost is not None:
            params["input_cost_per_token"] = cost
            params["output_cost_per_token"] = 0.0
        info = {"id": name, "mode": "decisions", "blocked": False}
        if free:
            info["is_free"] = True
        return {"model_name": name, "litellm_params": params, "model_info": info}

    def test_a_measured_score_beats_a_cheaper_unmeasured_model(self):
        rows = [self.row("cheap", cost=1e-7), self.row("strong", cost=2e-6)]
        self.assertEqual(
            pool.decision_candidates(rows, scores={"strong": 66.0}),
            ["strong", "cheap"],
        )

    def test_price_breaks_ties_between_unmeasured_models(self):
        rows = [self.row("expensive", cost=2e-7), self.row("cheap", cost=1e-7)]
        self.assertEqual(pool.decision_candidates(rows), ["cheap", "expensive"])

    def test_a_free_tier_is_compared_at_its_base_price_and_wins_a_tie(self):
        rows = [self.row("m", cost=1e-7), self.row("m:free", cost=0.0, free=True)]
        self.assertEqual(
            pool.decision_candidates(rows, scores={"m": 66.0, "m:free": 66.0}),
            ["m:free", "m"],
        )

    def test_a_free_tier_without_a_base_price_is_not_preferred(self):
        rows = [
            self.row("paid", cost=1e-7),
            self.row("ghost:free", cost=0.0, free=True),
        ]
        self.assertEqual(pool.decision_candidates(rows), ["paid", "ghost:free"])

    def test_the_litellm_price_map_prices_an_unpriced_model(self):
        rows = [
            self.row("unpriced", upstream="typesafe/jev-1.13"),
            self.row("priced", cost=2e-7),
        ]
        catalog = {"typesafe/jev-1.13": {"input_cost_per_token": 1e-7}}
        self.assertEqual(
            pool.decision_candidates(rows, catalog), ["unpriced", "priced"]
        )

    def test_cooled_unhealthy_and_under_capacity_decision_candidates_are_excluded(self):
        cooled = self.row("dec-cooled", cost=1e-7)
        unhealthy = self.row("dec-rl", cost=1e-7)
        low_rpm = self.row("dec-low-rpm", cost=1e-7)
        low_rpm["model_info"]["rpm"] = 30
        healthy = self.row("dec-ok", cost=2e-7)
        healthy["model_info"]["rpm"] = 500
        rows = [cooled, unhealthy, low_rpm, healthy]
        self.assertEqual(
            pool.decision_candidates(
                rows,
                cooled_ids={"dec-cooled"},
                min_rpm=200.0,
                unhealthy_groups={"dec-rl"},
            ),
            ["dec-ok"],
        )

    def test_free_only_unstated_rpm_decision_deferred_under_observed_demand(self):
        free_dec = self.row("gpt-6-luna-decisions:free", cost=0.0, free=True)
        paid_dec = self.row("clef", cost=1e-7, free=False)
        self.assertEqual(
            pool.decision_candidates([free_dec], min_rpm=120.0),
            [],
        )
        self.assertEqual(
            pool.decision_candidates([free_dec, paid_dec], min_rpm=120.0),
            ["clef"],
        )
        self.assertEqual(
            pool.decision_candidates([free_dec], min_rpm=None),
            ["gpt-6-luna-decisions:free"],
        )
        free_dec["model_info"]["rpm"] = 500
        self.assertEqual(
            pool.decision_candidates([free_dec], min_rpm=120.0),
            ["gpt-6-luna-decisions:free"],
        )

    def test_free_suffix_without_card_declaration_is_not_deferred_as_free(self):
        suffix_only = {
            "model_name": "clef:free",
            "litellm_params": {"model": "openai/clef:free"},
            "model_info": {"id": "suffix-only", "mode": "decisions", "blocked": False},
        }
        zero_priced = {
            "model_name": "zero-card",
            "litellm_params": {"model": "openai/zero-card"},
            "model_info": {
                "id": "zero-card-id",
                "mode": "decisions",
                "blocked": False,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            },
        }
        self.assertEqual(
            pool.decision_candidates([suffix_only], min_rpm=120.0),
            ["clef:free"],
        )
        self.assertEqual(
            pool.decision_candidates([zero_priced], min_rpm=120.0),
            [],
        )



if __name__ == "__main__":
    unittest.main()
