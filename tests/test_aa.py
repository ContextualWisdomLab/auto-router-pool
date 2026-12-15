import json
from email.message import Message
import time
import unittest
import urllib.error

from auto_router_pool import aa


def page(models):
    payload = json.dumps(models).replace('"', '\\"')
    return f'<html><script>self.x={{"initialModels":{payload}}}</script></html>'


MODELS = [
    {"slug": "brand-2-sol", "effort": {"slug": "max"},
     "intelligenceIndex": 57.3, "price1mInputTokens": 2, "price1mOutputTokens": 10,
     "livecodebench": 0.81, "tau2": 0.72, "calendarBench": 0.88, "automationBenchPartialScore": 0.66, "name": "ignored text"},
    {"slug": "brand-2-sol-high", "effort": {"slug": "high"},
     "intelligenceIndex": 54.9, "price1mInputTokens": 2, "price1mOutputTokens": 10},
    {"slug": "brand-2-sol-low", "effort": {"slug": "low"},
     "intelligenceIndex": 40.6, "price1mInputTokens": 2, "price1mOutputTokens": 10},
    {"slug": "other-model", "intelligenceIndex": 99,
     "price1mInputTokens": 1, "price1mOutputTokens": 1},
]


class ParseTest(unittest.TestCase):
    def test_splits_effort_variants(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertEqual(sorted(variants), ["high", "low", "max"])
        self.assertEqual(variants["max"]["index"], 57.3)
        self.assertEqual(variants["high"]["in"], 2)

    def test_task_scores_travel_with_each_rung(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertEqual(variants["max"]["tasks"], {"livecodebench": 0.81, "tau2": 0.72, "calendarBench": 0.88, "automationBenchPartialScore": 0.66})
        self.assertNotIn("tasks", variants["high"])

    def test_calendarbench_is_preserved_when_measured(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertEqual(variants["max"]["tasks"]["calendarBench"], 0.88)

    def test_missing_calendarbench_is_not_fabricated(self):
        models = [dict(MODELS[0])]
        models[0].pop("calendarBench")
        variants = aa.parse_variants(page(models), "brand-2-sol")
        self.assertNotIn("calendarBench", variants["max"].get("tasks", {}))

    def test_the_licence_is_copied_from_the_page(self):
        models = [dict(MODELS[0], isOpenWeights=True, licenseName=" Apache-2.0 ")]
        variants = aa.parse_variants(page(models), "brand-2-sol")
        self.assertIs(variants["max"]["open_weights"], True)
        self.assertEqual(variants["max"]["license"], "Apache-2.0")

    def test_a_page_without_a_licence_claims_nothing(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertNotIn("open_weights", variants["max"])
        self.assertNotIn("license", variants["max"])

    def test_a_cache_entry_from_before_the_licence_is_refetched(self):
        # The old entry is not read as "this model has no licence": the cache
        # schema says the entry cannot answer the question.
        cache = {"brand-2-sol": {"fetched": 10, "variants": {
            "max": {"index": 1, "in": 1, "out": 1}}}}
        fetched = []

        def fetch(url):
            fetched.append(url)
            return page([dict(MODELS[0], isOpenWeights=False)])

        variants, error = aa.get_variants("brand-2-sol", cache, ttl=1e9, fetch=fetch)
        self.assertEqual(fetched, ["https://artificialanalysis.ai/models/brand-2-sol"])
        self.assertIsNone(error)
        self.assertIs(variants["max"]["open_weights"], False)
        self.assertEqual(cache["brand-2-sol"]["schema"], aa.CACHE_SCHEMA)

    def test_a_stale_entry_is_refetched_even_when_nothing_probes_it(self):
        # A blocked or retired model is never handed to get_variants during a
        # tick, so its old entry would answer for it forever. refresh_stale is
        # what applies the schema bump to the whole cache.
        cache = {
            "brand-2-sol": {"fetched": 10, "variants": {
                "max": {"index": 1, "in": 1, "out": 1}}},
            "brand-2-sol-high": {"fetched": 11, "schema": aa.CACHE_SCHEMA,
                                 "variants": {"max": {"open_weights": False}}},
        }
        fetched = []

        def fetch(url):
            fetched.append(url)
            return page([dict(MODELS[0], isOpenWeights=True)])

        count = aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(count, 1)
        self.assertEqual(fetched, ["https://artificialanalysis.ai/models/brand-2-sol"])
        self.assertIs(cache["brand-2-sol"]["variants"]["max"]["open_weights"], True)
        self.assertEqual(cache["brand-2-sol"]["schema"], aa.CACHE_SCHEMA)

    def test_a_failed_refetch_is_not_counted_as_refetched(self):
        cache = {"brand-2-sol": {"fetched": 10, "variants": {
            "max": {"index": 1, "in": 1, "out": 1}}}}

        def fetch(url):
            raise OSError("offline")

        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 0)
        self.assertNotIn("schema", cache["brand-2-sol"])

    def test_stale_population_stays_incomplete_until_retry_succeeds(self):
        cache = {
            "brand-2-sol": {"fetched": 10, "variants": {
                "max": {"index": 1, "in": 1, "out": 1}}},
            "brand-2-astra": {"fetched": 11, "schema": aa.CACHE_SCHEMA,
                               "variants": {"max": {"index": 2}}},
        }
        self.assertFalse(aa.cache_complete(cache))
        attempts = []

        def failing(url):
            attempts.append(url)
            raise OSError("offline")

        self.assertEqual(aa.refresh_stale(cache, fetch=failing), 0)
        self.assertFalse(aa.cache_complete(cache))

        def succeeding(url):
            attempts.append(url)
            return page([dict(MODELS[0], isOpenWeights=True)])

        self.assertEqual(aa.refresh_stale(cache, fetch=succeeding), 1)
        self.assertTrue(aa.cache_complete(cache))
        self.assertEqual(len(attempts), 2)

    def test_ignores_sibling_models(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-so")
        self.assertEqual(variants, {})

    def test_missing_array_raises(self):
        with self.assertRaises(aa.LayoutError):
            aa.parse_variants("<html>client side only</html>", "brand-2-sol")


DECISION_HTML = (
    '<p>Compared with other decision models, Clef is among the lowest scoring.</p>'
    '<p>Clef scores 60.2 on the Artificial Analysis Decision Index, placing it low.</p>'
    '<p>At 354 ms per task, Clef is notably slow.</p>'
    '<p>On average, it costs $863 per 1M tasks to run Clef.</p>'
    '<p>Pricing for Clef is $0.24 per 1M input tokens.</p>'
)


class DecisionPageTest(unittest.TestCase):
    def test_the_decision_index_and_its_cost_are_parsed(self):
        result = aa.parse_decision_page(DECISION_HTML)
        self.assertEqual(result["score"], 60.2)
        self.assertEqual(result["cost_per_million_tasks"], 863.0)
        self.assertEqual(result["time_per_task_ms"], 354.0)
        self.assertEqual(result["input_price_per_million"], 0.24)

    def test_a_missing_score_is_a_layout_break(self):
        with self.assertRaises(aa.LayoutError):
            aa.parse_decision_page("<html>client side only</html>")

    def test_a_free_tier_is_looked_up_under_its_base_slug(self):
        self.assertEqual(aa.decision_slug("gpt-6-luna-decisions:free"),
                         "gpt-6-luna-decisions")

    def test_an_unknown_name_is_looked_up_under_its_own_slug(self):
        # No table in the code decides this: AA serves the name it was given.
        self.assertEqual(aa.decision_slug("some-model"), "some-model")

    def test_the_caller_supplies_the_mapping(self):
        aliases = {"jev-latest": "jev-1-14", "gpt-6-luna": "gpt-6-luna-decisions"}
        self.assertEqual(aa.decision_slug("jev-latest", aliases), "jev-1-14")
        self.assertEqual(aa.decision_slug("gpt-6-luna:free", aliases),
                         "gpt-6-luna-decisions")


class DecisionFetchTest(unittest.TestCase):
    def test_scores_are_cached_by_slug(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return DECISION_HTML

        cache = {}
        first, errors = aa.get_decision_scores(["clef"], cache, fetch=fetch)
        second, _ = aa.get_decision_scores(["clef"], cache, fetch=fetch)
        self.assertEqual(errors, {})
        self.assertEqual(first["clef"]["score"], 60.2)
        self.assertEqual(second["clef"]["score"], 60.2)
        self.assertEqual(len(calls), 1)

    def test_a_404_is_an_unscored_model_not_a_crash(self):
        def fetch(url):
            raise urllib.error.HTTPError(url, 404, "x", {}, None)
        scores, errors = aa.get_decision_scores(["clef-flash"], {}, fetch=fetch)
        self.assertEqual(scores, {})
        self.assertEqual(errors, {"clef-flash": "no_aa_entry"})

    def test_a_negative_score_is_retried_after_a_day(self):
        cache = {"clef-flash": {"fetched": 0, "score": None,
                                "error": "no_aa_entry"}}
        scores, errors = aa.get_decision_scores(
            ["clef-flash"], cache, fetch=lambda url: DECISION_HTML
        )
        self.assertEqual(errors, {})
        self.assertEqual(scores["clef-flash"]["score"], 60.2)


class NotFoundTest(unittest.TestCase):
    def fetch(self, code):
        def call(url):
            raise urllib.error.HTTPError(url, code, "x", {}, None)
        return call

    def test_404_is_a_skip_not_a_layout_break(self):
        variants, error = aa.get_variants("brand-9-sol", {}, fetch=self.fetch(404))
        self.assertEqual((variants, error), ({}, "no_aa_entry"))

    def test_other_http_errors_stay_structural(self):
        variants, error = aa.get_variants("brand-2-sol", {}, fetch=self.fetch(503))
        self.assertEqual((variants, error), ({}, "fetch_error"))


class CacheTest(unittest.TestCase):
    def test_cached_page_is_not_refetched(self):
        cache = {}
        calls = []

        def fetch(url):
            calls.append(url)
            return page(MODELS)

        first, error = aa.get_variants("brand-2-sol", cache, fetch=fetch)
        second, _ = aa.get_variants("brand-2-sol", cache, fetch=fetch)
        self.assertIsNone(error)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first, second)

    def test_force_refetches(self):
        cache = {}
        calls = []

        def fetch(url):
            calls.append(url)
            return page(MODELS)

        aa.get_variants("brand-2-sol", cache, fetch=fetch)
        aa.get_variants("brand-2-sol", cache, force=True, fetch=fetch)
        self.assertEqual(len(calls), 2)

    def test_layout_break_is_reported_not_hidden(self):
        cache = {}
        variants, error = aa.get_variants(
            "brand-2-sol", cache, fetch=lambda url: "<html></html>"
        )
        self.assertEqual(variants, {})
        self.assertEqual(error, "missing_array")

    def test_stale_cache_survives_a_break(self):
        cache = {"brand-2-sol": {"fetched": 0, "variants": {"max": {"index": 1, "in": 1, "out": 1}}}}
        variants, error = aa.get_variants(
            "brand-2-sol", cache, fetch=lambda url: "<html></html>"
        )
        self.assertEqual(error, "missing_array")
        self.assertIn("max", variants)

    def test_model_absent_from_page(self):
        variants, error = aa.get_variants(
            "brand-9-sol", {}, fetch=lambda url: page(MODELS)
        )
        self.assertEqual(variants, {})
        self.assertEqual(error, "no_aa_entry")


class SlugResolutionTest(unittest.TestCase):
    INDEX = {
        "nemotron-3-5-lightning",
        "nemotron-3-5-super-vl",
        "nemotron-3-5-bolt-e4b-4gb",
        "nemotron-3-5-bolt-e4b-q4km",
        "gpt-6-luna",
    }

    def test_an_exact_slug_needs_no_resolution(self):
        self.assertEqual(
            aa.resolve_slug("gpt-6-luna", self.INDEX), ("gpt-6-luna", None)
        )

    def test_a_provider_suffix_resolves_to_the_published_page(self):
        # The gateway registers the provider's identifier; AA publishes one page
        # per comparison entry.
        self.assertEqual(
            aa.resolve_slug("nemotron-3-5-super-vl-120b-a12b", self.INDEX),
            ("nemotron-3-5-super-vl", "resolved"),
        )
        self.assertEqual(
            aa.resolve_slug("nemotron-3-5-lightning-launch", self.INDEX),
            ("nemotron-3-5-lightning", "resolved"),
        )

    def test_two_candidate_pages_are_ambiguous_not_guessed(self):
        # -4gb and -q4km are different entries, not aliases.
        self.assertEqual(
            aa.resolve_slug("nemotron-3-5-bolt-e4b", self.INDEX),
            (None, "ambiguous"),
        )

    def test_a_creator_index_page_is_not_a_model_page(self):
        # The sitemap lists ``/models/nvidia`` too, and the prefix rule would read
        # ``nvidia-nemotron-nano-3-30b`` as an extension of it. Creator pages are
        # dropped at index time, so the name stays unresolved instead of being
        # scored from a creator overview.
        self.assertEqual(
            aa.resolve_slug("nvidia-nemotron-nano-3-30b", {"nvidia"}), (None, None)
        )

    def test_a_model_aa_does_not_list_is_not_resolved(self):
        self.assertEqual(aa.resolve_slug("toolcall", self.INDEX), (None, None))

    def test_successful_alias_refresh_updates_the_stale_alias_cache(self):
        resolved = page([{"slug": "nemotron-3-5-super-vl", "intelligenceIndex": 50,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        alias = "nemotron-3-5-super-vl-120b-a12b"
        canonical = "nemotron-3-5-super-vl"
        cache = {alias: {"fetched": 10, "variants": {"old": {"index": 1}}}}
        seen = []

        def fetch(url):
            seen.append(url)
            if url.endswith("/" + alias):
                raise urllib.error.HTTPError(url, 404, "missing", {}, None)
            return resolved

        original = aa.model_index
        aa.model_index = lambda *args, **kwargs: self.INDEX
        try:
            variants, error = aa.get_variants(alias, cache, fetch=fetch)
        finally:
            aa.model_index = original
        self.assertIsNone(error)
        self.assertEqual(cache[alias]["variants"], variants)
        self.assertEqual(cache[alias]["schema"], aa.CACHE_SCHEMA)
        self.assertEqual(cache[canonical]["variants"], cache[alias]["variants"])
        self.assertEqual(cache[alias]["resolved_slug"], canonical)
        self.assertEqual(seen[-1].split("/")[-1], canonical)

    def test_restart_restores_alias_resolution_for_population(self):
        resolved = page([{"slug": "nemotron-3-5-super-vl", "intelligenceIndex": 50,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        alias = "nemotron-3-5-super-vl-120b-a12b"
        canonical = "nemotron-3-5-super-vl"
        cache = {alias: {"fetched": time.time(), "schema": aa.CACHE_SCHEMA,
                         "variants": {"max": {"index": 50, "tasks": {"index": 50}}},
                         "resolved_slug": canonical},
                 canonical: {"fetched": time.time(), "schema": aa.CACHE_SCHEMA,
                            "variants": {"max": {"index": 50, "tasks": {"index": 50}}}},
                }
        serialized = json.loads(json.dumps(cache))
        aa._resolved.clear()
        variants, error = aa.get_variants(alias, serialized, ttl=3600,
                                          fetch=lambda url: resolved)
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["index"], 50)
        self.assertEqual(aa.resolved_slug(alias), canonical)
        from auto_router_pool import cli, psychometrics
        population = cli.reference_population(serialized, {
            alias: variants, canonical: variants,
        })
        observed = psychometrics.capture(population, {"code": "index"})["observed"]["code"]
        self.assertEqual(len(observed), 1)

    def test_a_404_retries_the_resolved_slug(self):
        resolved = page([{"slug": "nemotron-3-5-super-vl", "intelligenceIndex": 50,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        seen = []

        def fetch(url):
            seen.append(url)
            if url.endswith("/nemotron-3-5-super-vl-120b-a12b"):
                raise urllib.error.HTTPError(url, 404, "missing", {}, None)
            return resolved

        original = aa.model_index
        aa.model_index = lambda *args, **kwargs: self.INDEX
        try:
            variants, error = aa.get_variants("nemotron-3-5-super-vl-120b-a12b", {}, fetch=fetch)
        finally:
            aa.model_index = original
        self.assertIsNone(error)
        self.assertTrue(variants)
        self.assertTrue(seen[-1].endswith("/nemotron-3-5-super-vl"))
        self.assertEqual(
            aa.resolved_slugs().get("nemotron-3-5-super-vl-120b-a12b"),
            "nemotron-3-5-super-vl",
        )


if __name__ == "__main__":
    unittest.main()
