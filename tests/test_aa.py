import copy
import io
import json
import types
from email.message import Message
import time
import unittest
import urllib.error

from auto_router_pool import aa

PUBLIC = aa.site_root(aa.DEFAULT_BASE)


def page(models):
    payload = json.dumps(models).replace('"', '\\"')
    return f'<html><script>self.x={{"initialModels":{payload}}}</script></html>'


MODELS = [
    {"slug": "brand-2-sol", "effort": {"slug": "max"},
     "intelligenceIndex": 57.3, "price1mInputTokens": 2, "price1mOutputTokens": 10,
     "livecodebench": 0.81, "tau2": 0.72, "calendarBench": 0.88,
     "automationBenchPartialScore": 0.66, "name": "ignored text"},
    {"slug": "brand-2-sol-high", "effort": {"slug": "high"},
     "intelligenceIndex": 54.9, "price1mInputTokens": 2, "price1mOutputTokens": 10},
    {"slug": "brand-2-sol-low", "effort": {"slug": "low"},
     "intelligenceIndex": 40.6, "price1mInputTokens": 2, "price1mOutputTokens": 10},
    {"slug": "other-model", "intelligenceIndex": 99,
     "price1mInputTokens": 1, "price1mOutputTokens": 1},
]


class ParseTest(unittest.TestCase):
    def test_numerical_population_keeps_unindexed_and_unroutable_rows(self):
        """Evidence inventory is independent of the aggregate routing index."""
        rows = [*MODELS, {"slug": "unindexed", "effort": {"slug": "low"},
                          "intelligenceIndex": None, "automationBenchPartialScore": 0.8,
                          "details": {"latency": 12.5}},
                {"slug": "missing-effort", "gpqa": 0.6}]
        result = aa.numerical_population(page(rows), source_url="https://example.test/models")
        entry = result["population"]["unindexed"]["low"]
        self.assertEqual(entry["tasks"]["automationBenchPartialScore"], 0.8)
        self.assertIn({"path": "details.latency", "value": 12.5}, entry["numeric_fields"])
        self.assertFalse(result["catalogue_complete"])
        self.assertEqual(result["rows_total"], len(rows))
        self.assertEqual(len(result["unresolved"]), 2)

    def test_unresolved_source_rows_retain_numbers_without_a_fabricated_effort(self):
        """Missing routing identity cannot erase a published benchmark observation."""
        rows = [{"id": "source-uuid", "slug": "nonreasoner", "effort": None,
                 "isReasoning": False, "scores": {"gpqa": 0.7}, "contextWindowTokens": 12000},
                {"id": "leaderboard-uuid", "name": "Display name", "scores": {"code": 0.8}},
                dict(MODELS[0], id="explicit-uuid")]
        result = aa.numerical_population(page(rows), source_url="https://example.test/source")
        self.assertEqual(len(result["measurements"]), 3)
        unlabelled = result["measurements"][0]
        self.assertEqual(unlabelled["source_id"], "source-uuid")
        self.assertIsNone(unlabelled["effort"])
        self.assertIn({"path": "scores.gpqa", "value": 0.7}, unlabelled["numeric_fields"])
        self.assertEqual(result["unresolved"][1]["source_id"], "leaderboard-uuid")
        self.assertEqual(result["measurements"][2]["effort"], "max")
        self.assertEqual(result["population"]["brand-2-sol"]["max"]["source_id"], "explicit-uuid")
        self.assertFalse(result["catalogue_complete"])

    def test_creator_prefixed_comparison_and_unrelated_slug_are_distinguished(self):
        """A creator prefix can identify the requested page; unrelated rows cannot."""
        row = dict(MODELS[0], slug="creator-brand-2-sol")
        unscored = {"slug": "brand-2-sol-low", "intelligenceIndex": None}
        variants = aa.parse_variants(page([row, MODELS[-1], unscored]), "brand-2-sol")
        self.assertEqual(set(variants), {"max"})
        self.assertEqual(variants["max"]["index"], 57.3)

    def test_nested_source_arrays_and_malformed_comparison_rows_are_explicit(self):
        """Arrays preserve numeric paths, nulls and unknowns without scalar coercion."""
        row = dict(MODELS[0], nested=[1.5, None, "unknown", True])
        entry = aa.numerical_population(page([row]))["measurements"][0]
        self.assertIn({"path": "nested[0]", "value": 1.5}, entry["numeric_fields"])
        self.assertIn({"path": "nested[1]", "status": "absent"}, entry["field_inventory"])
        self.assertIn({"path": "nested[2]", "status": "unknown"}, entry["field_inventory"])
        for invalid in ("not-an-array", [1]):
            with self.subTest(invalid=invalid), self.assertRaises(aa.LayoutError):
                aa.numerical_population(page(invalid))

    def test_duplicate_measurement_identity_is_not_silently_overwritten(self):
        """Conflicting rows require source reconciliation before census capture."""
        with self.assertRaises(aa.LayoutError):
            aa.numerical_population(page([MODELS[0], MODELS[0]]))

    def test_nonfinite_task_scores_are_not_measurements(self):
        """NaN and infinite values cannot enter task constraints."""
        variants = aa.parse_variants(page([dict(MODELS[0], gpqa=float("inf"))]), "brand-2-sol")
        self.assertNotIn("gpqa", variants["max"]["tasks"])

    def test_task_scored_row_without_intelligence_index_is_retained(self):
        """Models with finite task evals but no aggregate index enter the multi-dimensional pool."""
        task_only = {
            "slug": "k-exaone",
            "intelligenceIndex": None,
            "price1mInputTokens": None,
            "price1mOutputTokens": None,
            "ifbench": 0.647,
            "gpqa": 0.783,
            "livecodebench": 0.768,
        }
        empty_row = {"slug": "k-exaone-non-reasoning", "intelligenceIndex": None}
        variants, listed = aa.parse_page(page([task_only, empty_row]), "k-exaone")
        self.assertEqual(set(variants), {"max"})
        self.assertIsNone(variants["max"]["index"])
        self.assertEqual(
            variants["max"]["tasks"],
            {"ifbench": 0.647, "gpqa": 0.783, "livecodebench": 0.768},
        )
        self.assertEqual(listed, 1)

    def test_task_only_row_does_not_overwrite_indexed_row_for_same_effort(self):
        indexed = {
            "slug": "brand-2-sol",
            "effort": {"slug": "max"},
            "intelligenceIndex": 57.3,
            "price1mInputTokens": 2,
            "price1mOutputTokens": 10,
            "gpqa": 0.80,
        }
        task_only_dup = {
            "slug": "creator-brand-2-sol",
            "effort": {"slug": "max"},
            "intelligenceIndex": None,
            "gpqa": 0.79,
        }
        variants, _ = aa.parse_page(page([indexed, task_only_dup]), "brand-2-sol")
        self.assertEqual(variants["max"]["index"], 57.3)
        self.assertEqual(variants["max"]["tasks"]["gpqa"], 0.80)

    def test_splits_effort_variants(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertEqual(sorted(variants), ["high", "low", "max"])
        self.assertEqual(variants["max"]["index"], 57.3)
        self.assertEqual(variants["high"]["in"], 2)

    def test_task_scores_travel_with_each_rung(self):
        variants = aa.parse_variants(page(MODELS), "brand-2-sol")
        self.assertEqual(variants["max"]["tasks"], {
            "livecodebench": 0.81, "tau2": 0.72, "calendarBench": 0.88,
            "automationBenchPartialScore": 0.66,
        })
        self.assertEqual(variants["max"]["numeric"]["intelligenceIndex"], 57.3)
        self.assertEqual(variants["max"]["numeric_fields"][0]["path"], "intelligenceIndex")
        self.assertIn({"path": "mmmuPro", "status": "absent"}, variants["max"]["field_inventory"])
        self.assertEqual(variants["max"]["source"]["slug"], "brand-2-sol")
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

    def test_main_schema_six_recovers_calendar_and_refetches_dropped_rungs(self):
        entry = {"schema": 6, "fetched": time.time(), "variants": {"max": {
            "index": 57.3, "numeric": {"calendarbench": 0.76}, "tasks": {"gpqa": 0.8},
        }}}
        cache = {"brand-2-sol": entry}
        variants, error = aa.get_variants("brand-2-sol", cache, fetch=lambda _: self.fail("not due"))
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["tasks"], {"calendarBench": 0.76, "gpqa": 0.8})
        self.assertFalse(aa.cache_complete(cache))
        low = {"slug": "brand-2-sol-low", "calendarBench": 0.5}
        self.assertEqual(aa.refresh_stale(cache, fetch=lambda _: page([MODELS[0], low])), 1)
        self.assertEqual(cache["brand-2-sol"]["variants"]["low"]["tasks"], {"calendarBench": 0.5})
        self.assertTrue(aa.cache_complete(cache))

    def test_listed_unscored_refetch_settles_upgrade_debt_without_repeating(self):
        cache = {"brand-2-sol": {"schema": 6, "fetched": 10,
                                 "variants": {"max": {
                                     "index": 40, "numeric": {"intelligenceIndex": 40}}}}}
        calls = []

        def unscored(url):
            calls.append(url)
            return page([{"slug": "brand-2-sol"}])

        first = aa.refresh_stale(cache, fetch=unscored)
        self.assertNotIn("upgraded_from", cache["brand-2-sol"])
        self.assertIn("unscored_at", cache["brand-2-sol"])
        self.assertFalse(aa.cache_complete(cache))
        second = aa.refresh_stale(cache, fetch=unscored)
        self.assertEqual((first, second), (1, 0))
        self.assertEqual(calls, [aa.DEFAULT_BASE + "brand-2-sol"])
        self.assertEqual(aa.get_variants("brand-2-sol", cache, fetch=lambda _: self.fail("not due")),
                         ({}, "aa_unscored"))

    def test_unscored_renamed_target_settles_the_alias_upgrade_debt(self):
        from unittest.mock import patch

        alias, canonical = "brand-2-sol-extra", "brand-2-sol"
        cache = {alias: {"schema": 6, "fetched": 10,
                        "variants": {"max": {"index": 40,
                                              "numeric": {"intelligenceIndex": 40}}},
                        "resolved_slug": canonical}}
        calls = []

        def unscored(url):
            calls.append(url)
            if url.endswith("/" + alias):
                raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())
            if url.endswith("/sitemap.xml"):
                return f"<urlset><url><loc>{aa.DEFAULT_BASE}{canonical}</loc></url></urlset>"
            return page([{"slug": canonical}])

        with patch.dict(aa._index_cache, clear=True), patch.dict(aa._resolved, {}, clear=True):
            first = aa.refresh_stale(cache, fetch=unscored)
            self.assertNotIn("upgraded_from", cache[alias])
            self.assertIn("unscored_at", cache[alias])
            second = aa.refresh_stale(cache, fetch=unscored)
        self.assertEqual((first, second), (1, 0))
        self.assertEqual(calls.count(aa.DEFAULT_BASE + alias), 1)
        self.assertEqual(calls.count(aa.DEFAULT_BASE + canonical), 1)
        self.assertEqual(aa.get_variants(alias, cache, fetch=lambda _: self.fail("not due")),
                         ({}, "aa_unscored"))

    def test_schema_six_debt_keeps_its_place_in_the_bounded_queue(self):
        cache = {f"model-{n}": {"schema": 6, "fetched": n, "variants": {"max": {"index": 1}}}
                 for n in range(aa.UPGRADE_REFETCH_PER_TICK + 1)}
        cache["model-0"].update(upgraded_from=5, refetch_tried=10)
        calls = []

        def offline(url):
            calls.append(url)
            raise OSError("offline")

        aa.refresh_stale(cache, fetch=offline)
        self.assertEqual(len(calls), aa.UPGRADE_REFETCH_PER_TICK)
        self.assertNotIn(aa.DEFAULT_BASE + "model-0", calls)
        self.assertEqual(cache["model-0"]["upgraded_from"], 5)
        self.assertFalse(aa.cache_complete(cache))

    def test_calendarbench_schema_refetches_old_cached_scores(self):
        # A stale entry predating CalendarBench cannot answer for the
        # calendar coordinate; refresh_stale refetches it and the fresh parse
        # carries the calendarBench score at the current schema.
        cache = {"brand-2-sol": {
            "fetched": 10, "schema": aa.CACHE_SCHEMA - 1,
            "variants": {"max": {"index": 57.3, "in": 2, "out": 10}},
        }}
        fetched = []

        def fetch(url):
            fetched.append(url)
            return page(MODELS)

        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 1)
        self.assertEqual(len(fetched), 1)
        self.assertEqual(
            cache["brand-2-sol"]["variants"]["max"]["tasks"]["calendarBench"], 0.88)
        self.assertEqual(cache["brand-2-sol"]["schema"], aa.CACHE_SCHEMA)

    def test_fresh_schema_5_entry_upgrades_in_place_and_owes_one_refetch(self):
        # A fresh schema-5 entry holds every published number in ``numeric``,
        # so its rungs answer at once after the in-place upgrade; it still owes
        # one refetch (``upgraded_from``) because schema 5 may have dropped a
        # row only the calendar score carried, and refresh_stale pays that.
        cache = {"brand-2-sol": {
            "fetched": time.time(), "schema": 5,
            "variants": {"max": {"index": 57.3, "in": 2, "out": 10,
                                 "numeric": {"intelligenceIndex": 57.3,
                                             "calendarBench": 0.88},
                                 "tasks": {}}},
        }}

        def fetch(url):
            raise AssertionError("an upgraded entry answers inside its TTL")

        variants, error = aa.get_variants(
            "brand-2-sol", cache, ttl=3600, fetch=fetch,
        )
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["tasks"]["calendarBench"], 0.88)
        self.assertEqual(cache["brand-2-sol"]["schema"], aa.CACHE_SCHEMA)
        self.assertEqual(cache["brand-2-sol"]["upgraded_from"], 5)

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

    def test_task_fields_are_matched_regardless_of_published_case(self):
        """AA renamed ``frontierCode20`` to ``frontiercode20``; the score is the same eval."""
        row = dict(MODELS[0], frontiercode20=71.0, frontiercode=64.0,
                   automationbenchPartialScore=0.5)
        del row["automationBenchPartialScore"]
        tasks = aa.parse_variants(page([row]), "brand-2-sol")["max"]["tasks"]
        self.assertEqual(tasks["frontierCode20"], 71.0)
        self.assertEqual(tasks["frontierCode"], 64.0)
        self.assertEqual(tasks["automationBenchPartialScore"], 0.5)
        self.assertNotIn("frontiercode20", tasks)
        census = aa.numerical_population(page([row]))["population"]["brand-2-sol"]["max"]
        self.assertEqual(census["tasks"]["frontierCode20"], 71.0)
        # ``numeric`` keeps the publisher's spelling.
        self.assertEqual(census["numeric"]["frontiercode20"], 71.0)

    def test_exact_case_wins_over_another_spelling(self):
        row = dict(MODELS[0], frontierCode20=80.0, frontiercode20=10.0)
        tasks = aa.parse_variants(page([row]), "brand-2-sol")["max"]["tasks"]
        self.assertEqual(tasks["frontierCode20"], 80.0)

    def test_a_field_published_under_another_case_is_not_absent(self):
        row = dict(MODELS[0], frontiercode20=71.0)
        inventory = aa.parse_variants(page([row]), "brand-2-sol")["max"]["field_inventory"]
        self.assertNotIn({"path": "frontierCode20", "status": "absent"}, inventory)
        self.assertIn({"path": "mmmuPro", "status": "absent"}, inventory)

    def test_a_canonical_task_field_is_inventoried_once_and_never_while_measured(self):
        """A null under another spelling is absent; an exact null is not listed twice."""
        def canonical(extra):
            rung = aa.parse_variants(page([dict(MODELS[0], **extra)]), "brand-2-sol")["max"]
            return (rung.get("tasks", {}).get("frontierCode20"),
                    [i for i in rung["field_inventory"] if i["path"] == "frontierCode20"])

        absent = {"path": "frontierCode20", "status": "absent"}
        self.assertEqual(canonical({"frontiercode20": None}), (None, [absent]))
        self.assertEqual(canonical({"frontierCode20": None}), (None, [absent]))
        self.assertEqual(canonical({"frontierCode20": "n/a"}),
                         (None, [{"path": "frontierCode20", "status": "unknown"}]))
        self.assertEqual(canonical({"frontierCode20": None, "frontiercode20": 71.0}), (71.0, []))

    def test_a_case_renamed_null_task_field_is_inventoried_once(self):
        """``"frontiercode20": null`` with no exact key was listed under both spellings."""
        for extra in ({"frontiercode20": None}, {"frontiercode20": "n/a"},
                      {"frontiercode20": None, "frontierCode20": None}):
            inventory = aa.parse_variants(page([dict(MODELS[0], **extra)]), "brand-2-sol")["max"]["field_inventory"]
            paths = [i["path"] for i in inventory if i["path"].lower() == "frontiercode20"]
            self.assertEqual(paths, ["frontierCode20"], extra)

    def test_an_exact_case_leaf_wins_whatever_the_key_order(self):
        """``frontiercode20=None`` before ``frontierCode20="n/a"`` recorded ``absent``."""
        for extra in ({"frontiercode20": None, "frontierCode20": "n/a"},
                      {"frontierCode20": "n/a", "frontiercode20": None}):
            row = {**MODELS[0], **extra}
            inventory = aa.parse_variants(page([row]), "brand-2-sol")["max"]["field_inventory"]
            self.assertEqual(
                [i for i in inventory if i["path"].lower() == "frontiercode20"],
                [{"path": "frontierCode20", "status": "unknown"}], list(extra))

    def test_census_inventory_never_calls_a_measured_task_absent(self):
        row = dict(MODELS[0], frontierCode20=None, frontiercode20=71.0)
        census = aa.numerical_population(page([row]))["population"]["brand-2-sol"]["max"]
        self.assertEqual(census["tasks"]["frontierCode20"], 71.0)
        self.assertEqual(
            [i for i in census["field_inventory"] if i["path"].lower() == "frontiercode20"], [])

    def test_a_task_measured_by_a_merged_row_is_not_left_absent(self):
        """The indexed row has no code score; a task-only row of the same effort does."""
        task_only = {"slug": "brand-2-sol", "effort": {"slug": "max"},
                     "intelligenceIndex": None, "frontiercode20": 71.0}
        for rows in ([MODELS[0], task_only], [task_only, MODELS[0]]):
            with self.subTest(first=rows[0].get("intelligenceIndex")):
                rung = aa.parse_variants(page(rows), "brand-2-sol")["max"]
                self.assertEqual(rung["tasks"]["frontierCode20"], 71.0)
                self.assertNotIn({"path": "frontierCode20", "status": "absent"},
                                 rung["field_inventory"])

    def test_upgrade_cache_counts_what_it_upgrades_without_a_fetch(self):
        cache = {
            "five": {"fetched": 1, "schema": 5, "variants": {"max": {"numeric": {"frontiercode": 3.0}}}},
            "four": {"fetched": 1, "schema": 4, "variants": {"max": {"index": 1}}},
            "current": {"fetched": 1, "schema": aa.CACHE_SCHEMA, "variants": {}},
        }
        self.assertEqual(aa.upgrade_cache(cache), 1)
        self.assertEqual(aa.upgrade_cache(cache), 0)
        self.assertEqual(cache["five"]["schema"], aa.CACHE_SCHEMA)
        self.assertEqual(cache["four"]["schema"], 4)

    def test_task_fields_do_not_collide_when_case_is_folded(self):
        self.assertEqual(len({f.lower() for f in aa.TASK_FIELDS}), len(aa.TASK_FIELDS))

    @staticmethod
    def _schema_5(**variant):
        return {"brand-2-sol": {"fetched": 10, "schema": 5, "variants": {"max": {
            "index": 57.3, "in": 2, "out": 10,
            "numeric": {"intelligenceIndex": 57.3, "frontiercode20": 71.0, "gpqa": 0.8},
            "tasks": {"gpqa": 0.8},
            "field_inventory": [{"path": "frontierCode20", "status": "absent"},
                                {"path": "mmmuPro", "status": "absent"}],
            "source": {"slug": "brand-2-sol", "task_fields": ["gpqa"]},
            **variant,
        }}}}

    def test_a_previous_schema_entry_recovers_tasks_from_numeric_without_a_fetch(self):
        """Schema-5 rows kept ``frontiercode20`` in ``numeric``; the rungs answer at once."""
        cache = self._schema_5()

        def fetch(url):
            raise AssertionError("an upgraded entry answers inside its TTL")

        self.assertEqual(aa.upgrade_cache(cache), 1)
        entry = cache["brand-2-sol"]
        self.assertEqual(entry["schema"], aa.CACHE_SCHEMA)
        rung = entry["variants"]["max"]
        self.assertEqual(rung["tasks"], {"gpqa": 0.8, "frontierCode20": 71.0})
        self.assertEqual(rung["source"]["task_fields"], ["frontierCode20", "gpqa"])
        self.assertEqual(rung["field_inventory"], [{"path": "mmmuPro", "status": "absent"}])
        variants, error = aa.get_variants("brand-2-sol", cache, ttl=1e12, fetch=fetch)
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["tasks"]["frontierCode20"], 71.0)

    def test_an_upgraded_entry_still_owes_one_refetch(self):
        """Schema 5 dropped whole rows only a case-renamed task scored; ``numeric`` cannot show them."""
        cache = self._schema_5()

        def offline(url):
            raise OSError("offline")

        # A failed refetch keeps the upgraded rungs answering and is retried.
        self.assertEqual(aa.refresh_stale(cache, fetch=offline), 0)
        self.assertEqual(cache["brand-2-sol"]["variants"]["max"]["tasks"]["frontierCode20"], 71.0)
        self.assertEqual(cache["brand-2-sol"]["upgraded_from"], 5)
        task_only = {"slug": "brand-2-sol-low", "effort": {"slug": "low"},
                     "intelligenceIndex": None, "frontiercode20": 40.0}
        fetched = []

        def fetch(url):
            fetched.append(url)
            return page([MODELS[0], task_only])

        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 1)
        self.assertEqual(len(fetched), 1)
        self.assertNotIn("upgraded_from", cache["brand-2-sol"])
        self.assertEqual(cache["brand-2-sol"]["variants"]["low"]["tasks"], {"frontierCode20": 40.0})
        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 0)
        self.assertEqual(len(fetched), 1)

    def test_the_upgrade_refetch_debt_is_paid_a_few_pages_per_tick(self):
        """76 upgraded pages must not become 76 fetches in one tick."""
        cache = {}
        for number in range(aa.UPGRADE_REFETCH_PER_TICK * 2 + 1):
            cache["brand-2-sol-%d" % number] = self._schema_5()["brand-2-sol"]
            cache["brand-2-sol-%d" % number]["fetched"] = number
        fetched = []

        def fetch(url):
            fetched.append(url)
            return page([dict(MODELS[0], slug=url.rsplit("/", 1)[1])])

        paid = aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(paid, len(fetched))
        self.assertEqual(len(fetched), aa.UPGRADE_REFETCH_PER_TICK)
        # Oldest first, and the rest are still answering from their upgraded rungs.
        self.assertTrue(all(url.endswith("-%d" % n) for url, n in
                            zip(fetched, range(aa.UPGRADE_REFETCH_PER_TICK))))
        owing = [s for s, e in cache.items() if "upgraded_from" in e]
        self.assertEqual(len(owing), aa.UPGRADE_REFETCH_PER_TICK + 1)
        for _ in range(2):
            aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual([s for s, e in cache.items() if "upgraded_from" in e], [])
        self.assertEqual(len(fetched), aa.UPGRADE_REFETCH_PER_TICK * 2 + 1)

    def test_a_failing_refetch_does_not_hold_the_whole_budget(self):
        cache = {}
        for number in range(aa.UPGRADE_REFETCH_PER_TICK + 2):
            cache["brand-2-sol-%d" % number] = self._schema_5()["brand-2-sol"]
            cache["brand-2-sol-%d" % number]["fetched"] = number
        broken = {"brand-2-sol-%d" % n for n in range(aa.UPGRADE_REFETCH_PER_TICK)}

        def fetch(url):
            slug = url.rsplit("/", 1)[1]
            if slug in broken:
                raise OSError("offline")
            return page([dict(MODELS[0], slug=slug)])

        aa.refresh_stale(cache, fetch=fetch)
        aa.refresh_stale(cache, fetch=fetch)
        owing = {s for s, e in cache.items() if "upgraded_from" in e}
        self.assertEqual(owing, broken)
        self.assertEqual(cache["brand-2-sol-0"]["fetched"], 0)

    def _resolve_to_creator_slug(self):
        def fetch(url):
            fetch.calls.append(url)
            if url.endswith("/brand-2-sol"):
                raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())
            return page([dict(MODELS[0], slug="creator-brand-2-sol")])

        fetch.calls = []
        original = (aa.resolve_slug, aa.model_index, dict(aa._resolved))
        aa.resolve_slug = lambda slug, index: ("creator-brand-2-sol", None)
        aa.model_index = lambda **kwargs: {}

        def restore():
            aa.resolve_slug, aa.model_index = original[0], original[1]
            aa._resolved.clear()
            aa._resolved.update(original[2])

        self.addCleanup(restore)
        return fetch

    def test_a_refetch_that_resolves_to_another_slug_pays_the_debt(self):
        cache = self._schema_5()
        fetch = self._resolve_to_creator_slug()
        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 1)
        self.assertNotIn("upgraded_from", cache["brand-2-sol"])
        fetch.calls.clear()
        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 0)
        self.assertEqual(fetch.calls, [])

    def test_an_entry_refused_an_upgrade_is_settled_by_a_resolved_refetch(self):
        """An undecidable schema-5 entry kept 404ing and refetching both URLs every tick."""
        cache = self._schema_5(numeric={"intelligenceIndex": 57.3,
                                        "frontiercode20": 80.0, "frontierCode20": 10.0})
        fetch = self._resolve_to_creator_slug()
        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 1)
        self.assertEqual(cache["brand-2-sol"]["schema"], aa.CACHE_SCHEMA)
        fetch.calls.clear()
        self.assertEqual(aa.refresh_stale(cache, fetch=fetch), 0)
        self.assertEqual(fetch.calls, [])

    def test_a_cached_redirect_is_remembered_by_a_new_process(self):
        """Both names stayed in the cache, but only ``_resolved`` knew they were one model."""
        cache = self._schema_5()
        aa.refresh_stale(cache, fetch=self._resolve_to_creator_slug())
        self.assertEqual(cache["brand-2-sol"]["resolved_slug"], "creator-brand-2-sol")
        aa._resolved.clear()
        aa.remember_resolutions(json.loads(json.dumps(cache)))
        self.assertEqual(aa.resolved_slug("brand-2-sol"), "creator-brand-2-sol")

    def test_a_redirect_reads_its_targets_current_variants(self):
        """The redirect copy kept 57.3 after the published page was refetched at 61.0."""
        cache = self._schema_5()
        fetch = self._resolve_to_creator_slug()
        aa.refresh_stale(cache, fetch=fetch)
        aa.get_variants("creator-brand-2-sol", cache, force=True, fetch=lambda url: page(
            [dict(MODELS[0], slug="creator-brand-2-sol", intelligenceIndex=61.0)]))
        self.assertEqual(cache["brand-2-sol"]["variants"]["max"]["index"], 57.3)
        fetch.calls.clear()
        variants, error = aa.get_variants("brand-2-sol", cache, ttl=1e12, fetch=fetch)
        self.assertEqual((variants["max"]["index"], error), (61.0, None))
        self.assertEqual(fetch.calls, [])

    def test_a_name_that_serves_its_own_page_drops_its_redirect(self):
        cache = self._schema_5()
        aa.refresh_stale(cache, fetch=self._resolve_to_creator_slug())
        self.assertEqual(aa.resolved_slug("brand-2-sol"), "creator-brand-2-sol")
        variants, error = aa.get_variants("brand-2-sol", cache, force=True,
                                          fetch=lambda url: page([MODELS[0]]))
        self.assertIsNone(error)
        self.assertEqual(aa.resolved_slug("brand-2-sol"), "brand-2-sol")
        self.assertNotIn("resolved_slug", cache["brand-2-sol"])
        self.assertNotIn("resolved_to", cache["brand-2-sol"])

    def test_the_exact_spelling_wins_when_two_rows_of_one_effort_merge(self):
        indexed = dict(MODELS[0], frontiercode20=10.0)
        task_only = {"slug": "brand-2-sol", "effort": {"slug": "max"},
                     "intelligenceIndex": None, "frontierCode20": 80.0}
        for rows in ([indexed, task_only], [task_only, indexed]):
            with self.subTest(first=rows[0].get("intelligenceIndex")):
                rung = aa.parse_variants(page(rows), "brand-2-sol")["max"]
                self.assertEqual(rung["tasks"]["frontierCode20"], 80.0)

    def test_an_undecidable_schema_5_entry_is_refetched_not_upgraded(self):
        """Two spellings, or a leaf beside a synthesised ``absent``, cannot be resolved from the cache."""
        for variant in (
            {"numeric": {"intelligenceIndex": 57.3, "frontiercode20": 80.0, "frontierCode20": 10.0}},
            {"numeric": {"intelligenceIndex": 57.3},
             "field_inventory": [{"path": "frontiercode20", "status": "unknown"},
                                 {"path": "frontierCode20", "status": "absent"}]},
        ):
            with self.subTest(variant=variant):
                cache = self._schema_5(**variant)
                self.assertEqual(aa.upgrade_cache(cache), 0)
                self.assertEqual(cache["brand-2-sol"]["schema"], 5)

    def test_get_variants_migrates_a_previous_schema_entry_in_place(self):
        cache = {"brand-2-sol": {"fetched": 10, "schema": 5, "variants": {"max": {
            "index": 1, "numeric": {"frontiercode": 3.0}}}}}

        def fetch(url):
            raise AssertionError("no fetch")

        variants, error = aa.get_variants("brand-2-sol", cache, ttl=1e12, fetch=fetch)
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["tasks"], {"frontierCode": 3.0})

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
    def test_cached_negative_and_scoreless_rows_do_not_invent_scores(self):
        """Recent missing evidence is reusable without another network request."""
        import time
        from unittest.mock import Mock

        for entry, expected in (({"score": None, "error": "no_aa_entry"}, {"missing": "no_aa_entry"}),
                                ({"score": None}, {})):
            fetch = Mock(side_effect=AssertionError("unexpected request"))
            cache = {"missing": {**entry, "fetched": time.time()}}
            scores, errors = aa.get_decision_scores(["missing"], cache, fetch=fetch)
            self.assertEqual(scores, {})
            self.assertEqual(errors, expected)
            fetch.assert_not_called()

    def test_failed_refresh_reports_layout_and_transport_outcomes_separately(self):
        """A layout failure reuses prior evidence; a transport failure stays unresolved."""
        from unittest.mock import Mock

        for failure in (aa.LayoutError("missing_score"), OSError("offline"),
                        urllib.error.HTTPError("https://example.test", 503, "x", Message(), io.BytesIO(b""))):
            with self.subTest(failure=type(failure).__name__):
                cached = {"score": 42, "fetched": 0}
                scores, errors = aa.get_decision_scores(["old"], {"old": cached},
                    fetch=Mock(side_effect=failure), force=True)
                expected = "missing_score" if isinstance(failure, aa.LayoutError) else "fetch_error"
                self.assertEqual(errors, {"old": expected})
                self.assertEqual(scores, {"old": cached} if isinstance(failure, aa.LayoutError) else {})
        scores, errors = aa.get_decision_scores(["new"], {}, fetch=Mock(side_effect=aa.LayoutError("missing_score")))
        self.assertEqual(scores, {})
        self.assertEqual(errors, {"new": "missing_score"})

    def test_invalid_prose_number_is_not_a_score(self):
        """Malformed decimal text remains missing rather than reaching the solver."""
        with self.assertRaises(aa.LayoutError):
            aa.parse_decision_page("scores 1.2.3 on the Artificial Analysis Decision Index")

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
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))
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
            raise urllib.error.HTTPError(url, code, "x", Message(), io.BytesIO(b""))
        return call

    def test_404_is_a_skip_not_a_layout_break(self):
        # The 404 is a skip, not a layout break -- but an absence is certified
        # only by a readable sitemap, and this fetch fails for the sitemap too,
        # so the unconfirmed 404 reports the transport failure like a 5xx.
        variants, error = aa.get_variants("brand-9-sol", {}, fetch=self.fetch(404))
        self.assertEqual((variants, error), ({}, "fetch_error"))

    def test_confirmed_404_of_an_uncached_slug_is_no_aa_entry(self):
        from unittest.mock import patch

        def call(url):
            if url.endswith("/sitemap.xml"):
                return ("<urlset>"
                        "<url><loc>https://artificialanalysis.ai/models/other-model</loc>"
                        "</url></urlset>")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        with patch.dict(aa._index_cache, clear=True):
            variants, error = aa.get_variants("brand-9-sol", {}, fetch=call)
        self.assertEqual((variants, error), ({}, "no_aa_entry"))

    def test_other_http_errors_stay_structural(self):
        variants, error = aa.get_variants("brand-2-sol", {}, fetch=self.fetch(503))
        self.assertEqual((variants, error), ({}, "fetch_error"))


class WithdrawnEntryCompletenessTest(unittest.TestCase):
    """A page AA withdrew must not hold the base-form capture open forever."""

    DIMENSIONS = types.MappingProxyType(
        {"code": "livecodebench", "calendar": "calendarBench"})
    INDEX = frozenset({"brand-2-sol", "other-model"})

    def cache(self):
        return {
            "withdrawn-model": {
                "fetched": 10, "schema": 5,
                "variants": {"max": {"index": 40, "in": 1, "out": 1,
                                     "tasks": {"livecodebench": 0.5}}},
            },
            "brand-2-sol": {
                "fetched": __import__("time").time(), "schema": aa.CACHE_SCHEMA,
                "variants": {"max": {"index": 57.3, "in": 2, "out": 10,
                                     "tasks": {"livecodebench": 0.81,
                                               "calendarBench": 0.88}}},
            },
        }

    def setUp(self):
        from unittest.mock import patch
        patcher = patch.dict(aa._index_cache, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fetch(self, code):
        # The sitemap answers with INDEX; every model page answers ``code``.
        def call(url):
            if url.endswith("/sitemap.xml"):
                return "<urlset>" + "".join(
                    f"<url><loc>https://artificialanalysis.ai/models/{s}</loc></url>"
                    for s in sorted(self.INDEX)
                ) + "</urlset>"
            raise urllib.error.HTTPError(url, code, "x", Message(), io.BytesIO(b""))
        return call

    def migrate(self, cache):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from auto_router_pool import psychometrics

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.json"
            path.write_text(json.dumps({
                "version": psychometrics.LEGACY_BASE_FORM_VERSION,
                "fields": {"code": "livecodebench"},
                "observed": {"code": {"withdrawn-model": 0.5, "brand-2-sol": 0.81}},
            }))
            population = {
                slug: entry.get("variants") or {} for slug, entry in cache.items()
            }
            with patch.object(aa, "model_index", return_value=self.INDEX):
                complete = aa.cache_complete(cache)
            return psychometrics.load_base_form(
                path, population, dict(self.DIMENSIONS), complete=complete,
            )

    def test_confirmed_404_stops_blocking_completeness_and_calendar_migrates(self):
        from unittest.mock import patch

        cache = self.cache()
        with patch.object(aa, "model_index", return_value=self.INDEX):
            for _ in range(2):
                aa.refresh_stale(cache, fetch=self.fetch(404))
        self.assertTrue(aa.cache_complete(cache))
        form, status = self.migrate(cache)
        self.assertIn("migrated", status)
        self.assertEqual(form["observed"]["calendar"], {"brand-2-sol": 0.88})
        # The withdrawn model's certified legacy scores are not rewritten.
        self.assertEqual(form["observed"]["code"]["withdrawn-model"], 0.5)

    def test_transient_failure_on_refetch_still_blocks_completeness(self):
        from unittest.mock import patch

        for failure in (self.fetch(503), self.fetch(429), self.fetch_offline):
            with self.subTest(failure=failure):
                cache = self.cache()
                with patch.object(aa, "model_index", return_value=self.INDEX):
                    for _ in range(2):
                        aa.refresh_stale(cache, fetch=failure)
                self.assertFalse(aa.cache_complete(cache))
                form, status = self.migrate(cache)
                self.assertTrue(status.startswith("deferred"))
                self.assertNotIn("calendar", form["observed"])

    def test_404_with_unreadable_index_is_not_confirmed_absence(self):
        # An unreadable sitemap means the renamed-page lookup could not run,
        # so the 404 alone does not prove the model is gone from AA.
        def fetch(url):
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        cache = self.cache()
        aa.refresh_stale(cache, fetch=fetch)
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertFalse(aa.cache_complete(cache))

    def test_confirmed_withdrawal_after_unscored_page_completes_capture(self):
        from auto_router_pool import psychometrics

        dimensions = {"code": "livecodebench", "calendar": "calendarBench"}
        cache = self.cache()
        withdrawn = cache["withdrawn-model"]
        withdrawn["schema"] = aa.CACHE_SCHEMA
        withdrawn["upgraded_from"] = aa.CACHE_SCHEMA - 1
        withdrawn["unscored_at"] = time.time() - 1
        withdrawn["unscored_base"] = aa.site_root(aa.DEFAULT_BASE)
        withdrawn["variants"] = {"max": {"index": 40,
                                          "tasks": {"livecodebench": 0.5}}}
        calls = []
        def fetch(url):
            calls.append(url)
            return self.fetch(404)(url)

        aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(withdrawn["absent_schema"], aa.CACHE_SCHEMA)
        self.assertEqual([url for url in calls if not url.endswith("/sitemap.xml")],
                         [aa.DEFAULT_BASE + "withdrawn-model"])
        self.assertNotIn("unscored_at", withdrawn)
        self.assertTrue(aa.cache_complete(cache))
        form, status = psychometrics.load_base_form(
            None, {slug: entry.get("variants") or {} for slug, entry in cache.items()},
            dimensions, complete=aa.cache_complete(cache),
        )
        self.assertEqual(status, "captured")
        self.assertEqual(form["observed"]["code"],
                         {"withdrawn-model": 0.5, "brand-2-sol": 0.81})

    def test_unreadable_sitemap_keeps_unscored_capture_blocked(self):
        cache = self.cache()
        entry = cache["withdrawn-model"]
        entry["schema"] = aa.CACHE_SCHEMA
        entry["unscored_at"] = time.time() - 1
        entry["unscored_base"] = aa.site_root(aa.DEFAULT_BASE)

        def unavailable(url):
            if url.endswith("/sitemap.xml"):
                raise OSError("offline")
            raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())

        variants, error = aa.get_variants("withdrawn-model", cache, fetch=unavailable, force=True)
        self.assertEqual((variants, error), ({}, "fetch_error"))
        self.assertIn("unscored_at", entry)
        self.assertNotIn("absent_schema", entry)
        self.assertFalse(aa.cache_complete(cache))

    def test_republished_page_clears_the_absence_mark(self):
        from unittest.mock import patch

        cache = self.cache()
        with patch.object(aa, "model_index", return_value=self.INDEX):
            aa.refresh_stale(cache, fetch=self.fetch(404))
        republished = [dict(MODELS[0], slug="withdrawn-model")]
        _, error = aa.get_variants(
            "withdrawn-model", cache, force=True, fetch=lambda url: page(republished),
        )
        self.assertIsNone(error)
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertEqual(cache["withdrawn-model"]["schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    @staticmethod
    def fetch_offline(url):
        raise OSError("offline")


class StaleIndexAndSettledAbsentTest(unittest.TestCase):
    """A 404 certifies absence only against a sitemap read this tick, and a
    settled absent entry is never refetched again."""

    INDEX_XML = "<urlset>" + "".join(
        f"<url><loc>https://artificialanalysis.ai/models/{s}</loc></url>"
        for s in ("brand-2-sol", "other-model")
    ) + "</urlset>"

    def cache(self):
        return {
            "withdrawn-model": {
                "fetched": 10, "schema": 5,
                "variants": {"max": {"index": 40, "in": 1, "out": 1}},
            },
            "brand-2-sol": {
                "fetched": __import__("time").time(), "schema": aa.CACHE_SCHEMA,
                "variants": {"max": {"index": 57.3, "in": 2, "out": 10}},
            },
        }

    def test_current_index_confirms_absence_and_completes(self):
        # A freshly readable sitemap that carries no renamed page for the slug
        # lets the 404 certify absence; completeness then passes.
        cache = self.cache()
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return self.INDEX_XML
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertIn("https://artificialanalysis.ai/sitemap.xml", calls)
        self.assertEqual(cache["withdrawn-model"]["absent_schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    def setUp(self):
        from unittest.mock import patch
        patcher = patch.dict(aa._index_cache, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_exact_cached_slug_needs_current_evidence(self):
        for sitemap, expected in ((None, "fetch_error"), ("withdrawn-model", "fetch_error"),
                                  ("other-model", "no_aa_entry")):
            for cached in (True, False):
                with self.subTest(sitemap=sitemap, cached=cached):
                    cache = self.cache() if cached else {}
                    aa._index_cache[PUBLIC] = (time.time(), {"withdrawn-model"})
                    calls = []

                    def fetch(url, calls=calls, sitemap=sitemap):
                        calls.append(url)
                        if url.endswith("/sitemap.xml"):
                            if not sitemap:
                                raise OSError("offline")
                            return f"<urlset><url><loc>https://artificialanalysis.ai/models/{sitemap}</loc></url></urlset>"
                        raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())

                    variants, error = aa.get_variants("withdrawn-model", cache, force=True, fetch=fetch)
                    self.assertEqual(calls, [aa.DEFAULT_BASE + "withdrawn-model",
                                             "https://artificialanalysis.ai/sitemap.xml"])
                    self.assertEqual(error, expected)
                    if cached:
                        expected_variants = ({} if expected == "no_aa_entry" else
                                             self.cache()["withdrawn-model"]["variants"])
                        self.assertEqual(variants, expected_variants)
                        self.assertEqual(aa.cache_complete(cache), expected == "no_aa_entry")
                    else:
                        self.assertEqual(cache, {})

    def test_public_and_mirror_indexes_never_supply_each_others_renames(self):
        public, mirror = "https://artificialanalysis.ai", "https://mirror.test"
        xml = "<urlset><url><loc>https://mirror.test/models/withdrawn-model-v2</loc></url></urlset>"
        self.assertEqual(aa.current_model_index(lambda _: xml, mirror), {"withdrawn-model-v2"})
        self.assertEqual(aa.model_index(fetch=lambda _: "<urlset/>", base=public), set())
        self.assertEqual(aa.model_index(fetch=lambda _: self.INDEX_XML, base=public),
                         {"brand-2-sol", "other-model"})
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return xml
            if url.endswith("/withdrawn-model-v2"):
                return page([dict(MODELS[0], slug="withdrawn-model-v2")])
            raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())

        from unittest.mock import patch
        with patch.dict(aa._resolved, {}, clear=True):
            variants, error = aa.get_variants("withdrawn-model", {}, base=mirror + "/aa/models/", fetch=fetch)
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["tasks"]["calendarBench"], 0.88)
        self.assertEqual(calls, [mirror + "/aa/models/withdrawn-model",
                                 mirror + "/aa/models/withdrawn-model-v2"])
        self.assertEqual(aa.model_index(fetch=lambda _: "<urlset/>", ttl=0, base=public),
                         {"brand-2-sol", "other-model"})

    def test_stale_or_unreadable_index_does_not_confirm_absence(self):
        # When this tick's sitemap cannot be read, the stale cached index must not
        # certify withdrawal: a 404 then behaves like a 5xx/429 and keeps the
        # entry blocking. The cached index is fresh by its own TTL, nonempty,
        # and omits the slug: exactly the index that used to certify absence.
        import time
        aa._index_cache[PUBLIC] = (time.time(), {"brand-2-sol", "other-model"})
        cache = self.cache()
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                raise OSError("sitemap down")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        count = aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(count, 0)
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertFalse(aa.cache_complete(cache))

    def test_unreadable_or_empty_sitemap_reports_fetch_error(self):
        # A 404 whose current sitemap could not be read (or read as no model
        # pages at all) is unconfirmed, so it must surface as a transport
        # error and be retried, never as the confirmed "no_aa_entry".
        for sitemap in (None, "<urlset/>"):
            with self.subTest(sitemap=sitemap):
                aa._index_cache.clear()
                cache = self.cache()

                def fetch(url, sitemap=sitemap):
                    if url.endswith("/sitemap.xml"):
                        if sitemap is None:
                            raise OSError("sitemap down")
                        return sitemap
                    raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

                _, error = aa.get_variants(
                    "withdrawn-model", cache, force=True, fetch=fetch,
                )
                self.assertEqual(error, "fetch_error")
                self.assertNotIn("absent_schema", cache["withdrawn-model"])
                self.assertEqual(
                    cache["withdrawn-model"]["variants"],
                    {"max": {"index": 40, "in": 1, "out": 1}},
                )

    def test_partial_sitemap_does_not_confirm_absence(self):
        # A truncated sitemap lists another model but omits the withdrawn slug
        # and never closes urlset. It is not a usable current index, so the
        # 404 stays unconfirmed and the entry keeps blocking.
        aa._index_cache.clear()
        cache = self.cache()
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return "<urlset><url><loc>https://artificialanalysis.ai/models/other-model</loc></url>"
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        _, error = aa.get_variants(
            "withdrawn-model", cache, force=True, fetch=fetch,
        )
        self.assertEqual(error, "fetch_error")
        self.assertEqual(calls, ["https://artificialanalysis.ai/models/withdrawn-model",
                                 "https://artificialanalysis.ai/sitemap.xml"])
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertFalse(aa.cache_complete(cache))

    def test_malformed_but_tag_complete_sitemap_is_rejected(self):
        # Interleaved tags can still end with </urlset> and list other models.
        # Only a document that parses counts as read, so the 404 stays
        # unconfirmed and the entry keeps blocking.
        aa._index_cache.clear()
        cache = self.cache()

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return ("<urlset><url><loc>https://artificialanalysis.ai/models/"
                        "other-model</loc></urlset></url>")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        _, error = aa.get_variants(
            "withdrawn-model", cache, force=True, fetch=fetch,
        )
        self.assertEqual(error, "fetch_error")
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertFalse(aa.cache_complete(cache))

    def test_valid_sitemap_with_trailing_comment_is_accepted(self):
        # A well-formed document with a trailing comment is a usable current
        # index: the slug is certified absent and completeness passes.
        aa._index_cache.clear()
        cache = self.cache()

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return (self.INDEX_XML
                        + "<!-- generated 2026-12-24T00:00:00Z -->")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(cache["withdrawn-model"]["absent_schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    def test_well_formed_non_sitemap_root_is_rejected(self):
        # A valid XML document whose root is not a sitemap (an HTML error page
        # served with 200, for example) is not a current index even when it
        # carries <loc> entries, so the 404 stays unconfirmed.
        aa._index_cache.clear()
        cache = self.cache()

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return ("<html><body><loc>https://artificialanalysis.ai/models/"
                        "other-model</loc></body></html>")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        _, error = aa.get_variants(
            "withdrawn-model", cache, force=True, fetch=fetch,
        )
        self.assertEqual(error, "fetch_error")
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertFalse(aa.cache_complete(cache))

    def test_image_location_does_not_become_a_rename_to_follow(self):
        # A sitemap image URL whose path carries /models/ must not enter the
        # model index: with the image slug in it, the 404 lookup would follow
        # the picture path as a renamed model page instead of certifying the
        # withdrawal against the real page locations.
        cache = self.cache()
        xml = ("<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\" "
               "xmlns:image=\"http://www.google.com/schemas/sitemap-image/1.1\">"
               "<url><loc>https://artificialanalysis.ai/models/other-model</loc>"
               "<image:image><image:loc>https://artificialanalysis.ai/images/models/"
               "withdrawn-model-hero.jpg</image:loc></image:image></url></urlset>")

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return xml
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertNotIn("withdrawn-model-hero.jpg", aa.resolved_slugs())
        self.assertEqual(cache["withdrawn-model"]["absent_schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    def test_prefixed_sitemap_confirms_absence(self):
        # A sitemap that names its tags through a namespace prefix
        # (``<sm:urlset><sm:url><sm:loc>...``) is a valid current index: the
        # slug is certified absent and completeness passes, instead of the
        # literal-tag extraction reading no locations and leaving the 404
        # unconfirmed.
        aa._index_cache.clear()
        cache = self.cache()

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return ("<sm:urlset xmlns:sm=\"http://www.sitemaps.org/"
                        "schemas/sitemap/0.9\">"
                        "<sm:url><sm:loc>https://artificialanalysis.ai/models/"
                        "other-model</sm:loc></sm:url></sm:urlset>")
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(cache["withdrawn-model"]["absent_schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    def test_confirmed_withdrawal_caches_negative_without_routing_history(self):
        from unittest.mock import patch

        clock = 1_000_000.0
        cache = {"withdrawn-model": {"schema": 5, "fetched": clock - 1000,
                                     "variants": {"max": {"index": 40}}}}
        old_variants = cache["withdrawn-model"]["variants"]
        calls = []

        def withdrawn(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return self.INDEX_XML
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        with patch.object(aa.time, "time", return_value=clock):
            variants, error = aa.get_variants("withdrawn-model", cache, force=True, fetch=withdrawn)
            self.assertEqual((variants, error), ({}, "no_aa_entry"))
            self.assertEqual(cache["withdrawn-model"]["variants"], old_variants)
            self.assertEqual(cache["withdrawn-model"]["absent_fetched"], clock)
            self.assertEqual(cache["withdrawn-model"]["absent_base"], PUBLIC)
            self.assertNotIn("upgraded_from", cache["withdrawn-model"])
            self.assertTrue(aa.cache_complete(cache))
            calls.clear()
            self.assertEqual(aa.get_variants("withdrawn-model", cache, fetch=withdrawn),
                             ({}, "no_aa_entry"))
            self.assertEqual(calls, [])
            self.assertEqual(aa.refresh_stale(cache, fetch=withdrawn), 0)
            self.assertEqual(calls, [])

        with patch.object(aa.time, "time", return_value=clock + aa.NEGATIVE_TTL - 1):
            self.assertEqual(aa.get_variants("withdrawn-model", cache, fetch=withdrawn),
                             ({}, "no_aa_entry"))
            self.assertEqual(calls, [])
        with patch.object(aa.time, "time", return_value=clock + aa.NEGATIVE_TTL):
            self.assertEqual(aa.get_variants("withdrawn-model", cache, fetch=withdrawn),
                             ({}, "no_aa_entry"))
            self.assertEqual(calls, [aa.DEFAULT_BASE + "withdrawn-model",
                                     PUBLIC + "/sitemap.xml"])
            self.assertEqual(cache["withdrawn-model"]["absent_fetched"], clock + aa.NEGATIVE_TTL)

    def test_forced_and_expired_withdrawals_retry_without_reviving_old_scores(self):
        from unittest.mock import patch

        clock = 2_000_000.0
        baseline = {"schema": aa.CACHE_SCHEMA, "fetched": clock - 10,
                    "absent_schema": aa.CACHE_SCHEMA, "absent_base": PUBLIC,
                    "absent_fetched": clock, "variants": {"max": {"index": 90}}}
        for forced, delta, failure, expected in (
            (True, 1, OSError("offline"), "fetch_error"),
            (False, aa.NEGATIVE_TTL, OSError("offline"), "fetch_error"),
            (True, 1, "<html>unexpected layout</html>", "missing_array"),
        ):
            with self.subTest(forced=forced, delta=delta, expected=expected), \
                    patch.object(aa.time, "time", return_value=clock + delta):
                entry = copy.deepcopy(baseline)
                cache = {"withdrawn-model": entry}
                def fetch(url, failure=failure):
                    if isinstance(failure, Exception):
                        raise failure
                    return failure
                variants, error = aa.get_variants("withdrawn-model", cache, force=forced, fetch=fetch)
                self.assertEqual((variants, error), ({}, expected))
                self.assertEqual(entry, baseline)

        calls = []
        cache = {"withdrawn-model": copy.deepcopy(baseline)}
        republished = page([{"slug": "withdrawn-model", "intelligenceIndex": 51,
                             "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        with patch.object(aa.time, "time", return_value=clock + 1):
            variants, error = aa.get_variants(
                "withdrawn-model", cache, force=True,
                fetch=lambda url: calls.append(url) or republished,
            )
        self.assertIsNone(error)
        self.assertEqual(variants["max"]["index"], 51)
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertEqual(calls, [aa.DEFAULT_BASE + "withdrawn-model"])

    def test_an_alias_copy_cannot_resurrect_a_target_tombstone(self):
        from unittest.mock import patch

        clock = 6_000_000.0
        alias, target = "registered-name", "published-name"
        cache = {
            alias: {"schema": aa.CACHE_SCHEMA, "fetched": clock, "resolved_slug": target,
                    "variants": {"max": {"index": 99}}},
            target: {"schema": aa.CACHE_SCHEMA, "fetched": clock - 10,
                     "absent_schema": aa.CACHE_SCHEMA, "absent_base": PUBLIC,
                     "absent_fetched": clock - aa.NEGATIVE_TTL - 1,
                     "variants": {"max": {"index": 99}}},
        }
        calls = []
        fresh = page([{"slug": alias, "intelligenceIndex": 41,
                       "price1mInputTokens": 1, "price1mOutputTokens": 4}])

        with patch.object(aa.time, "time", return_value=clock), \
                patch.dict(aa._resolved, {alias: target}, clear=True):
            variants, error = aa.get_variants(alias, cache, fetch=lambda url: calls.append(url) or fresh)
            self.assertIsNone(error)
            self.assertEqual(variants["max"]["index"], 41)
            self.assertEqual(calls, [aa.DEFAULT_BASE + alias])
            self.assertNotIn("resolved_slug", cache[alias])

    def test_legacy_tombstones_and_provider_changes_are_revalidated(self):
        from unittest.mock import patch

        clock = 3_000_000.0
        cases = (
            {"schema": 6, "absent_schema": aa.CACHE_SCHEMA},
            {"schema": aa.CACHE_SCHEMA, "absent_schema": aa.CACHE_SCHEMA,
             "absent_base": "https://other.test", "absent_fetched": clock},
        )
        fresh = page([{"slug": "withdrawn-model", "intelligenceIndex": 60,
                       "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        for marker in cases:
            with self.subTest(marker=marker), patch.object(aa.time, "time", return_value=clock):
                cache = {"withdrawn-model": {**marker, "fetched": clock - 10,
                                             "variants": {"max": {"index": 20}}}}
                calls = []
                variants, error = aa.get_variants(
                    "withdrawn-model", cache,
                    fetch=lambda url: calls.append(url) or fresh,
                )
                self.assertIsNone(error)
                self.assertEqual(variants["max"]["index"], 60)
                self.assertEqual(calls, [aa.DEFAULT_BASE + "withdrawn-model"])
                self.assertNotIn("absent_schema", cache["withdrawn-model"])

    def test_unproven_negative_rechecks_without_dropping_prior_measurements(self):
        from unittest.mock import patch

        clock = 4_000_000.0
        baseline = {"schema": aa.CACHE_SCHEMA, "fetched": clock - 100,
                    "absent_schema": aa.CACHE_SCHEMA, "absent_base": PUBLIC,
                    "absent_fetched": clock, "variants": {"max": {"index": 80}}}
        for marker in (
            {"absent_fetched": None}, {"absent_fetched": clock + 1},
            {"absent_base": None}, {"absent_base": "https://other.test"},
        ):
            with self.subTest(marker=marker), patch.object(aa.time, "time", return_value=clock):
                entry = {**baseline, **marker}
                calls = []
                def unavailable(url, calls=calls):
                    calls.append(url)
                    raise OSError("offline")
                variants, error = aa.get_variants("withdrawn-model", {"withdrawn-model": entry},
                                                  fetch=unavailable)
                self.assertEqual((variants, error), ({}, "fetch_error"))
                self.assertEqual(calls, [aa.DEFAULT_BASE + "withdrawn-model"])
                self.assertEqual(entry["variants"], {"max": {"index": 80}})

    def test_a_recovered_alias_never_reads_its_withdrawn_targets_old_variants(self):
        from unittest.mock import patch

        clock = 5_000_000.0
        alias, target = "brand-2-sol-extra", "brand-2-sol"
        cache = {
            alias: {"schema": aa.CACHE_SCHEMA, "fetched": 0,
                    "absent_schema": aa.CACHE_SCHEMA, "absent_base": PUBLIC,
                    "absent_fetched": clock, "variants": {"max": {"index": 10}}},
            target: {"schema": aa.CACHE_SCHEMA, "fetched": clock,
                     "absent_schema": aa.CACHE_SCHEMA, "absent_base": PUBLIC,
                     "absent_fetched": clock, "variants": {"max": {"index": 99}}},
        }
        calls = []
        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return f"<urlset><url><loc>{aa.DEFAULT_BASE}{target}</loc></url></urlset>"
            if url.endswith("/" + alias):
                raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())
            return page([{"slug": target, "intelligenceIndex": 40,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])

        with patch.object(aa.time, "time", return_value=clock), \
                patch.dict(aa._resolved, {}, clear=True):
            variants, error = aa.get_variants(alias, cache, force=True, fetch=fetch)
            self.assertIsNone(error)
            self.assertEqual(variants["max"]["index"], 40)
            self.assertEqual(cache[alias]["resolved_slug"], target)
            self.assertNotIn("absent_schema", cache[alias])
            self.assertNotIn("absent_schema", cache[target])
            calls.clear()
            variants, error = aa.get_variants(alias, cache, fetch=lambda url: calls.append(url))
            self.assertEqual((variants["max"]["index"], error), (40, None))
            self.assertEqual(calls, [])

    def test_absent_schema_entry_is_not_refetched_each_tick(self):
        # Once the 404 is confirmed against a current index, the mark settles
        # the entry: the next tick selects no stale entries and makes no AA
        # page fetch for the withdrawn model.
        cache = self.cache()
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/sitemap.xml"):
                return self.INDEX_XML
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(cache["withdrawn-model"]["absent_schema"], aa.CACHE_SCHEMA)

        calls.clear()
        count = aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(count, 0)
        self.assertEqual([u for u in calls if not u.endswith("/sitemap.xml")], [])
        self.assertIn("absent_schema", cache["withdrawn-model"])
        # A later successful fetch clears the mark and refetches to schema.
        republished = [{"slug": "withdrawn-model", "intelligenceIndex": 50,
                        "price1mInputTokens": 1, "price1mOutputTokens": 4}]
        variants, error = aa.get_variants(
            "withdrawn-model", cache, force=True,
            fetch=lambda url: page(republished),
        )
        self.assertIsNone(error)
        self.assertNotIn("absent_schema", cache["withdrawn-model"])
        self.assertEqual(cache["withdrawn-model"]["schema"], aa.CACHE_SCHEMA)
        self.assertEqual(variants["max"]["index"], 50)

    def test_ambiguous_rename_confirms_absence_against_current_index(self):
        # Two pages share the withdrawn slug as a prefix; no single renamed
        # page exists, so the current index still certifies that the slug
        # itself cannot reach the current schema.
        cache = {"w": {"fetched": 10, "schema": 5, "variants": {"max": {"index": 40}}}}
        index = ("w-1", "w-2")
        xml = "<urlset>" + "".join(
            f"<url><loc>https://artificialanalysis.ai/models/{s}</loc></url>"
            for s in index
        ) + "</urlset>"

        def fetch(url):
            if url.endswith("/sitemap.xml"):
                return xml
            raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

        aa.refresh_stale(cache, fetch=fetch)
        self.assertEqual(cache["w"]["absent_schema"], aa.CACHE_SCHEMA)
        self.assertTrue(aa.cache_complete(cache))

    def test_configured_base_certifies_against_its_own_sitemap(self):
        # AA_BASE points at a mirror. The public sitemap omits the slug, but
        # absence may only be certified by the configured host's sitemap; that
        # one is unreadable here, so the entry stays blocking.
        for base, sitemap_url in (
            ("https://mirror.test/models/", "https://mirror.test/sitemap.xml"),
            ("https://mirror.test/aa/models/", "https://mirror.test/sitemap.xml"),
        ):
            with self.subTest(base=base):
                cache = self.cache()
                sitemaps = []

                def fetch(url, sitemaps=sitemaps):
                    if url.endswith("/sitemap.xml"):
                        sitemaps.append(url)
                        if url.startswith("https://artificialanalysis.ai/"):
                            return self.INDEX_XML
                        raise OSError("mirror sitemap down")
                    raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

                aa.refresh_stale(cache, base=base, fetch=fetch)
                self.assertEqual(sitemaps, [sitemap_url])
                self.assertNotIn("absent_schema", cache["withdrawn-model"])
                self.assertFalse(aa.cache_complete(cache))

    def test_stale_alias_whose_rename_also_404s_is_checked_against_current_index(self):
        # The cached index still resolves ``x-old`` to ``x-old-v2``; both pages
        # 404. The current sitemap lists neither, so ``x-old`` is settled and
        # its stale rename is dropped. If the current sitemap still lists the
        # rename, the sitemap and the page disagree and nothing is certified.
        import time
        from unittest.mock import patch

        for current, settled in ((("other-model",), True),
                                 (("other-model", "x-old-v2"), False)):
            with self.subTest(current=current), \
                    patch.dict(aa._resolved, {}, clear=True):
                aa._index_cache[PUBLIC] = (time.time(), {"x-old-v2"})
                cache = {"x-old": {"fetched": 10, "schema": 5,
                                   "variants": {"max": {"index": 40}}}}
                xml = "<urlset>" + "".join(
                    f"<url><loc>https://artificialanalysis.ai/models/{s}</loc></url>"
                    for s in current
                ) + "</urlset>"

                def fetch(url, xml=xml):
                    if url.endswith("/sitemap.xml"):
                        return xml
                    raise urllib.error.HTTPError(url, 404, "x", Message(), io.BytesIO(b""))

                aa.refresh_stale(cache, fetch=fetch)
                self.assertEqual("absent_schema" in cache["x-old"], settled)
                self.assertEqual(aa.cache_complete(cache), settled)
                if settled:
                    self.assertEqual(aa.resolved_slug("x-old"), "x-old")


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

    def test_a_404_with_multiple_published_matches_preserves_the_prior_measurement(self):
        """Ambiguous identities remain unresolved instead of selecting a convenient page."""
        from unittest.mock import patch

        cached = {"variants": {"max": {"index": 10}}, "fetched": 0}
        def missing(url):
            raise urllib.error.HTTPError(url, 404, "missing", Message(), io.BytesIO(b""))
        with patch.object(aa, "model_index", return_value=self.INDEX):
            result, error = aa.get_variants("nemotron-3-5-bolt-e4b", {"nemotron-3-5-bolt-e4b": cached},
                                            fetch=missing, force=True)
        self.assertEqual(error, "aa_ambiguous")
        self.assertEqual(result, cached["variants"])

    def test_model_page_index_cache_and_failed_refresh_preserve_known_slugs(self):
        """Empty or failed sitemap reads cannot erase a previously measured URL index."""
        import time
        from unittest.mock import Mock, patch

        for fetched, fetch in ((time.time(), Mock(side_effect=AssertionError("not due"))),
                               (0, Mock(side_effect=OSError("offline"))),
                               (0, Mock(return_value="<urlset/>"))):
            with self.subTest(fetched=fetched), patch.dict(aa._index_cache,
                    {PUBLIC: (fetched, {"known-model"})}, clear=True):
                self.assertEqual(aa.model_index(fetch=fetch), {"known-model"})
        self.assertIsInstance(aa.resolved_slugs(), dict)
        with patch.dict(aa._resolved, {"provider-name": "canonical-name"}, clear=True):
            self.assertEqual(aa.resolved_slug("provider-name"), "canonical-name")
            self.assertEqual(aa.resolved_slug("unknown-model"), "unknown-model")

    def test_provider_subpages_are_not_model_candidates_or_cached_identities(self):
        """A providers URL must not create ambiguity with its actual model page."""
        from unittest.mock import patch

        urls = ("known-model", "known-model/providers", "known-model/benchmarks")
        xml = "<urlset>" + "".join(
            f"<url><loc>https://example.test/models/{slug}</loc></url>" for slug in urls
        ) + "</urlset>"
        with patch.dict(aa._index_cache, clear=True):
            self.assertEqual(aa.model_index(fetch=lambda _: xml), {"known-model"})
        self.assertEqual(aa.resolve_slug("known-model-provider", set(urls)), ("known-model", "resolved"))
        with patch.dict(aa._index_cache, {PUBLIC: (0, set(urls))}, clear=True):
            self.assertEqual(aa.model_index(fetch=lambda _: "<urlset/>"), {"known-model"})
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
        from unittest.mock import patch

        aliases = patch.dict(aa._resolved, clear=True)
        aliases.start()
        self.addCleanup(aliases.stop)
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

    def test_sitemap_image_locations_are_not_model_pages(self):
        """An <image:loc> shares the loc name but is a picture, not a page."""
        from unittest.mock import patch

        xml = ("<urlset xmlns=\"http://www.sitemaps.org/schemas/sitemap/0.9\" "
               "xmlns:image=\"http://www.google.com/schemas/sitemap-image/1.1\">"
               "<url><loc>https://example.test/models/known-model</loc>"
               "<image:image><image:loc>https://example.test/images/models/"
               "known-model-hero.jpg</image:loc></image:image></url></urlset>")
        with patch.dict(aa._index_cache, clear=True):
            self.assertEqual(aa.model_index(fetch=lambda _: xml), {"known-model"})

    def test_a_404_retries_the_resolved_slug(self):
        resolved = page([{"slug": "nemotron-3-5-super-vl", "intelligenceIndex": 50,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        seen = []

        def fetch(url):
            seen.append(url)
            if url.endswith("/nemotron-3-5-super-vl-120b-a12b"):
                raise urllib.error.HTTPError(url, 404, "missing", Message(), io.BytesIO(b""))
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

    def test_resolved_provider_slug_is_cached_under_registered_name(self):
        resolved = page([{"slug": "nemotron-3-5-super-vl", "intelligenceIndex": 50,
                          "price1mInputTokens": 1, "price1mOutputTokens": 4}])
        calls = []

        def fetch(url):
            calls.append(url)
            if url.endswith("/nemotron-3-5-super-vl-120b-a12b"):
                raise urllib.error.HTTPError(url, 404, "missing", {}, None)
            return resolved

        original = aa.model_index
        aa.model_index = lambda *args, **kwargs: self.INDEX
        try:
            cache = {}
            first, error = aa.get_variants(
                "nemotron-3-5-super-vl-120b-a12b", cache, fetch=fetch
            )
            second, second_error = aa.get_variants(
                "nemotron-3-5-super-vl-120b-a12b", cache, fetch=fetch
            )
        finally:
            aa.model_index = original
        self.assertIsNone(error)
        self.assertIsNone(second_error)
        self.assertEqual(first, second)
        self.assertEqual(calls.count(
            "https://artificialanalysis.ai/models/nemotron-3-5-super-vl"), 1)
        self.assertEqual(
            cache["nemotron-3-5-super-vl-120b-a12b"]["resolved_slug"],
            "nemotron-3-5-super-vl",
        )
        self.assertEqual(
            aa.resolved_slug("nemotron-3-5-super-vl-120b-a12b"),
            "nemotron-3-5-super-vl",
        )

    def test_a_listed_but_unscored_rename_is_not_a_withdrawal(self):
        from unittest.mock import patch

        alias, canonical = "brand-2-sol-extra", "brand-2-sol"
        cache = {alias: {"schema": aa.CACHE_SCHEMA, "fetched": time.time(), "resolved_slug": canonical,
                         "variants": {"max": {"index": 55.0}}},
                 canonical: {"schema": aa.CACHE_SCHEMA, "fetched": time.time(),
                             "variants": {"max": {"index": 55.0}}}}

        def fetch(url):
            if url.endswith("/" + alias):
                raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())
            if url.endswith("/sitemap.xml"):
                return f"<urlset><url><loc>{aa.DEFAULT_BASE}{canonical}</loc></url></urlset>"
            return page([{"slug": canonical}])

        with patch.dict(aa._index_cache, clear=True), patch.dict(aa._resolved, {alias: canonical}):
            variants, error = aa.get_variants(alias, cache, force=True, fetch=fetch)
            self.assertEqual(error, "aa_unscored")
            self.assertEqual(variants, {})
            self.assertEqual(cache[alias]["variants"]["max"]["index"], 55.0)
            self.assertEqual(aa.resolved_slug(alias), canonical)
            self.assertFalse(aa.cache_complete(cache))
            variants, error = aa.get_variants(alias, cache, fetch=lambda _: self.fail("not due"))
            self.assertEqual((variants, error), ({}, "aa_unscored"))
            self.assertNotIn("absent_schema", cache[alias])
            with patch.object(aa.time, "time", return_value=cache[alias]["unscored_at"] + aa.NEGATIVE_TTL):
                variants, error = aa.get_variants(
                    alias, cache, fetch=lambda _: (_ for _ in ()).throw(OSError("offline")))
            self.assertEqual((variants, error), ({}, "fetch_error"))
            recovered = page([{"slug": alias, "intelligenceIndex": 77,
                               "price1mInputTokens": 1, "price1mOutputTokens": 4}])
            variants, error = aa.get_variants(alias, cache, force=True, fetch=lambda _: recovered)
            self.assertIsNone(error)
            self.assertEqual(variants["max"]["index"], 77)
            self.assertNotIn("unscored_at", cache[alias])

    def test_a_stale_rename_is_dropped_from_resolved_slugs_on_re_resolution(self):
        from unittest.mock import patch

        alias, canonical = "brand-2-sol-extra", "brand-2-sol"
        for published, expected in ((canonical, "fetch_error"), ("other-model", "no_aa_entry")):
            with self.subTest(published=published), patch.dict(aa._resolved, {alias: canonical}), \
                    patch.dict(aa._index_cache, {PUBLIC: (time.time(), {canonical})}, clear=True):
                cache = {alias: {"fetched": 0, "schema": aa.CACHE_SCHEMA, "resolved_slug": canonical,
                                 "variants": {"max": {"index": 1}}}}
                reads = []

                def fetch(url, reads=reads, published=published):
                    if url.endswith("/sitemap.xml"):
                        reads.append(url)
                        return f"<urlset><url><loc>https://artificialanalysis.ai/models/{published}</loc></url></urlset>"
                    raise urllib.error.HTTPError(url, 404, "gone", Message(), io.BytesIO())

                variants, error = aa.get_variants(alias, cache, force=True, fetch=fetch)
                self.assertEqual(error, expected)
                self.assertEqual(variants, {"max": {"index": 1}} if published == canonical else {})
                self.assertEqual(len(reads), 1)
                self.assertEqual(aa.resolved_slug(alias), canonical if published == canonical else alias)
                self.assertEqual("resolved_slug" in cache[alias], published == canonical)


class TaskOnlyDuplicateEffortMergeTest(unittest.TestCase):
    def test_duplicate_task_only_rows_merge_task_scores_instead_of_overwriting(self):

        payload = [
            {
                "slug": "dup-task-only",
                "intelligenceIndex": None,
                "aime25": 0.72,
                "price1mInputTokens": 0.5,
            },
            {
                "slug": "dup-task-only",
                "intelligenceIndex": None,
                "gpqa": 0.68,
                "price1mOutputTokens": 1.5,
            },
        ]
        html = page(payload)
        variants, _ = aa.parse_page(html, "dup-task-only")
        self.assertIn("max", variants)
        self.assertIsNone(variants["max"]["index"])
        self.assertEqual(variants["max"]["tasks"], {"aime25": 0.72, "gpqa": 0.68})
        self.assertEqual(variants["max"]["in"], 0.5)
        self.assertEqual(variants["max"]["out"], 1.5)
        self.assertEqual(variants["max"]["source"]["task_fields"], ["aime25", "gpqa"])

class LegacyBaseFormSafeguardsTest(unittest.TestCase):
    def test_malformed_legacy_fields_list_does_not_crash(self):
        import json
        import tempfile
        from pathlib import Path
        from auto_router_pool import psychometrics

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.json"
            path.write_text(json.dumps({
                "version": psychometrics.LEGACY_BASE_FORM_VERSION,
                "fields": ["code"],
                "observed": {"code": {"m1": 0.5}},
            }))
            form, note = psychometrics.load_base_form(
                path, {"m1": {"high": {"tasks": {"frontierCode20": 0.5}}}},
                {"code": "frontierCode20"}, complete=True,
            )
        self.assertEqual(form, {})
        self.assertIn("mismatch", note)

    def test_legacy_v1_with_matching_fields_upgrades_version_on_update(self):
        import json
        import tempfile
        from pathlib import Path
        from auto_router_pool import psychometrics

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.json"
            path.write_text(json.dumps({
                "version": psychometrics.LEGACY_BASE_FORM_VERSION,
                "fields": {"code": "frontierCode20", "math": "aime25"},
                "observed": {"code": {"m1": 0.8}, "math": {}},
            }))
            form, note = psychometrics.load_base_form(
                path,
                {"m1": {"high": {"tasks": {"frontierCode20": 0.8, "aime25": 0.7}}}},
                {"code": "frontierCode20", "math": "aime25"},
                complete=True,
            )
            saved = json.loads(path.read_text())
        self.assertEqual(form["version"], psychometrics.BASE_FORM_VERSION)
        self.assertEqual(saved["version"], psychometrics.BASE_FORM_VERSION)
        self.assertIn("updated", note)
        self.assertEqual(saved["version"], psychometrics.BASE_FORM_VERSION)
        self.assertIn("updated", note)


class MergedEffortVariantMetadataTest(unittest.TestCase):
    def test_earlier_task_only_row_preserves_license_open_weights_and_numeric_fields(self):
        html = page([
            {
                "slug": "exaone-merge",
                "effort": {"slug": "max"},
                "intelligenceIndex": None,
                "gpqa": 0.72,
                "customLatency": 1.25,
                "isOpenWeights": True,
                "licenseName": "MIT",
            },
            {
                "slug": "exaone-merge",
                "effort": {"slug": "max"},
                "intelligenceIndex": 55.0,
                "price1mInputTokens": 0.5,
                "price1mOutputTokens": 1.5,
                "mmmuPro": 0.81,
            },
        ])
        variants, _ = aa.parse_page(html, "exaone-merge")
        v = variants["max"]
        self.assertEqual(v["index"], 55.0)
        self.assertEqual(v["license"], "MIT")
        self.assertTrue(v["open_weights"])
        self.assertEqual(v["tasks"]["gpqa"], 0.72)
        self.assertEqual(v["tasks"]["mmmuPro"], 0.81)
        nf_paths = {item["path"] for item in v["numeric_fields"]}
        self.assertIn("customLatency", nf_paths)
        self.assertIn("gpqa", nf_paths)
        self.assertIn("mmmuPro", nf_paths)
        inv_paths = {item["path"] for item in v["field_inventory"]}
        self.assertNotIn("gpqa", inv_paths)
        self.assertNotIn("mmmuPro", inv_paths)

    def test_later_task_only_row_backfills_missing_task_scores_into_indexed_variant(self):
        html = page([
            {
                "slug": "exaone-backfill",
                "effort": {"slug": "max"},
                "intelligenceIndex": 60.0,
                "mmmuPro": 0.82,
            },
            {
                "slug": "exaone-backfill",
                "effort": {"slug": "max"},
                "intelligenceIndex": None,
                "mmmuPro": 0.50,
                "gpqa": 0.79,
                "licenseName": "Apache-2.0",
            },
        ])
        variants, _ = aa.parse_page(html, "exaone-backfill")
        v = variants["max"]
        self.assertEqual(v["index"], 60.0)
        self.assertEqual(v["tasks"]["mmmuPro"], 0.82)
        self.assertEqual(v["tasks"]["gpqa"], 0.79)
        self.assertIn("gpqa", v["source"]["task_fields"])
        self.assertEqual(v["license"], "Apache-2.0")
        nf_paths = {item["path"] for item in v["numeric_fields"]}
        self.assertIn("gpqa", nf_paths)

    def test_nested_numeric_path_clears_stale_absent_from_field_inventory(self):
        html = page([
            {
                "slug": "exaone-nested",
                "effort": {"slug": "max"},
                "intelligenceIndex": None,
                "gpqa": 0.72,
                "details": {"latency": None},
            },
            {
                "slug": "exaone-nested",
                "effort": {"slug": "max"},
                "intelligenceIndex": 55.0,
                "details": {"latency": 1.25},
            },
        ])
        variants, _ = aa.parse_page(html, "exaone-nested")
        v = variants["max"]
        nf_paths = {item["path"] for item in v["numeric_fields"]}
        inv_paths = {item["path"] for item in v["field_inventory"]}
        self.assertIn("details.latency", nf_paths)
        self.assertNotIn("details.latency", inv_paths)




class AliasRetryCacheWriteTest(unittest.TestCase):
    def test_404_alias_resolution_writes_alias_entry_into_cache(self):
        from unittest import mock
        import urllib.error

        alias = "nemotron-3.5-super-vl-120b-a12b"
        canonical = "nemotron-3-5-super-vl"
        cache = {}
        calls = []

        def fake_fetch(url):
            calls.append(url)
            if url.endswith(f"/{alias}"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return "<html></html>"

        saved_resolved = dict(aa._resolved)
        try:
            aa._resolved.clear()
            with mock.patch.object(aa, "model_index", return_value=[canonical]),                     mock.patch.object(aa, "resolve_slug", return_value=(canonical, None)),                     mock.patch.object(aa, "parse_page", return_value=({"max": {"index": 55.0}}, True)):
                variants, err = aa.get_variants(alias, cache, ttl=3600, fetch=fake_fetch)
                self.assertIsNone(err)
                self.assertIn(alias, cache)
                self.assertEqual(cache[alias]["resolved_slug"], canonical)
                # Second lookup serves directly from cache without repeating the 404 fetch.
                calls.clear()
                variants2, err2 = aa.get_variants(alias, cache, ttl=3600, fetch=fake_fetch)
                self.assertIsNone(err2)
                self.assertEqual(variants2, variants)
                self.assertEqual(calls, [])
        finally:
            aa._resolved.clear()
            aa._resolved.update(saved_resolved)


if __name__ == "__main__":
    unittest.main()
