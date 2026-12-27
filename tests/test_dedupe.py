"""Tests for collapsing deployments that describe one route."""

import unittest

from auto_router_pool import dedupe


def row(name="gpt-5-mini", model="openai/gpt-5-mini", base="http://bridge/v1",
        credential="cursor-chat-bridge", order=3, identifier="id-1", info=None):
    """One registry row in the shape /model/info returns."""
    model_info = {"id": identifier}
    model_info.update(info or {})
    return {
        "model_name": name,
        "litellm_params": {
            "model": model, "api_base": base,
            "litellm_credential_name": credential, "order": order,
        },
        "model_info": model_info,
    }


class Client:
    """Records deletes and answers them."""

    def __init__(self, fail=()):
        self.calls = []
        self.fail = set(fail)

    def post(self, path, body):
        """post."""
        self.calls.append((path, body))
        identifier = body.get("id")
        if identifier in self.fail:
            return {"error_status": 500}
        return {}


class RouteTest(unittest.TestCase):
    def test_two_rows_on_one_route_share_a_key(self):
        self.assertEqual(dedupe.route(row()), dedupe.route(row(identifier="id-2")))

    def test_a_different_base_is_a_different_route(self):
        self.assertNotEqual(dedupe.route(row()), dedupe.route(row(base="http://other/v1")))

    def test_only_ownership_markers_count(self):
        self.assertEqual(dedupe.owners(row()), {})
        self.assertEqual(
            dedupe.owners(row(info={"cursor_chat_sync": "cursor-chat-base-sync-v1"})),
            {"cursor_chat_sync": "cursor-chat-base-sync-v1"},
        )


class PlanTest(unittest.TestCase):
    def test_an_owned_duplicate_is_dropped_once(self):
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-3", info={"cursor_chat_sync": "v1"}),
        ]
        groups = dedupe.plan(rows)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]["drop"]), 2)
        self.assertNotIn(groups[0]["keep"], groups[0]["drop"])

    def test_the_row_that_records_the_most_is_kept(self):
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1", "base_model": "gpt-5"}),
        ]
        self.assertEqual(dedupe.plan(rows)[0]["keep"], "id-2")

    def test_an_unowned_route_is_reported_and_kept(self):
        rows = [row(identifier="id-1"), row(identifier="id-2")]
        groups = dedupe.plan(rows)
        self.assertEqual(groups[0]["drop"], [])
        self.assertEqual(groups[0]["unowned"], 2)

    def test_an_unowned_row_beside_an_owned_one_is_kept(self):
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-3"),
        ]
        groups = dedupe.plan(rows)
        self.assertEqual(groups[0]["drop"], ["id-2"])
        self.assertEqual(groups[0]["unowned"], 1)

    def test_distinct_routes_are_not_grouped(self):
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", base="http://other/v1", info={"cursor_chat_sync": "v1"}),
        ]
        self.assertEqual(dedupe.plan(rows), [])


class ApplyTest(unittest.TestCase):
    def test_a_preview_writes_nothing(self):
        client = Client()
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1"}),
        ]
        summary = dedupe.run(client, rows)
        self.assertEqual(summary["duplicates"], 1)
        self.assertEqual(client.calls, [])

    def test_apply_deletes_every_marked_row(self):
        client = Client()
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-3", info={"cursor_chat_sync": "v1"}),
        ]
        summary = dedupe.run(client, rows, apply_write=True)
        self.assertEqual(summary["deleted"], 2)
        self.assertEqual([call[1]["id"] for call in client.calls], ["id-2", "id-3"])

    def test_a_failed_delete_is_reported_not_raised(self):
        client = Client(fail={"id-2"})
        rows = [
            row(identifier="id-1", info={"cursor_chat_sync": "v1"}),
            row(identifier="id-2", info={"cursor_chat_sync": "v1"}),
        ]
        summary = dedupe.run(client, rows, apply_write=True)
        self.assertEqual(summary["deleted"], 0)
        self.assertEqual(summary["failed"], 1)

    def test_apply_keeps_an_unowned_route(self):
        client = Client()
        rows = [row(identifier="id-1"), row(identifier="id-2")]
        dedupe.run(client, rows, apply_write=True)
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
