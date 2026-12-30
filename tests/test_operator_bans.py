import json
import tempfile
from pathlib import Path

from auto_router_pool import operator_bans


class ExpectedError:
    """Small context manager for pytest-free expected ValueError assertions."""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is ValueError and (exc is None or "readback" in str(exc)):
            return True
        return False


class Client:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []
    def post(self, path, body):
        self.calls.append((path, body))
        return {}
    def patch(self, path, body):
        self.calls.append((path, body))
        return {}
    def get(self, path):
        return {"data": self.rows}


def row(name, ident, blocked=False):
    return {"model_name": name, "model_info": {"id": ident, "blocked": blocked}}

def test_exact_list_and_fail_closed():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "bans.json"
        path.write_text(json.dumps({"models": ["alpha"]}))
        assert operator_bans.load(path) == {"alpha"}
        path.write_text("{bad")
        try:
            operator_bans.load(path)
        except ValueError:
            pass
        else:
            raise AssertionError("malformed bans file was accepted")

def test_enforce_keeps_rows_and_readback():
    rows = [row("alpha", "a"), row("alphabet", "b")]
    client = Client(rows)
    returned = operator_bans.enforce(client, rows, {"alpha"}, apply=True)
    assert len(returned) == 2 and rows[0]["model_info"]["blocked"]
    assert rows[1]["model_info"]["blocked"] is False
    assert [c[1]["model_id"] for c in client.calls if c[0] == "/model/block"] == ["a"]

def test_preview_does_not_write():
    rows = [row("alpha", "a")]
    client = Client(rows)
    operator_bans.enforce(client, rows, {"alpha"}, apply=False)
    assert client.calls == [] and rows[0]["model_info"]["blocked"] is False


def test_preview_plans_the_ban_without_mutating_the_caller():
    rows = [row("alpha", "a"), row("beta", "b")]
    client = Registry(rows)
    planned = operator_bans.enforce(client, rows, {"alpha"}, apply=False)
    # The planning view excludes the banned deployment...
    assert planned[0]["model_info"]["blocked"] is True
    assert planned[0]["model_info"][operator_bans.MARKER] is True
    assert planned[1]["model_info"]["blocked"] is False
    # ...while the caller's rows are untouched, so a later apply on them
    # still sends the real block call instead of skipping it.
    assert rows[0]["model_info"]["blocked"] is False
    assert operator_bans.MARKER not in rows[0]["model_info"]
    operator_bans.enforce(client, rows, {"alpha"}, apply=True)
    assert [c[1]["model_id"] for c in client.calls if c[0] == "/model/block"] == ["a"]


def test_cursor_upstream_identity_matches_a_ban():
    rows = [{"model_name": "grok-4.6", "model_info": {
        "id": "a", "cursor_chat_identity": "cursor-grok-4.6|grok-4.6"}}]
    assert operator_bans.matching(rows, {"cursor-grok-4.6"}) == rows
    assert operator_bans.matching(rows, {"grok-4.6"}) == rows
    assert operator_bans.matching(rows, {"cursor-other"}) == []

def test_readback_requires_every_expected_deployment_and_marker():
    rows = [row("alpha", "a"), row("alpha", "b")]
    class Partial(Client):
        def get(self, path):
            return {"data": [
                {"model_name": "alpha", "model_info": {
                    "id": "a", "blocked": True,
                    operator_bans.MARKER: True,
                }}
            ]}
    with ExpectedError():
        operator_bans.enforce(Partial(rows), rows, {"alpha"}, apply=True)


class Registry(Client):
    """A gateway whose readback is a fresh copy of what the writes persisted."""
    def __init__(self, rows, persist=True):
        super().__init__(rows)
        self.persist = persist

    def _info(self, ident):
        return next(r["model_info"] for r in self.rows if r["model_info"]["id"] == ident)

    def post(self, path, body):
        if self.persist and path == "/model/block":
            self._info(body["model_id"])["blocked"] = True
        return super().post(path, body)

    def patch(self, path, body):
        if self.persist:
            self._info(path.split("/")[2]).update(body["model_info"])
        return super().patch(path, body)

    def get(self, path):
        return {"data": json.loads(json.dumps(self.rows))}


def registered_late(blocked):
    # ``b`` is registered (by a catalogue sync) after the snapshot that held
    # only ``a``, under another public name but the banned upstream id.
    initial = [row("alpha", "a")]
    persisted = [row("alpha", "a"), row("other", "b", blocked=blocked)]
    for item in (*initial, *persisted):
        item["model_info"]["lmstudio_model_id"] = "org/upstream"
    return initial, persisted


def test_a_sibling_registered_after_the_snapshot_is_banned_too():
    for blocked, writes in ((False, ["/model/b/update", "/model/block"]),
                            (True, ["/model/b/update"])):
        initial, persisted = registered_late(blocked)
        client = Registry(persisted)
        returned = operator_bans.enforce(client, initial, {"upstream"}, apply=True)
        late = next(r for r in returned if r["model_info"]["id"] == "b")
        assert late["model_info"]["blocked"] and late["model_info"][operator_bans.MARKER]
        assert [p for p, _ in client.calls][2:] == writes
        assert len(returned) == 2


def test_a_late_sibling_that_stays_unheld_fails_the_readback():
    for blocked in (False, True):
        initial, persisted = registered_late(blocked)
        try:
            operator_bans.enforce(Registry(persisted, persist=False), initial,
                                  {"upstream"}, apply=True)
        except ValueError as error:
            assert "readback" in str(error)
        else:
            raise AssertionError("an unheld sibling must fail the readback")


def test_readback_requires_manual_marker():
    rows = [row("alpha", "a")]
    class MissingMarker(Client):
        def get(self, path):
            return {"data": [row("alpha", "a", blocked=True)]}
    with ExpectedError():
        operator_bans.enforce(MissingMarker(rows), rows, {"alpha"}, apply=True)


def test_an_upstream_ban_blocks_the_registered_synced_route():
    # The catalogue planners refuse a banned upstream id, so the route they
    # registered before the ban must be blocked too -- and kept, not deleted.
    for field in operator_bans.UPSTREAM_FIELDS:
        for banned in ("org/upstream", "upstream"):
            target, neighbour = row("public", "a"), row("other", "b")
            target["model_info"][field] = "org/upstream"
            neighbour["model_info"][field] = "org/upstream-extra"
            rows = [target, neighbour]
            client = Client(rows)
            returned = operator_bans.enforce(client, rows, {banned}, apply=True)
            assert len(returned) == 2
            assert target["model_info"]["blocked"]
            assert target["model_info"][operator_bans.MARKER]
            assert neighbour["model_info"]["blocked"] is False
            assert [path for path, _ in client.calls] == ["/model/a/update", "/model/block"]


def test_only_the_credential_sync_matches_a_tagged_upstream_by_its_base():
    rows = [row("one", "a"), row("two", "b")]
    rows[0]["model_info"]["credential_auto_sync_model_id"] = "org/model:free"
    rows[1]["model_info"]["lmstudio_model_id"] = "org/model:free"
    assert operator_bans.matching(rows, {"model"}) == rows[:1]
    # The provider-qualified ban names the whole id, so the tag comes off
    # the whole id before matching, not only off its tail.
    assert operator_bans.matching(rows, {"org/model"}) == rows[:1]
    neighbour = row("three", "c")
    neighbour["model_info"]["credential_auto_sync_model_id"] = "org/model-extra:free"
    assert operator_bans.matching([neighbour], {"org/model"}) == []


def test_marker_is_set_before_block_so_block_fail_propagates():
    """If block POST fails after marker PATCH, the ValueError propagates."""
    rows = [row("alpha", "a")]
    class MarkerFirst(Client):
        """Records whether the marker was already persisted when block ran.

        The gateway state, not just call order, is what marker-first buys:
        if the block POST fails, the deployment is left marked, so recovery
        will not unblock it. A block attempted before the marker PATCH
        would observe ``marker_seen_at_block`` as False here.
        """
        def __init__(self, rows):
            super().__init__(rows)
            self.marker_persisted = False
            self.marker_seen_at_block = None

        def patch(self, path, body):
            result = super().patch(path, body)
            if (body.get("model_info") or {}).get(operator_bans.MARKER):
                self.marker_persisted = True
            return result

        def post(self, path, body):
            if path == "/model/block":
                self.marker_seen_at_block = self.marker_persisted
                self.calls.append((path, body))
                return {"error_status": 500, "message": "block failed"}
            return super().post(path, body)

        def get(self, path):
            return {"data": json.loads(json.dumps(self.rows))}

    client = MarkerFirst(rows)
    try:
        operator_bans.enforce(client, rows, {"alpha"}, apply=True)
        raise AssertionError("block failure should propagate")
    except ValueError:
        pass

    # The marker PATCH landed before the block POST was attempted, exactly
    # once each, and the failed block left the marker persisted.
    assert [p for p, _ in client.calls] == ["/model/a/update", "/model/block"]
    assert client.calls[0][1] == {"model_info": {operator_bans.MARKER: True}}
    assert client.marker_seen_at_block is True
    assert client.marker_persisted is True


def test_a_ban_never_matches_a_distinct_upstream_id_by_a_name_suffix():
    # A suffix is not an identity (AGENTS.md): banning ``model`` must not block
    # ``vendor/model-openrouter`` or ``vendor/model:free``, which are different ids.
    for upstream in ("vendor/model-openrouter", "model-nim", "vendor/model-bedrock",
                     "vendor/model-2", "vendor/my-model", "modelx"):
        distinct = {"model_name": "other",
                    "model_info": {"id": "d", "lmstudio_model_id": upstream,
                                   "credential_auto_sync_model_id": upstream}}
        assert operator_bans.matching([distinct], {"model"}) == [], upstream
        assert not operator_bans.upstream_banned({"model"}, upstream), upstream
    # Exact identity still matches: the full id, or its provider-qualified tail.
    assert operator_bans.upstream_banned({"vendor/model-openrouter"}, "vendor/model-openrouter")
    assert operator_bans.upstream_banned({"model-openrouter"}, "vendor/model-openrouter")
    assert operator_bans.upstream_banned({"model:free"}, "vendor/model:free")
    assert not operator_bans.upstream_banned({"model"}, "vendor/model:free")
