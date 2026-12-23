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
    assert client.calls == [] and rows[0]["model_info"]["blocked"] is True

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


def test_readback_rejects_a_new_unblocked_sibling():
    initial = [row("alpha", "a")]
    persisted = [row("alpha", "a", blocked=True), row("alpha", "b")]
    persisted[0]["model_info"][operator_bans.MARKER] = True
    try:
        operator_bans.enforce(Client(persisted), initial, {"alpha"}, apply=True)
    except ValueError as error:
        assert "readback" in str(error)
    else:
        raise AssertionError("an unblocked sibling must fail the readback")


def test_readback_rejects_a_new_blocked_sibling_without_the_marker():
    # An upstream ban under another public name is guarded in recovery only by
    # the marker, so a blocked but unmarked sibling must fail the readback.
    initial = [row("alpha", "a")]
    persisted = [row("alpha", "a", blocked=True), row("other", "b", blocked=True)]
    persisted[0]["model_info"][operator_bans.MARKER] = True
    for item in (*initial, *persisted):
        item["model_info"]["lmstudio_model_id"] = "org/upstream"
    try:
        operator_bans.enforce(Client(persisted), initial, {"upstream"}, apply=True)
    except ValueError as error:
        assert "readback" in str(error)
    else:
        raise AssertionError("an unmarked sibling must fail the readback")
    persisted[1]["model_info"][operator_bans.MARKER] = True
    assert operator_bans.enforce(Client(persisted), initial, {"upstream"}, apply=True) == persisted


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
            assert [path for path, _ in client.calls] == ["/model/block", "/model/a/update"]


def test_only_the_credential_sync_matches_a_tagged_upstream_by_its_base():
    rows = [row("one", "a"), row("two", "b")]
    rows[0]["model_info"]["credential_auto_sync_model_id"] = "org/model:free"
    rows[1]["model_info"]["lmstudio_model_id"] = "org/model:free"
    assert operator_bans.matching(rows, {"model"}) == rows[:1]
