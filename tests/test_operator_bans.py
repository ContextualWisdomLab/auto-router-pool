import json
from pathlib import Path
import pytest
from auto_router_pool import operator_bans

class Client:
    def __init__(self, rows): self.rows=rows; self.calls=[]
    def post(self, path, body): self.calls.append((path, body)); return {}
    def patch(self, path, body): self.calls.append((path, body)); return {}
    def get(self, path): return {"data": self.rows}

def row(name, ident, blocked=False):
    return {"model_name": name, "model_info": {"id": ident, "blocked": blocked}}

def test_exact_list_and_fail_closed(tmp_path):
    path=tmp_path/'bans.json'; path.write_text(json.dumps({"models":["alpha"]}))
    assert operator_bans.load(path)=={"alpha"}
    path.write_text('{bad')
    with pytest.raises(ValueError): operator_bans.load(path)

def test_enforce_keeps_rows_and_readback(tmp_path):
    rows=[row("alpha", "a"), row("alphabet", "b")]
    client=Client(rows)
    returned=operator_bans.enforce(client, rows, {"alpha"}, apply=True)
    assert len(returned)==2 and rows[0]["model_info"]["blocked"]
    assert rows[0]["model_info"][operator_bans.MARKER] is True
    assert rows[1]["model_info"]["blocked"] is False
    assert [c[1]["model_id"] for c in client.calls if c[0]=="/model/block"]==["a"]

def test_preview_does_not_write():
    rows=[row("alpha", "a")]; client=Client(rows)
    operator_bans.enforce(client, rows, {"alpha"}, apply=False)
    assert client.calls == [] and rows[0]["model_info"]["blocked"] is True


def test_enforce_rejects_marker_patch_failure():
    rows = [row("alpha", "a")]

    class FailingClient(Client):
        def patch(self, path, body):
            return {"error_status": 500}

    with pytest.raises(ValueError, match="failed to mark"):
        operator_bans.enforce(FailingClient(rows), rows, {"alpha"}, apply=True)
