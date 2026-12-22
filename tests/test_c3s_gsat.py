"""Real-time C3S fetcher: network trouble and slow queues must not break the cron."""
from datetime import date

import pandas as pd
import pytest
import requests

from src import c3s_gsat as cg


class Resp:
    def __init__(self, js=None, body=b""):
        self._js, self._body, self.text = js, body, ""

    def json(self): return self._js
    def raise_for_status(self): pass
    def iter_content(self, n): yield self._body
    def __enter__(self): return self
    def __exit__(self, *a): return False


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(cg, "_api", lambda: ("http://cds", {}))
    monkeypatch.setattr(cg.time, "sleep", lambda s: None)
    monkeypatch.setattr(cg.requests, "post", lambda *a, **k: Resp({"jobID": "j1", "status": "accepted"}))


def test_retrieve_survives_dropped_poll_and_download(api, monkeypatch, tmp_path):
    calls = {"poll": 0, "dl": 0}

    def get(url, **k):
        if url.endswith("/results"):
            return Resp({"asset": {"value": {"href": "http://store/x.nc"}}})
        if "/jobs/" in url:
            calls["poll"] += 1
            if calls["poll"] == 1:
                raise requests.ConnectionError("dns")
            return Resp({"status": "successful"})
        calls["dl"] += 1
        if calls["dl"] == 1:
            raise requests.ReadTimeout("store")
        return Resp(body=b"data")

    monkeypatch.setattr(cg.requests, "get", get)
    cg._retrieve({}, tmp_path / "x.nc")
    assert (tmp_path / "x.nc").read_bytes() == b"data"
    assert calls == {"poll": 2, "dl": 2}


def test_retrieve_cancels_on_timeout(api, monkeypatch, tmp_path):
    deleted = []
    monkeypatch.setattr(cg.requests, "delete", lambda url, **k: deleted.append(url))
    with pytest.raises(TimeoutError):
        cg._retrieve({}, tmp_path / "x.nc", timeout_sec=0)
    assert deleted == ["http://cds/jobs/j1"]


def test_update_skips_failures_and_respects_budget(monkeypatch, tmp_path):
    f = tmp_path / "ens.csv"
    f.write_text("# note\ncentre,system,init,lead,n_members,t2m_glob,nino34_sst\n")
    monkeypatch.setattr(cg, "ENSMEAN_CSV", f)
    clock = [0.0]
    monkeypatch.setattr(cg.time, "monotonic", lambda: clock[0])
    seen = []

    def fetch(centre, system, y, m, timeout_sec):
        seen.append(centre)
        if len(seen) == 1:
            clock[0] += timeout_sec
            raise TimeoutError("queue")
        clock[0] += cg.BUDGET_SEC          # second one succeeds but uses the rest of the budget
        return pd.DataFrame(dict(centre=centre, system=system, init=f"{y}-{m:02d}", lead=range(1, 7),
                                 n_members=10, t2m_glob=14.0, nino34_sst=27.0))

    monkeypatch.setattr(cg, "fetch_start", fetch)
    added = cg.update(date(2027, 1, 12))
    assert len(seen) == 2 and added == [seen[1]]
    assert len(pd.read_csv(f, comment="#")) == 6
