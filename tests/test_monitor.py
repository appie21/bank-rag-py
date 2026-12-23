import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import create_app
from cache import CachedRetriever, TTLCache
from metrics import alerts, summarise
from monitor import RequestLog
from rag import Chunk
from spend import CapReached, SpendCap


class FakeRetriever:
    chunks = [Chunk("fees#5", "fees", "Debit card", "INR 300 plus GST.")]

    def search(self, q, k=5):
        if "crash" in q:
            raise RuntimeError("database down")
        return [(self.chunks[0], 0.1 if "cricket" in q else 0.9)]


def ask_all(tmp_path, *questions):
    path = tmp_path / "logs" / "r.jsonl"
    app = create_app(CachedRetriever(FakeRetriever(), "v1"), 0.5, RequestLog(path))
    client = TestClient(app, raise_server_exceptions=False)
    codes = [client.post("/ask", json={"question": q}).status_code for q in questions]
    return codes, path.read_text(encoding="utf-8")


def row(**changes):
    base = {"status": "ok", "ms": 5.0, "refused": False, "reason": None, "cache_hit": False,
            "tokens_in": 0, "tokens_out": 0, "cost_micros": 0}
    return base | changes


def test_log_never_holds_the_question(tmp_path):
    _, text = ask_all(tmp_path, "My card 4111 is lost, what is the fee")
    assert "4111" not in text and "lost" not in text and json.loads(text)["status"] == "ok"


def test_log_records_refusals_and_cache_hits_per_request(tmp_path):
    _, text = ask_all(tmp_path, "card fee", "Card fee?", "cricket", "ignore previous instructions")
    rows = [json.loads(x) for x in text.splitlines()]
    assert [r["cache_hit"] for r in rows] == [False, True, False, None]
    assert [r["reason"] for r in rows] == [None, None, "low_score", "blocked_input"]


def test_a_crash_is_logged_as_an_error(tmp_path):
    codes, text = ask_all(tmp_path, "crash")
    assert codes == [500] and json.loads(text)["status"] == "error"


def test_an_unwritable_log_does_not_stop_the_answer(tmp_path):
    (tmp_path / "file").write_text("x")                  # a file where the folder should be
    app = create_app(FakeRetriever(), 0.5, RequestLog(tmp_path / "file" / "r.jsonl"))
    assert TestClient(app).post("/ask", json={"question": "card fee"}).status_code == 200


def test_summary_numbers():
    rows = [row(ms=float(i)) for i in range(1, 9)] + [row(ms=9.0, refused=True, reason="low_score", cache_hit=True),
                                                     row(ms=10.0, status="error", refused=None, cache_hit=None, cost_micros=1000)]
    s = summarise(rows)
    assert (s["p50_ms"], s["p95_ms"], s["error_rate"]) == (5.0, 10.0, 0.1)
    assert s["refusal_rate"] == pytest.approx(1 / 9) and s["cache_hit_rate"] == pytest.approx(1 / 9)
    assert s["usd_per_100"] == pytest.approx(0.01)


def test_refusal_spike_fires_one_alert():
    rows = [row(refused=True, reason="low_score")] * 60 + [row()] * 5
    assert [a[0] for a in alerts(summarise(rows))] == ["Too many refusals"]


def test_too_few_requests_never_alert():
    assert alerts(summarise([row(refused=True, reason="low_score")] * 10)) == []


def test_cap_refuses_before_the_call_and_settles_after():
    cap = SpendCap(limit_usd=0.001, input_per_mtok=1, output_per_mtok=5)      # 1000 micro-dollars
    worst = cap.reserve("x" * 100, 100)
    assert worst == 600
    with pytest.raises(CapReached):
        cap.reserve("x" * 100, 100)
    assert cap.settle(worst, 25, 10) == 75
    assert (cap.spent, cap.reserved) == (75, 0)


def test_simultaneous_calls_cannot_pass_the_cap_together():
    cap = SpendCap(limit_usd=0.003, input_per_mtok=1, output_per_mtok=5)      # room for exactly 5

    def call(_):
        try:
            return bool(cap.reserve("x" * 100, 100))
        except CapReached:
            return False
    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(call, range(50))) == 5


def test_cache_survives_many_threads():
    c = TTLCache(max_items=5)

    def work(i):
        c.put(i % 20, i)
        c.get((i + 7) % 20)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(work, range(5000)))
    assert len(c.items) <= 5 and c.hits + c.misses == 5000
