"""Day 4: turn the request log into numbers, alerts and a page.
  python metrics.py                       reads logs/requests.jsonl, writes logs/metrics.html
  python metrics.py logs/broken.jsonl     reads another log"""
import html
import json
import sys
from pathlib import Path

from eval_cache import percentile

MIN_REQUESTS = 50                                        # below this, one odd request looks like a disaster
# (name, field, limit, what to check first). Starting guesses: tune them on a normal week of traffic.
RULES = [
    ("Errors", "error_rate", 0.01, "Read the server output. Is Postgres up, did the model load?"),
    ("Slow requests", "p95_ms", 100, "Did the cache hit rate drop? Is the machine busy?"),
    ("Too many refusals", "refusal_rate", 0.75, "Did someone change the threshold or the documents?"),
]


def load(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:                               # a line cut off by a crash
            print("skipped one unreadable line", file=sys.stderr)
    return rows


def summarise(rows):
    if not rows:
        raise SystemExit("The log is empty. Start the API and run: python traffic.py")
    n = len(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    looked_up = [r for r in rows if r["cache_hit"] is not None]
    ms = [r["ms"] for r in rows]
    cost = sum(r["cost_micros"] for r in rows)
    return {
        "requests": n,
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "error_rate": (n - len(ok)) / n,
        "refusal_rate": sum(r["refused"] for r in ok) / len(ok) if ok else 0.0,
        "low_score": sum(r["reason"] == "low_score" for r in ok),
        "blocked_input": sum(r["reason"] == "blocked_input" for r in ok),
        "cache_hit_rate": sum(r["cache_hit"] for r in looked_up) / len(looked_up) if looked_up else None,
        "tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
        "usd_per_100": cost / 1_000_000 / n * 100,
    }


def alerts(s):
    if s["requests"] < MIN_REQUESTS:
        return []
    return [(name, s[field], limit, action) for name, field, limit, action in RULES if s[field] > limit]


def table(s):
    hit = "cache off" if s["cache_hit_rate"] is None else f"{s['cache_hit_rate']:.0%}"
    return [
        ("Requests", str(s["requests"])),
        ("Typical time (p50)", f"{s['p50_ms']:.2f} ms"),
        ("Slow time (p95)", f"{s['p95_ms']:.2f} ms"),
        ("Errors", f"{s['error_rate']:.1%}"),
        ("Refused", f"{s['refusal_rate']:.0%}  ({s['low_score']} low score, {s['blocked_input']} blocked)"),
        ("Cache hit rate", hit),
        ("Tokens", f"{s['tokens']}" + ("  (no paid model is called)" if not s["tokens"] else "")),
        ("Cost per 100 requests", f"${s['usd_per_100']:.4f}"),
    ]


def alert_lines(s):
    if s["requests"] < MIN_REQUESTS:
        return [f"Alerts not checked: fewer than {MIN_REQUESTS} requests."]
    fired = alerts(s)
    return [f"ALERT {name}: {value:.2f} is above {limit}. {action}" for name, value, limit, action in fired] or ["No alerts."]


def page(s, source):
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in table(s))
    notes = "".join(f"<p class='{'bad' if x.startswith('ALERT') else 'ok'}'>{html.escape(x)}</p>" for x in alert_lines(s))
    return f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>bank-rag-py metrics</title><style>body{{font:17px/1.5 system-ui;max-width:640px;margin:40px auto;padding:0 16px;color:#14202b}}
table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:10px 0;border-bottom:1px solid #ccd3d9}}
td{{font-weight:700}}th{{font-weight:400}}.bad{{background:#ffe1dc;padding:12px}}.ok{{background:#e2f3e6;padding:12px}}</style>
<h1>bank-rag-py metrics</h1><p>From {html.escape(str(source))}</p>{notes}<table>{rows}</table></html>"""


if __name__ == "__main__":
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "logs/requests.jsonl")
    if not source.exists():
        raise SystemExit(f"{source} not found. Start the API and run: python traffic.py")
    summary = summarise(load(source))
    for name, value in table(summary):
        print(f"{name:24s}{value}")
    print()
    print("\n".join(alert_lines(summary)))
    out = source.with_name("metrics.html")
    out.write_text(page(summary, source), encoding="utf-8")
    print(f"\nPage written: {out}")
