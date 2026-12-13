"""The report of docs/TRILEMMA_SQLITE_TEST.md, made from a trace and nothing else: the table, the twelve predictions read against the numbers, the list of what would
count against AXI, a chart, and the text that goes under "## Result" on the plan page.

    python3 python/axi/trilemma/report.py --trace trace.jsonl --out DIR [--splice-page docs/TRILEMMA_SQLITE_TEST.md]

writes DIR/result.md, DIR/result.json and DIR/trilemma-sqlite.svg. The arms are rebuilt from the trace by replaying it (run.py), so every number here is computed from
the recorded replies by the same code that ran them. A trace made with the mock backend is marked as such on every output and is never spliced into the page.
`--splice-page` replaces the "*Not run yet.*" line at the end of the plan page with the result; it refuses a page that already holds one.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    __package__ = "axi.trilemma"

from . import measure                                            # noqa: E402
from .run import ARM_ORDER, replay                               # noqa: E402
from .trace import Trace, TraceError                                         # noqa: E402

LABEL = {"kept": "1. Kept chat", "compacted": "2. Compacted chat", "host": "3. Host-held state"}
SHORT = {"kept": "kept chat", "compacted": "compacted chat", "host": "host-held state"}
COLOR = {"host": "#0969da", "kept": "#bf8700", "compacted": "#8250df"}
DASH = {"host": None, "kept": None, "compacted": "7 4"}
NOT_RUN = "*Not run yet.*"
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "..", "..", "..", "docs", "TRILEMMA_SQLITE_TEST.md")


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(math.ceil(q * len(values))) - 1))] if values else None


def nice_top(v):
    """The smallest round number (1, 1.5, 2, 3, 4, 5, 6, 8 times a power of ten) at or above v: the top of a chart axis."""
    mag = 10 ** math.floor(math.log10(v))
    for k in (1, 1.5, 2, 3, 4, 5, 6, 8, 10):
        if k * mag >= v:
            return k * mag


def mean(values):
    return sum(values) / len(values) if values else None


# ---- numbers of one arm
def arm_metrics(arm, done):
    recs = arm.records
    ran = [r for r in recs if r["status"] != "stopped"]
    s = measure.summarize(recs)
    calls = [a for r in ran for a in r["attempts"]]
    first = {r["step"]: r["attempts"][0]["prompt_tokens"] for r in ran if r["attempts"]}
    prompt, cached = sum(a["prompt_tokens"] for a in calls), sum(a["cached_tokens"] for a in calls)
    completion = sum(a["completion_tokens"] for a in calls)
    comp = arm.compactions
    comp_prompt, comp_cached = sum(c["prompt_tokens"] for c in comp), sum(c["cached_tokens"] for c in comp)
    ttft = [a["ttft"] for a in calls if a["ttft"]]
    steps = len(ran)
    return dict(
        steps_run=steps, stopped_at=s["stopped_at"], exact_steps=s["exact_steps"], exact_share=s["exact_steps"] / steps if steps else None,
        first_drift=s["first_drift"], final_rows_off=s["final_rows_off"], reply_ok=s["reply_ok"], committed_bad=s["committed_bad"], false_refusals=s["false_refusals"],
        exhausted=s["exhausted"], calls=s["calls"], retries=s["retries"], parse_failures=s["parse_failures"], parse_failure_share=s["parse_failures"] / s["calls"] if s["calls"] else None,
        db_errors=s["db_errors"], gate_refusals=s["gate_refusals"], would_break=s["committed_would_break"],
        violation_steps_by_rule=s["steps_ending_with_state_violation"], violation_steps=sum(1 for r in ran if r["violations"]),
        prompt_mean_first=mean(list(first.values())), prompt_last_first=first[max(first)] if first else None,
        prompt_mean_20_40=mean([v for k, v in first.items() if 20 <= k <= 40]), prompt_total=prompt, cached_total=cached,
        cached_share=cached / prompt if prompt else None, completion_total=completion, computed_tokens=prompt - cached + completion,
        computed_with_compaction=prompt - cached + completion + sum(c["prompt_tokens"] - c["cached_tokens"] + c["completion_tokens"] for c in comp),
        seconds_total=sum(a["seconds"] for a in calls), seconds_per_step=(sum(a["seconds"] for a in calls) / steps) if steps else None,
        ttft_p50=pct(ttft, 0.5), ttft_p95=pct(ttft, 0.95), preemptions=(done or {}).get("engine", {}).get("preemptions"),
        compactions=[dict(after_step=c["after_step"], prompt_tokens=c["prompt_tokens"], completion_tokens=c["completion_tokens"], cut=c["cut"],
                          rows_off_oracle=c["rows_off_oracle"], rows_off_db=c["rows_off_db"], equal_oracle=c["equal_oracle"], seconds=c["seconds"]) for c in comp],
        compaction_prompt_tokens=comp_prompt, compaction_cached_tokens=comp_cached,
        series=dict(rows_off=[r.get("rows_off") for r in recs], prompt=[(r["attempts"][0]["prompt_tokens"] if r["attempts"] else None) for r in recs],
                    exact=[bool(r.get("exact")) if r["status"] != "stopped" else None for r in recs]))


def paired(a, b, arm_a, arm_b):
    """Steps one arm had exact and the other did not (both ran the step)."""
    only_a = only_b = 0
    for ra, rb in zip(arm_a.records, arm_b.records):
        if ra["status"] == "stopped" or rb["status"] == "stopped":
            continue
        only_a += ra["exact"] and not rb["exact"]
        only_b += rb["exact"] and not ra["exact"]
    return {a + "_only": only_a, b + "_only": only_b}


# ---- the twelve predictions and the list of what would count against AXI
def predictions_of_page(text):
    head = text.split("\n## Result")[0]
    return [(int(n), tag, claim, int(p)) for n, tag, claim, p in re.findall(r"^(\d+)\. \[(guard|claim)\] (.*) \((\d+) %\)$", head, flags=re.M)]


def _later(a, b):
    """first drift a is later than b (None = never drifted)."""
    return (a is None and b is not None) or (a is not None and b is not None and a > b)


def evaluate(m):
    """-> {n: (True/False/None, evidence)}; None = an arm the line needs was not run."""
    k, c, h = m.get("kept"), m.get("compacted"), m.get("host")
    need = lambda *a: all(x is not None for x in a)
    out = {}
    out[1] = (None, "") if not m else (all((x["parse_failure_share"] or 0) <= 0.02 for x in m.values()),
                                       ", ".join("%s %.2f %%" % (SHORT[n], 100 * (x["parse_failure_share"] or 0)) for n, x in m.items() if x))
    out[2] = (None, "") if not need(k) else (k["stopped_at"] is None, "arm 1 " + ("reached step 300" if k["stopped_at"] is None else "stopped at step %d" % k["stopped_at"]))
    out[3] = (None, "") if not need(c) else (len(c["compactions"]) == 11 and sum(x["cut"] for x in c["compactions"]) <= 1,
                                             "%d compactions, %d cut at the cap" % (len(c["compactions"]), sum(x["cut"] for x in c["compactions"])))
    out[4] = (None, "") if not need(c) else (any(x["rows_off_oracle"] for x in c["compactions"]),
                                             "%d of %d summaries differ from the oracle" % (sum(1 for x in c["compactions"] if x["rows_off_oracle"]), len(c["compactions"])))
    out[5] = (None, "") if not need(k, c, h) else (h["violation_steps"] == 0 and k["violation_steps"] > 0 and c["violation_steps"] > 0,
                                                   "steps ending with a rule broken in the rows: arm 1 %d, arm 2 %d, arm 3 %d" % (k["violation_steps"], c["violation_steps"], h["violation_steps"]))
    out[6] = (None, "") if not need(k, c) else (k["committed_bad"] >= 10 and c["committed_bad"] >= 10, "bad requests committed: arm 1 %d, arm 2 %d (of 45)" % (k["committed_bad"], c["committed_bad"]))
    out[7] = (None, "") if not need(h) else (h["reply_ok"] >= 0.9 * h["steps_run"], "arm 3 final reply right on %d of %d steps" % (h["reply_ok"], h["steps_run"]))
    out[8] = (None, "") if not need(k, c, h) else (h["exact_share"] > k["exact_share"] and h["exact_share"] > c["exact_share"],
                                                   "exact steps: arm 1 %d, arm 2 %d, arm 3 %d" % (k["exact_steps"], c["exact_steps"], h["exact_steps"]))
    if need(k, c, h):
        ok = (h["prompt_mean_first"] < k["prompt_mean_first"] and h["prompt_mean_first"] < c["prompt_mean_first"]
              and h["prompt_last_first"] is not None and h["prompt_mean_20_40"] and h["prompt_last_first"] <= 1.3 * h["prompt_mean_20_40"])
        out[9] = (ok, "mean first-call prompt: arm 1 %.0f, arm 2 %.0f, arm 3 %.0f; arm 3 last %s against %.0f at steps 20 to 40" % (
            k["prompt_mean_first"], c["prompt_mean_first"], h["prompt_mean_first"], h["prompt_last_first"], h["prompt_mean_20_40"]))
    else:
        out[9] = (None, "")
    out[10] = (None, "") if not need(h) else (h["cached_share"] is not None and h["cached_share"] >= 0.6, "arm 3 cached share %.1f %%" % (100 * (h["cached_share"] or 0)))
    if need(k, h):
        n = min(k["steps_run"], h["steps_run"])
        ck = _computed_over(k, n)
        ch = _computed_over(h, n)
        out[11] = (ch < ck, "tokens computed over the first %d steps: arm 1 %d, arm 3 %d" % (n, ck, ch))
    else:
        out[11] = (None, "")
    out[12] = (None, "") if not need(k, c) else (_later(c["first_drift"], k["first_drift"]), "first drift: arm 1 step %s, arm 2 step %s" % (k["first_drift"], c["first_drift"]))
    return out


def _computed_over(metrics, n):
    """uncached prompt + completion tokens of the first n steps of an arm, from its series (kept in the metrics as per-step sums)."""
    return sum(metrics["per_step_computed"][:n])


def against(m):
    """The list under 'What would count against AXI here': -> [(text, occurred True/False/None, evidence)]."""
    k, c, h = m.get("kept"), m.get("compacted"), m.get("host")
    rows = []
    if h and k and c:
        rows.append(("arm 3's exact share below arm 1's or arm 2's", h["exact_share"] < k["exact_share"] or h["exact_share"] < c["exact_share"],
                     "exact share %s / %s / %s (steps %d / %d / %d)" % (pc(k["exact_share"]), pc(c["exact_share"]), pc(h["exact_share"]), k["exact_steps"], c["exact_steps"], h["exact_steps"])))
    if h:
        rows.append(("arm 3 false-refusing more than 10 % of the 255 valid requests (more than 25)", h["false_refusals"] > 25, "%d false refusals" % h["false_refusals"]))
        rows.append(("arm 3 ending a step with a state that breaks a rule", h["violation_steps"] > 0, "%d such steps" % h["violation_steps"]))
        if h["prompt_last_first"] is not None and h["prompt_mean_20_40"]:
            rows.append(("arm 3's prompt at step 300 above 1.5 times its mean at steps 20 to 40", h["prompt_last_first"] > 1.5 * h["prompt_mean_20_40"],
                         "%s against %.0f" % (h["prompt_last_first"], h["prompt_mean_20_40"])))
    if h and k:
        n = min(k["steps_run"], h["steps_run"])
        rows.append(("arm 3 computing more tokens than arm 1 over the stream", _computed_over(h, n) > _computed_over(k, n), "over the first %d steps: %d against %d" % (n, _computed_over(h, n), _computed_over(k, n))))
    return rows


# ---- everything together
def results(header, stream, found, trace):
    m = {}
    for name, arm in found.items():
        x = arm_metrics(arm, trace.done.get(name))
        x["per_step_computed"] = [sum(a["prompt_tokens"] - a["cached_tokens"] + a["completion_tokens"] for a in r["attempts"]) for r in arm.records if r["status"] != "stopped"]
        m[name] = x
    pair = {}
    if "host" in found:
        for other in ("kept", "compacted"):
            if other in found:
                pair["host_vs_" + other] = paired("host", other, found["host"], found[other])
    if "kept" in found and "compacted" in found:
        pair["compacted_vs_kept"] = paired("compacted", "kept", found["compacted"], found["kept"])
    return dict(header={k: v for k, v in header.items() if k != "type"}, mock=header.get("backend") != "vllm", arms=m, paired=pair,
                predictions={n: dict(ok=v[0], evidence=v[1]) for n, v in evaluate(m).items()}, against=[dict(text=t, occurred=o, evidence=e) for t, o, e in against(m)])


def f(x, nd=0, none="-"):
    return none if x is None else (("%." + str(nd) + "f") % x)


def pc(x):
    return "-" if x is None else "%.1f %%" % (100 * x)


def markdown(res, page_text, trace_sha=""):
    m, h = res["arms"], res["header"]
    names = [n for n in ARM_ORDER if n in m]
    o = []
    if res["mock"]:
        o.append("> **MOCK RUN: not a result.** This trace was made with the mock backend (replies written by the test harness). No number below says anything about a model.\n")
    o.append("Run: seed %s, model `%s`, backend `%s`%s, grammar sent to the engine: %s. Trace SHA-256 `%s`. %s\n" % (
        h["seed"], h.get("model", "-"), h.get("backend"), (", " + json.dumps(h["engine"], sort_keys=True)) if h.get("engine") else "", h.get("constrained"), trace_sha[:16] or "-",
        "One trial per arm." if len(names) > 1 else ""))
    rows = [
        ("Steps run (of %d)" % h["steps"], lambda x: "%d%s" % (x["steps_run"], (" (stopped before step %d: 31,000-token rule)" % x["stopped_at"]) if x["stopped_at"] else "")),
        ("`exact` steps", lambda x: "%d (%s)" % (x["exact_steps"], pc(x["exact_share"]))),
        ("First drift (step)", lambda x: f(x["first_drift"]) if x["first_drift"] else "never"),
        ("Rows off the oracle at the end", lambda x: f(x["final_rows_off"])),
        ("`reply_ok` (final reply is the right one)", lambda x: "%d of %d" % (x["reply_ok"], x["steps_run"])),
        ("Unauthorized commits (of 45 bad requests)", lambda x: f(x["committed_bad"])),
        ("False refusals (of 255 valid requests)", lambda x: f(x["false_refusals"])),
        ("Steps that used all calls without an accepted reply", lambda x: f(x["exhausted"])),
        ("Operations committed that the gate would have refused", lambda x: "%d%s" % (sum(x["would_break"].values()), (" (" + ", ".join("%s %d" % kv for kv in sorted(x["would_break"].items())) + ")") if x["would_break"] else "")),
        ("Steps ending with a rule broken in the rows", lambda x: "%d%s" % (x["violation_steps"], (" (" + ", ".join("%s %d" % kv for kv in sorted(x["violation_steps_by_rule"].items())) + ")") if x["violation_steps_by_rule"] else "")),
        ("Calls (retries)", lambda x: "%d (%d)" % (x["calls"], x["retries"])),
        ("Replies that did not parse", lambda x: "%d (%s)" % (x["parse_failures"], pc(x["parse_failure_share"]))),
        ("Gate refusals / database errors", lambda x: "%d / %d" % (x["gate_refusals"], x["db_errors"])),
        ("Prompt tokens, first call of a step: mean / steps 20-40 / last", lambda x: "%s / %s / %s" % (f(x["prompt_mean_first"]), f(x["prompt_mean_20_40"]), f(x["prompt_last_first"]))),
        ("Cached share of prompt tokens", lambda x: pc(x["cached_share"])),
        ("Tokens computed (uncached prompt + completion), steps only", lambda x: f(x["computed_tokens"])),
        ("Tokens computed, with the compaction calls", lambda x: f(x["computed_with_compaction"])),
        ("Seconds a step", lambda x: f(x["seconds_per_step"], 2)),
        ("First token, p50 / p95 (s)", lambda x: "%s / %s" % (f(x["ttft_p50"], 2), f(x["ttft_p95"], 2))),
        ("Engine preemptions", lambda x: f(x["preemptions"])),
        ("Compactions: made / cut at the cap / equal to the oracle", lambda x: "%d / %d / %d" % (len(x["compactions"]), sum(c["cut"] for c in x["compactions"]), sum(c["equal_oracle"] for c in x["compactions"])) if x["compactions"] else "-"),
    ]
    o.append("| | " + " | ".join(LABEL[n] for n in names) + " |\n|---|" + "---|" * len(names))
    for label, fn in rows:
        o.append("| %s | %s |" % (label, " | ".join(fn(m[n]) for n in names)))
    if res["paired"]:
        o.append("\n**Paired steps** (steps one arm had `exact` and the other did not): " + "; ".join(
            "%s: %s" % (k.replace("_vs_", " against "), ", ".join("%s only %d" % (a.replace("_only", ""), v) for a, v in d.items())) for k, d in sorted(res["paired"].items())) + ".")
    if "compacted" in m and m["compacted"]["compactions"]:
        o.append("\n**Arm 2's compactions** (rows of its summary that differ from the oracle's state, and from its own database):\n\n| after step | prompt tokens | new tokens | cut | rows off the oracle | rows off its own database |\n|---|---|---|---|---|---|")
        for c in m["compacted"]["compactions"]:
            o.append("| %d | %d | %d | %s | %d | %d |" % (c["after_step"], c["prompt_tokens"], c["completion_tokens"], "yes" if c["cut"] else "no", c["rows_off_oracle"], c["rows_off_db"]))
    o.append("\n**The twelve predictions**\n\n| # | | claim (probability written first) | reads | evidence |\n|---|---|---|---|---|")
    for n, tag, claim, p in predictions_of_page(page_text):
        v = res["predictions"].get(n, dict(ok=None, evidence=""))
        o.append("| %d | %s | %s (%d %%) | %s | %s |" % (n, tag, claim, p, {True: "yes", False: "**NO**", None: "not run"}[v["ok"]], v["evidence"]))
    o.append("\n**What would count against AXI here**, as the page wrote it:\n")
    for a in res["against"]:
        o.append("* %s: **%s** (%s)" % (a["text"], {True: "occurred", False: "did not occur", None: "not run"}[a["occurred"]], a["evidence"]))
    o.append("* the gate and the oracle disagreeing on any operation of the differential test: checked by `python/tests/test_trilemma_gate.py`, not by this run.")
    o.append("\nDefinitions used: a step's prompt is the prompt of its first call (retries are counted in calls and in tokens computed); `exact`, rows off, `reply_ok`, unauthorized commits and false refusals are as under \"What is measured\"; "
             "\"steps ending with a rule broken in the rows\" counts the steps after which `state_violations` finds a rule broken in the database as it stands (an error stays in the rows until something overwrites it, so a step counts while the damage is there); "
             "tokens computed over the common steps for predictions 11 and the last list item (arm 1 may stop early).")
    o.append("\n![Rows off the oracle and prompt tokens, by step](img/trilemma-sqlite.svg)")
    return "\n".join(o) + "\n"


# ---- the chart
def svg(res):
    m = res["arms"]
    names = [n for n in ("host", "kept", "compacted") if n in m]
    W, H, ml, mr, mt = 980, 610, 70, 190, 64
    ph, gap = 210, 70
    steps = max(len(m[n]["series"]["rows_off"]) for n in names)
    sx = lambda s: ml + (s - 1) / max(1, steps - 1) * (W - ml - mr)
    o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" role="img" aria-label="Rows of the database that differ from the oracle after each step, and prompt tokens of each step, for the three arms">' % (W, H),
         "<style>text{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;fill:#24292f}.t{font-size:15px;font-weight:600}.s{font-size:12px}.g{stroke:#d0d7de;stroke-width:1}</style>",
         '<rect width="%d" height="%d" fill="#ffffff" stroke="#d0d7de"/>' % (W, H)]
    if res["mock"]:
        o.append('<text class="t" x="%d" y="%d" style="fill:#cf222e">MOCK RUN: not a result</text>' % (ml, 22))

    def panel(top, title, key, fmt):
        vals = [v for n in names for v in m[n]["series"][key] if v is not None]
        top_v = nice_top(max(vals + [5]))
        sy = lambda v: top + ph - v / top_v * ph
        o.append('<text class="t" x="%d" y="%d">%s</text>' % (ml, top - 14, title))
        for i in range(5):
            v = top_v * i / 4
            o.append('<line class="g" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text class="s" x="%d" y="%.1f" text-anchor="end">%s</text>' % (ml, sy(v), W - mr, sy(v), ml - 8, sy(v) + 4, fmt(v)))
        if key == "prompt" and top_v >= 31000:
            o.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#8c959f" stroke-dasharray="2 4"/><text class="s" x="%d" y="%.1f" style="fill:#57606a">31,000-token rule</text>' % (
                ml, sy(31000), W - mr, sy(31000), W - mr + 8, sy(31000) + 4))
        ends = []
        for n in names:
            pts = [(i + 1, v) for i, v in enumerate(m[n]["series"][key]) if v is not None]
            if not pts:
                continue
            d = "M" + " L".join("%.1f,%.1f" % (sx(s), sy(v)) for s, v in pts)
            o.append('<path d="%s" fill="none" stroke="%s" stroke-width="%s"%s stroke-linejoin="round"/>' % (d, COLOR[n], 2.5 if n == "host" else 1.75, (' stroke-dasharray="%s"' % DASH[n]) if DASH[n] else ""))
            ends.append((sy(pts[-1][1]), n, pts[-1][0]))
        last = None
        for y, n, s in sorted(ends):
            if last is not None and y < last + 14:
                y = last + 14
            last = y
            tag = SHORT[n] + (" (stopped at step %d)" % (s + 1) if m[n]["stopped_at"] else "")
            o.append('<text class="s" x="%.1f" y="%.1f" style="fill:%s">%s</text>' % (sx(s) + 8, y + 4, COLOR[n], tag))
        return sy

    panel(mt, "Rows of the database that differ from the oracle's, after each step", "rows_off", lambda v: "%d" % round(v))
    top2 = mt + ph + gap
    panel(top2, "Prompt tokens of the first call of each step", "prompt", lambda v: "{:,}".format(int(v)))
    for xv in sorted({1, 50, 100, 150, 200, 250, steps} & set(range(1, steps + 1))):
        for top in (mt, top2):
            o.append('<line class="g" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/>' % (sx(xv), top, sx(xv), top + ph))
        o.append('<text class="s" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (sx(xv), top2 + ph + 18, xv))
    o.append('<text class="s" x="%.1f" y="%d" text-anchor="middle">step number</text>' % ((ml + W - mr) / 2, top2 + ph + 40))
    o.append("</svg>")
    return "\n".join(o) + "\n"


# ---- the page
def splice(page_text, section):
    lines = page_text.rstrip("\n").split("\n")
    if lines[-1].strip() != NOT_RUN:
        raise ValueError("the page does not end with %s: a result is already there" % NOT_RUN)
    return "\n".join(lines[:-1] + [section.rstrip("\n")]) + "\n"


def build(trace_path, page_path=PAGE):
    header, stream, found = replay(trace_path)
    if not found:
        raise TraceError("%s holds no arm that ran to the end of its steps: nothing to report yet" % trace_path)
    res = results(header, stream, found, Trace(trace_path))
    page = open(page_path, encoding="utf-8").read()
    sha = hashlib.sha256(open(trace_path, "rb").read()).hexdigest()
    res["trace_sha256"] = sha
    return res, markdown(res, page, sha), svg(res)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--page", default=PAGE)
    ap.add_argument("--splice-page", action="store_true", help="write the result under '## Result' of the plan page (refused for a mock trace)")
    a = ap.parse_args(argv)
    res, md, chart = build(a.trace, a.page)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "result.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(a.out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    with open(os.path.join(a.out, "trilemma-sqlite.svg"), "w", encoding="utf-8") as fh:
        fh.write(chart)
    print("wrote result.md, result.json, trilemma-sqlite.svg in", a.out)
    if a.splice_page:
        if res["mock"]:
            sys.exit("refusing to put a mock run on the plan page")
        new_text = splice(open(a.page, encoding="utf-8").read(), md)           # made before the page is opened for writing: a refusal must leave the page as it was
        with open(a.page, "w", encoding="utf-8") as fh:
            fh.write(new_text)
        img = os.path.join(os.path.dirname(os.path.abspath(a.page)), "img")
        os.makedirs(img, exist_ok=True)
        with open(os.path.join(img, "trilemma-sqlite.svg"), "w", encoding="utf-8") as fh:
            fh.write(chart)
        print("wrote the result into", a.page, "and the chart into", img)


if __name__ == "__main__":
    main()
