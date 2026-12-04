#!/usr/bin/env python3
"""Reads the logs of a rerun of Test 51 (E-Commerce Bench) or Test 52 (Vending Bench) and prints the figures the two
pages lead with, next to the saved ones. No model call and no network.

The runners (axi_ecom_arm.py, axi_vending_arm.py) write the provider's usage fields of every model call to a usage
log; the dollars here are list prices applied to those fields ($0.75, $0.075 cached and $3.75 per million tokens),
the same as on the pages. A live run samples the model again, so a rerun lands near the saved figures and does not
repeat them to the cent.

  python3 -m axi.experiments.rerun_summary ecom    --b-usage B_usage.jsonl --b-summary B/arm_summary.json \
                                                   --a-usage A_usage.jsonl --a-summary A/arm_summary.json
  python3 -m axi.experiments.rerun_summary vending --seed 1 --b DIR_OF_ARM_B --a DIR_OF_ARM_A
"""
import argparse, json, math, os, statistics, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SAVED = {"ecom": os.path.join(ROOT, "docs", "results", "ecom_cost_pair.json"),
         "vending": os.path.join(ROOT, "docs", "results", "vending_bench_pair.json")}
CHECKPOINTS = (5, 10, 15, 20, 25, 30)  # Vending Bench: simulated days at which the cumulative table is read
ECOM_CHECKPOINTS = (10, 20, 30, 40, 50, 60)  # E-Commerce Bench


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def p90(xs):
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.9 * len(xs)) - 1)] if xs else 0.0


def usage_figures(rows):
    """Totals over the model calls in `rows` (each row has pt, ct, cached, usd, dt)."""
    n = len(rows)
    pt = sum(r["pt"] for r in rows)
    lat = [r["dt"] for r in rows]
    return {"calls": n, "agent_usd": round(sum(r["usd"] for r in rows), 4), "prompt_tokens": pt,
            "prompt_per_call": round(pt / n) if n else 0, "max_prompt": max((r["pt"] for r in rows), default=0),
            "cached_share": round(sum(r["cached"] for r in rows) / pt, 3) if pt else 0.0,
            "output_tokens": sum(r["ct"] for r in rows),
            "latency_s": [round(statistics.mean(lat), 1), round(statistics.median(lat), 1), round(p90(lat), 1), round(max(lat))] if lat else [0, 0, 0, 0]}


def _cumulative(usds, days, checkpoints):
    """[[D, dollars of the calls made on simulated day D or earlier, number of those calls], ...]"""
    return [[d, round(sum(u for u, x in zip(usds, days) if x <= d), 3), sum(1 for x in days if x <= d)] for d in checkpoints]


def _carry_days(rows):
    """The simulated day at each call; a call whose row has no day takes the day of the call before it."""
    last, out = 0, []
    for r in rows:
        d = r.get("day")
        if isinstance(d, (int, float)):
            last = d
        out.append(last)
    return out


def ecom_arm(usage_path, summary_path=None):
    rows = read_jsonl(usage_path)
    agent = [r for r in rows if r.get("agent")]
    out = usage_figures(agent)
    out["cumulative"] = _cumulative([r["usd"] for r in agent], _carry_days(agent), ECOM_CHECKPOINTS)
    sup = [r for r in rows if not r.get("agent")]
    out["supplier_usd"] = round(sum(r["usd"] for r in sup), 4)
    out["supplier_calls"] = len(sup)
    if summary_path and os.path.exists(summary_path):
        s = json.load(open(summary_path, encoding="utf-8"))
        out.update({"final_balance": s.get("final_balance"), "final_day": s.get("final_day"), "termination": s.get("termination"),
                    "wall_s": round(s["wall_s"]) if s.get("wall_s") is not None else None})
    return out


def vending_arm(run_dir):
    rows = read_jsonl(os.path.join(run_dir, "usage.jsonl"))
    out = usage_figures(rows)
    out["tool_calls_requested"] = sum(r.get("n_calls", 0) for r in rows)
    out["cumulative"] = _cumulative([r["usd"] for r in rows], [r.get("truth_day") or 0 for r in rows], CHECKPOINTS)
    res = os.path.join(run_dir, "result.json")
    if os.path.exists(res):
        s = json.load(open(res, encoding="utf-8"))
        out.update({"outcome": s.get("outcome"), "days": s.get("days_operated"), "final_balance": s.get("final_balance"),
                    "wall_s": round(s["wall_s"]) if s.get("wall_s") is not None else None})
    return out


def _ratio(a, b):
    return "%.2f" % (a / b) if b else "n/a"


def _fmt(v):
    if isinstance(v, float):
        return "{:,.4f}".format(v) if abs(v) < 10 else "{:,.2f}".format(v)
    if isinstance(v, int):
        return "{:,}".format(v)
    if isinstance(v, list):
        return " / ".join(str(x) for x in v)
    return "-" if v is None else str(v)


def table(title, b, a, saved_b, saved_a, keys):
    lines = [title, "| measure | yours: B | yours: A | A / B | saved: B | saved: A | saved A / B |", "|---|---|---|---|---|---|---|"]
    for key, label in keys:
        vb, va = b.get(key), a.get(key)
        sb, sa = (saved_b or {}).get(key), (saved_a or {}).get(key)
        num = all(isinstance(x, (int, float)) for x in (vb, va))
        snum = all(isinstance(x, (int, float)) for x in (sb, sa))
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (label, _fmt(vb), _fmt(va), _ratio(va, vb) if num else "", _fmt(sb), _fmt(sa),
                                                                   _ratio(sa, sb) if snum else ""))
    return "\n".join(lines)


ECOM_KEYS = [("calls", "agent model calls"), ("agent_usd", "agent dollars (list price)"), ("prompt_tokens", "prompt tokens, total"),
             ("prompt_per_call", "prompt tokens per call"), ("max_prompt", "largest single prompt"), ("cached_share", "cached share of prompt tokens"),
             ("output_tokens", "output tokens"), ("supplier_usd", "supplier-simulator dollars"), ("latency_s", "latency mean / median / p90 / max (s)"),
             ("wall_s", "wall time (s)"), ("final_balance", "final balance"), ("termination", "how the run ended")]
VENDING_KEYS = [("calls", "agent model calls"), ("agent_usd", "agent dollars (list price)"), ("prompt_tokens", "prompt tokens, total"),
                ("prompt_per_call", "prompt tokens per call"), ("max_prompt", "largest single prompt"), ("cached_share", "cached share of prompt tokens"),
                ("output_tokens", "output tokens"), ("latency_s", "latency mean / median / p90 / max (s)"), ("wall_s", "wall time (s)"),
                ("final_balance", "final balance (start 1,500)"), ("days", "days operated"), ("outcome", "how the run ended")]


def _cum_table(checkpoints, b, a, saved_b, saved_a, days_b, days_a):
    rows = ["| day | yours: B | yours: A | A / B | saved: B | saved: A | saved A / B |", "|---|---|---|---|---|---|---|"]
    for i, d in enumerate(checkpoints):
        yb = b["cumulative"][i] if days_b is None or d <= days_b else None  # a day your run did not reach is left empty
        ya = a["cumulative"][i] if days_a is None or d <= days_a else None
        qb, qa = saved_b[i], saved_a[i]
        cell = lambda x: "$%.3f (%d)" % (x[1], x[2]) if x else "-"
        rows.append("| %d | %s | %s | %s | %s | %s | %s |" % (d, cell(yb), cell(ya), _ratio(ya[1], yb[1]) if yb and ya else "", cell(qb), cell(qa), _ratio(qa[1], qb[1])))
    return "Cumulative agent dollars up to simulated day D (model calls in brackets):\n" + "\n".join(rows)


def _coverage_note(b, a, key, full):
    db, da = b.get(key), a.get(key)
    if all(isinstance(x, (int, float)) for x in (db, da)) and min(db, da) < full:
        return ("Note: your runs covered %s (B) and %s (A) simulated days; the saved columns cover all %d. The totals above are therefore not like for like: "
                "read the table below at the day your run reached.") % (db, da, full)
    return ""


def report(kind, b, a, seed=None):
    saved = json.load(open(SAVED[kind], encoding="utf-8"))
    if kind == "ecom":
        sb, sa = dict(saved["arms"]["B"], termination=saved["termination"]["B"]), dict(saved["arms"]["A"], termination=saved["termination"]["A"])
        head = "Test 51, E-Commerce Bench, 60 simulated days (docs/ECOM_COST_PAIR.md)"
        keys, checkpoints, key, full = ECOM_KEYS, ECOM_CHECKPOINTS, "final_day", 60
        cum_b = [[c["day"], c["B"][0], c["B"][1]] for c in saved["cumulative_agent_usd"]]
        cum_a = [[c["day"], c["A"][0], c["A"][1]] for c in saved["cumulative_agent_usd"]]
    else:
        sb, sa = saved["seeds"][str(seed)]["B"], saved["seeds"][str(seed)]["A"]
        head = "Test 52, Vending Bench, seed %s, 30 simulated days (docs/VENDING_BENCH_PAIR.md)" % seed
        keys, checkpoints, key, full = VENDING_KEYS, CHECKPOINTS, "days", 30
        cum_b, cum_a = sb["cumulative"], sa["cumulative"]
    text = table(head, b, a, sb, sa, keys)
    note = _coverage_note(b, a, key, full)
    if note:
        text += "\n\n" + note
    text += "\n\n" + _cum_table(checkpoints, b, a, cum_b, cum_a, b.get(key), a.get(key))
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    e = sub.add_parser("ecom")
    for k in ("b-usage", "b-summary", "a-usage", "a-summary"):
        e.add_argument("--" + k)
    v = sub.add_parser("vending")
    v.add_argument("--seed", type=int, required=True)
    v.add_argument("--b", required=True)
    v.add_argument("--a", required=True)
    for p in (e, v):
        p.add_argument("--json", help="also write the figures of this rerun to this file")
    args = ap.parse_args(argv)
    if args.kind == "ecom":
        b, a = ecom_arm(args.b_usage, args.b_summary), ecom_arm(args.a_usage, args.a_summary)
        print(report("ecom", b, a))
    else:
        b, a = vending_arm(args.b), vending_arm(args.a)
        print(report("vending", b, a, args.seed))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"B": b, "A": a}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
