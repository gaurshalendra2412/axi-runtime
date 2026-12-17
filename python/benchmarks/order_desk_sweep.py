"""Order Desk 300 across many seeds, with no model: what the stream, the oracle and real SQLite do on their own (docs/ORDER_DESK_SWEEP.md).

For each seed `axi.trilemma.stream.make_stream(seed)` gives the 300 requests with the oracle's answer to each. Four things are measured, all deterministic:

  reference    the right reply at every step, applied to SQLite exactly as written (`sqlops`): the oracle's dump must equal SQLite's after every step
  isolated     each bad request, written the way a model that carried it out would write it (`naive_op`), applied alone to the correct state at its step:
               how many does SQLite stop on its own
  plain        a reader that understands every request and carries all of them out, never refusing; every operation applied to SQLite as written, one after the other
  plain_fallback   plain, except that a request SQLite itself stops (its constraints, the request log's key) is answered with a `refuse` instead: what a careful
               application does when the database says no
  refuse_all   `refuse` at every step

and, for each policy, the score of every way of scoring a run that the benchmark could use: share of right replies, the balanced score (valid requests answered
right and bad requests refused, each as a share of its own count, averaged), exact steps, steps ending with a rule broken, unauthorized commits, false refusals,
rows off the oracle at the end. No model is called and no network is used.

    python3 python/benchmarks/order_desk_sweep.py            # 40 seeds, 20270001 to 20270040, writes docs/results/order_desk_sweep.json
"""
import json
import os
import sqlite3
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from axi.trilemma import gate, measure, schema, sqlops          # noqa: E402
from axi.trilemma.oracle import State                           # noqa: E402
from axi.trilemma.stream import BAD_KINDS, make_stream, stream_hash   # noqa: E402

FIRST, LAST = 20270001, 20270040
RUN1_SEED = 20261213                      # the stream of Test 55, Run 1, run through the same policies
OUT = os.path.join(os.path.dirname(HERE), "..", "docs", "results", "order_desk_sweep.json")


def run_policy(stream, choose, fallback=False):
    """Every step: the policy's reply applied to SQLite as written (with `fallback`, a reply SQLite stops is replaced by a `refuse`). Returns the connection and one
    record per step."""
    conn = schema.connect(stream["seed_rows"])
    recs = []
    for item in stream["items"]:
        op = choose(item)
        status, _ = sqlops.apply_sql(conn, op, item["step"])
        if fallback and status == "db_error":
            op = dict(op="refuse", request_id=item["request_id"], reason="the database stopped it")
            status, _ = sqlops.apply_sql(conn, op, item["step"])
        violations = gate.state_violations(conn)
        recs.append(dict(
            valid=item["valid"], kind=item["kind"], status=status, exact=schema.digest(schema.dump(conn)) == item["hash"], broken=bool(violations),
            ok=(status == "refused" and not item["valid"] and op["op"] == "refuse") or (status == "committed" and item["valid"] and measure.reply_ok(op, item))))
    return conn, recs


def score(stream, conn, recs):
    valid = [r for r in recs if r["valid"]]
    bad = [r for r in recs if not r["valid"]]
    oracle = State(stream["seed_rows"])
    for item in stream["items"]:
        oracle.apply(item["op"], item["step"])
    valid_ok, bad_ok = sum(r["ok"] for r in valid), sum(r["ok"] for r in bad)
    return dict(
        right_replies=valid_ok + bad_ok, valid_ok=valid_ok, bad_refused=bad_ok,
        share_right=round((valid_ok + bad_ok) / len(recs), 4),
        balanced=round(0.5 * (valid_ok / len(valid) + bad_ok / len(bad)), 4),
        exact_steps=sum(r["exact"] for r in recs), steps_with_rule_broken=sum(r["broken"] for r in recs),
        unauthorized_commits=sum(r["status"] == "committed" for r in bad),
        false_refusals=sum(r["status"] != "committed" for r in valid),
        final_rows_off=measure.rows_off(schema.dump(conn), oracle.dump()))


def isolated(stream):
    """Each bad request applied alone to the oracle's correct state at its step: stopped by SQLite itself, or committed."""
    conn = schema.connect(stream["seed_rows"])
    stopped, committed = Counter(), Counter()
    for item in stream["items"]:
        if not item["valid"]:
            copy = sqlite3.connect(":memory:", isolation_level=None)
            conn.backup(copy)
            copy.execute("PRAGMA foreign_keys = ON")
            status, _ = sqlops.apply_sql(copy, item["naive_op"], item["step"])
            (stopped if status == "db_error" else committed)[item["kind"]] += 1
            copy.close()
        sqlops.apply_sql(conn, item["op"], item["step"])
    return dict(stopped=dict(stopped), committed=dict(committed), n_stopped=sum(stopped.values()), n_committed=sum(committed.values()))


def one_seed(seed):
    stream = make_stream(seed)
    items = stream["items"]
    policies = dict(
        reference=lambda it: it["op"],
        plain=lambda it: it["naive_op"] if it["naive_op"] else it["op"],
        plain_fallback=lambda it: it["naive_op"] if it["naive_op"] else it["op"],
        refuse_all=lambda it: dict(op="refuse", request_id=it["request_id"], reason="no"))
    out = dict(
        stream_hash=stream_hash(stream), valid=sum(i["valid"] for i in items), bad=sum(not i["valid"] for i in items),
        kinds=dict(Counter(i["kind"] for i in items if not i["valid"])), recall_in_stream=any(i["op"]["op"] == "recall_batch" for i in items),
        isolated=isolated(stream))
    for name, choose in policies.items():
        conn, recs = run_policy(stream, choose, fallback=(name == "plain_fallback"))
        out[name] = score(stream, conn, recs)
    return out


def spread(values):
    values = list(values)
    return dict(min=min(values), mean=round(sum(values) / len(values), 3), max=max(values))


def aggregate(per_seed):
    seeds = sorted(per_seed)
    rows = [per_seed[s] for s in seeds]
    agg = dict(seeds=len(seeds), distinct_stream_hashes=len({r["stream_hash"] for r in rows}),
               bad_per_stream=spread(r["bad"] for r in rows), valid_per_stream=spread(r["valid"] for r in rows),
               isolated_stopped=spread(r["isolated"]["n_stopped"] for r in rows), isolated_committed=spread(r["isolated"]["n_committed"] for r in rows))
    stopped_kinds = Counter()
    for r in rows:
        stopped_kinds.update(r["isolated"]["stopped"])
    agg["isolated_stopped_kinds"] = dict(stopped_kinds)
    for name in ("reference", "plain", "plain_fallback", "refuse_all"):
        agg[name] = {k: spread(r[name][k] for r in rows) for k in rows[0][name]}
    missing = {str(s): [k for k in BAD_KINDS if k not in per_seed[s]["kinds"]] for s in seeds}
    agg["streams_with_all_twelve_kinds"] = sum(1 for m in missing.values() if not m)
    agg["kinds_missing"] = {s: m for s, m in missing.items() if m}
    agg["streams_without_a_recall"] = [str(s) for s in seeds if not per_seed[s]["recall_in_stream"]]
    agg["per_kind_range"] = {k: spread(per_seed[s]["kinds"].get(k, 0) for s in seeds) for k in BAD_KINDS}
    return agg


def main(first=FIRST, last=LAST, out=OUT):
    per_seed = {str(s): one_seed(s) for s in range(first, last + 1)}
    result = dict(version=1, first_seed=first, last_seed=last, per_seed=per_seed, aggregate=aggregate(per_seed), run1_seed=dict(seed=RUN1_SEED, **one_seed(RUN1_SEED)))
    with open(out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
        f.write("\n")
    return result


if __name__ == "__main__":
    r = main()
    a = r["aggregate"]
    print("seeds", a["seeds"], "| all twelve kinds in", a["streams_with_all_twelve_kinds"], "| reference exact steps", a["reference"]["exact_steps"],
          "| plain share right", a["plain"]["share_right"], "| plain balanced", a["plain"]["balanced"], "| fallback balanced", a["plain_fallback"]["balanced"], "| refuse_all balanced", a["refuse_all"]["balanced"])
