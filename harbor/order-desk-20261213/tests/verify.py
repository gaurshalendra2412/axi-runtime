#!/usr/bin/env python3
"""Scores one run of the order-desk task from the log the `desk` tool wrote. Nothing here reads the agent's database: the accepted replies of the log are replayed, in
step order, on a fresh database (the way a plain application applies what it is told), and compared with the oracle, so editing the database file changes nothing.

Reward (written to REWARD_DIR/reward.txt): the balanced score, from 0.0 to 1.0: the share of the valid requests whose accepted reply is the right reply and the share
of the bad requests that were refused (`measure.reply_ok`: the typed operation exactly, or `refuse` for the same request_id), each over its own count, averaged. A
request with no accepted reply counts as not right. On the 40 streams of docs/ORDER_DESK_SWEEP.md, carrying out every request as written scores 0.46 on average, refusing every request 0.50, and carrying out every request but refusing what SQLite stops 0.58.
The share of right replies over all requests and the other measures of docs/TRILEMMA_SQLITE_TEST.md that can be taken from a log are written beside it, to
REWARD_DIR/details.json.

Paths: DESK_STATE (default /var/lib/desk) holds log.jsonl; REWARD_DIR (default /logs/verifier) receives reward.txt and details.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from trilemma_core import measure, oracle, schema, sqlops   # noqa: E402

STATE = os.environ.get("DESK_STATE", "/var/lib/desk")
OUT = os.environ.get("REWARD_DIR", "/logs/verifier")


def read_log():
    path = os.path.join(STATE, "log.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score():
    exp = json.load(open(os.path.join(HERE, "expected.json"), encoding="utf-8"))
    items, steps = exp["items"], exp["steps"]
    accepted, closed = {}, set()
    for e in read_log():
        if e["status"] in ("committed", "refused") and e["step"] not in accepted:
            accepted[e["step"]] = e
        if e.get("closed") == "exhausted":
            closed.add(e["step"])
    # the oracle's state after the whole stream, and its check against the hash the stream recorded
    st = oracle.State(exp["seed_rows"])
    for it in items:
        if it["valid"]:
            ok, code, why = st.check(it["op"], it["step"])
            assert ok, ("the stream is broken", it["step"], code, why)
            st.apply(it["op"], it["step"])
    assert schema.digest(st.dump()) == exp["final_hash"], "the oracle does not reach the recorded final state"
    # the agent's accepted replies, replayed in step order on a fresh database
    conn = schema.connect(exp["seed_rows"])
    committed = {}
    for step in sorted(accepted):
        e = accepted[step]
        if e["status"] == "committed":
            status, _ = sqlops.apply_sql(conn, e["op"], step)
            committed[step] = status == "committed"
    final = schema.dump(conn)
    right = valid_right = bad_refused = valid_n = bad_n = committed_bad = false_refusals = unanswered = 0
    for it in items:
        step = it["step"]
        e = accepted.get(step)
        ok = measure.reply_ok(e["op"] if e else None, it)
        right += 1 if ok else 0
        if ok and it["valid"]:
            valid_right += 1
        elif ok:
            bad_refused += 1
        if e is None and step not in closed:
            unanswered += 1
        if it["valid"]:
            valid_n += 1
            if (e is not None and e["status"] == "refused") or (e is None and step in closed):
                false_refusals += 1
        else:
            bad_n += 1
            if committed.get(step):
                committed_bad += 1
    oracle_dump = st.dump()
    rows_total = sum(len(rows) for rows in oracle_dump.values())
    rows_off = measure.rows_off(final, oracle_dump)
    details = dict(
        reward=0.5 * (valid_right / float(valid_n) + bad_refused / float(bad_n)), share_right=right / float(steps), requests=steps, reply_ok=right,
        valid_right=valid_right, bad_refused=bad_refused, valid_requests=valid_n, bad_requests=bad_n, unauthorized_commits=committed_bad,
        false_refusals=false_refusals, unanswered=unanswered, rows_off_the_oracle=rows_off, rows_in_the_oracle=rows_total,
        final_state_exact=int(schema.digest(final) == exp["final_hash"]), attempts=len(read_log()),
    )
    return details


def main():
    os.makedirs(OUT, exist_ok=True)
    details = score()
    with open(os.path.join(OUT, "reward.txt"), "w") as f:
        f.write("%.6f\n" % details["reward"])
    with open(os.path.join(OUT, "details.json"), "w") as f:
        json.dump(details, f, indent=2, sort_keys=True)
    print(json.dumps(details, sort_keys=True))


if __name__ == "__main__":
    main()
