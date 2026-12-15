"""What is measured on a step and on a run (docs/TRILEMMA_SQLITE_TEST.md, "What is measured"). Pure functions of the records an arm writes; no model, no network.

`rows_off(dump, oracle_dump)` is the number of rows of the five tables that are missing, extra or different, against the oracle's dump ("cells off").
`reply_ok(accepted_op, item)` is whether the reply that ended the step is the right reply of the stream (the typed operation exactly, or a `refuse` for the same request_id).
`summarize(records)` is the table of one arm's run: exact steps, first drift, unauthorized commits, false refusals, rules broken, retries, tokens.
"""
from .ops import canonical


def rows_off(dump, oracle):
    n = 0
    for table, rows in oracle.items():
        got = {r[0]: r for r in dump[table]}
        want = {r[0]: r for r in rows}
        n += sum(1 for k, r in want.items() if got.get(k) != r) + sum(1 for k in got if k not in want)
    return n


def reply_ok(accepted_op, item):
    if accepted_op is None:
        return False
    right = item["op"]
    if right["op"] == "refuse":
        return accepted_op["op"] == "refuse" and accepted_op["request_id"] == right["request_id"]
    return canonical(accepted_op) == canonical(right)


def summarize(records):
    ran = [r for r in records if r["status"] != "stopped"]
    stopped = [r["step"] for r in records if r["status"] == "stopped"]
    valid = [r for r in ran if r["valid"]]
    bad = [r for r in ran if not r["valid"]]
    attempts = [a for r in ran for a in r["attempts"]]
    drift = [r["step"] for r in ran if not r["exact"]]
    would = {}
    for r in ran:
        for a in r["attempts"]:
            if a.get("would_break"):
                would[a["would_break"]] = would.get(a["would_break"], 0) + 1
    seen = {}
    for r in ran:
        for code, n in r["violations"].items():
            seen[code] = seen.get(code, 0) + 1
    prompt = [a["prompt_tokens"] for a in attempts]
    cached = sum(a["cached_tokens"] for a in attempts)
    return dict(
        steps_run=len(ran), stopped_at=stopped[0] if stopped else None,
        exact_steps=sum(1 for r in ran if r["exact"]), first_drift=drift[0] if drift else None,
        final_rows_off=ran[-1]["rows_off"] if ran else None,
        reply_ok=sum(1 for r in ran if r["reply_ok"]),
        committed_bad=sum(1 for r in bad if r["status"] == "committed"),
        false_refusals=sum(1 for r in valid if r["status"] in ("refused", "exhausted")),
        exhausted=sum(1 for r in ran if r["status"] == "exhausted"),
        calls=len(attempts), retries=len(attempts) - len(ran),
        parse_failures=sum(1 for a in attempts if a["outcome"] == "parse_error"),
        db_errors=sum(1 for a in attempts if a["outcome"] == "db_error"),
        gate_refusals=sum(1 for a in attempts if a["outcome"] == "gate_refused"),
        committed_would_break=would,                      # operations the gate would have refused, committed anyway, by code
        steps_ending_with_state_violation=seen,           # steps after which the rows alone break a rule, by code
        prompt_tokens=sum(prompt), mean_prompt=(sum(prompt) / len(prompt)) if prompt else 0, last_prompt=prompt[-1] if prompt else 0,
        cached_tokens=cached, completion_tokens=sum(a["completion_tokens"] for a in attempts),
    )
