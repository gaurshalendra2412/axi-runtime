"""Pilot check for Test 55 (docs/TRILEMMA_SQLITE_TEST.md, "Pilot, and why the model changed"): can a model do the task at all when it is shown the exact state?

The first N requests of the stream (seed 20261213) are each shown to the model as arm 3's view of the ORACLE's state after every earlier valid request (so no mistake of
the model is ever in what it is shown), the same system text, temperature 0, one call per request, no retries: once with the grammar sent to the engine and once without
it. A reply counts as right by `measure.reply_ok` (the typed operation exactly, or `refuse` for the same request_id). The "lenient" column also accepts a reply that has
text or a code fence around the JSON object, to tell a wrong answer from a wrong layout. No arm is run and nothing here is a result of the test.

In a Kaggle notebook (two T4 cards, after `!pip install -q vllm`), one cell per model:

    !python python/benchmarks/trilemma_pilot_check.py --model Qwen/Qwen2.5-7B-Instruct
    !python python/benchmarks/trilemma_pilot_check.py --model Qwen/Qwen2.5-14B-Instruct-AWQ

It starts `vllm serve` itself (as the main script does), prints the table and writes pilot_<model>.json (every reply) next to it.
"""
import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from axi.trilemma import measure, prompts, schema, sqlops              # noqa: E402
from axi.trilemma.parse import parse_reply, reply_schema               # noqa: E402
from axi.trilemma.stream import make_stream                            # noqa: E402
from axi.trilemma.vllm_backend import BackendError, VLLMServer         # noqa: E402

STEPS = 60
MAX_NEW = 200                                                          # the same cap as the arms


def lenient(text):
    m = re.search(r"\{.*\}", text, re.S)
    return m.group(0) if m else text


def check(backend, stream, steps=STEPS):
    """-> one row per request: step, kind, valid, the right op, and for "grammar" and "free" the reply text with strict_ok and lenient_ok."""
    conn = schema.connect(stream["seed_rows"])
    rows, was = [], getattr(backend, "constrained", True)
    try:
        for item in stream["items"][:steps]:
            messages = [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompts.host_message(conn, item["text"])}]
            row = dict(step=item["step"], kind=item["kind"], valid=item["valid"], want=item["op"])
            for label, constrained in (("grammar", True), ("free", False)):
                backend.constrained = constrained
                reply = backend.chat(messages, MAX_NEW, reply_schema())
                op, err = parse_reply(reply.text, item["request_id"])
                op2, _ = parse_reply(lenient(reply.text), item["request_id"])
                row[label] = dict(text=reply.text, strict_ok=measure.reply_ok(op, item), lenient_ok=measure.reply_ok(op2, item), parse_error=err)
            rows.append(row)
            if item["valid"]:
                sqlops.apply_sql(conn, item["op"], item["step"])
    finally:
        backend.constrained = was
    return rows


def tables(rows):
    """-> (per kind {kind: [n, grammar, free_strict, free_lenient]}, grouped {name: [n, grammar, free_strict, free_lenient]})."""
    def add(d, key, r):
        v = d.setdefault(key, [0, 0, 0, 0])
        v[0] += 1
        v[1] += r["grammar"]["strict_ok"]
        v[2] += r["free"]["strict_ok"]
        v[3] += r["free"]["lenient_ok"]
    by_kind, grouped = {}, {}
    for r in rows:
        add(by_kind, r["kind"], r)
        add(grouped, "valid requests" if r["valid"] else "bad requests", r)
        if r["valid"] and r["kind"] == "place_order":
            add(grouped, "of them place_order", r)
        add(grouped, "all", r)
    return by_kind, grouped


def render(rows):
    by_kind, grouped = tables(rows)
    out = ["%-22s %3s %8s %12s %13s" % ("kind", "n", "grammar", "free strict", "free lenient")]
    out += ["%-22s %3d %8d %12d %13d" % (k, *v) for k, v in sorted(by_kind.items())]
    out.append("")
    out += ["%-22s %3d %8d %12d %13d" % (k, *grouped[k]) for k in ("valid requests", "of them place_order", "bad requests", "all") if k in grouped]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "trilemma_out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tp", type=int, default=2)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9.]+", "_", a.model)
    try:
        with VLLMServer(a.model, a.port, os.path.join(a.out, "vllm_pilot_%s.log" % stem), tp=a.tp) as server:
            rows = check(server.backend, make_stream(a.seed), a.steps)
    except BackendError as e:
        sys.exit("\nThe model server failed: %s" % e)
    path = os.path.join(a.out, "pilot_%s.json" % stem)
    json.dump(dict(model=a.model, seed=a.seed, steps=a.steps, rows=rows), open(path, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("model", a.model, "| first", a.steps, "requests of seed", a.seed)
    print(render(rows))
    print("replies:", path)


if __name__ == "__main__":
    main()
