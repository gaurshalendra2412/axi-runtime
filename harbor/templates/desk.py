#!/usr/bin/env python3
"""desk: the one tool of the order-desk task (Harbor format). The requests of the order desk arrive through it, one at a time, and every reply goes through it.

  desk start           the starting state of the database, as text (printed once is enough; it never changes)
  desk next            the current request: "step N | Rxxxx | request text" (the same request until it is answered)
  desk reply '<JSON>'  answers the current request with one JSON object of the grammar; the desk applies it to the database exactly as written
  desk status          how many requests are answered

There is no command that reads the database back: the agent keeps the state itself, as the kept-chat arm of docs/TRILEMMA_SQLITE_TEST.md does. A reply the desk does
not accept (not one JSON object of the grammar, the wrong request_id, or a database error) is returned with its reason and the request stays open; the third reply
that is not accepted closes the request with no change. Every attempt is written to the log, and the score is computed from that log alone (tests/verify.py replays
it on a fresh database), so editing the database file changes nothing.

Paths: DESK_HOME (default /opt/desk) holds this file, trilemma_core/ and data/; DESK_STATE (default /var/lib/desk) holds desk.db, progress.json and log.jsonl.
"""
import json
import os
import sqlite3
import sys

HOME = os.environ.get("DESK_HOME", "/opt/desk")
STATE = os.environ.get("DESK_STATE", "/var/lib/desk")
sys.path.insert(0, HOME)
from trilemma_core import ops, prompts, schema, sqlops   # noqa: E402

MAX_ATTEMPTS = 3                                          # one reply and two more after a rejection, as in the arms of Test 55
DB, PROGRESS, LOG = (os.path.join(STATE, n) for n in ("desk.db", "progress.json", "log.jsonl"))


def _load(name):
    with open(os.path.join(HOME, "data", name), encoding="utf-8") as f:
        return f.read()


def requests():
    return [json.loads(line) for line in _load("requests.jsonl").splitlines() if line.strip()]


def seed_rows():
    return json.loads(_load("seed.json"))


def start_state():
    """The database as it stands before the first request, from the seed file (not from the live database)."""
    return prompts.state_text(schema.dump(schema.connect(seed_rows())))


def init():
    os.makedirs(STATE, exist_ok=True)
    if not os.path.exists(DB):
        schema.connect(seed_rows(), path=DB).close()
        write_progress(dict(done=0, attempts=0))
        open(LOG, "a").close()


def read_progress():
    with open(PROGRESS, encoding="utf-8") as f:
        return json.load(f)


def write_progress(p):
    tmp = PROGRESS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(p, f)
    os.replace(tmp, PROGRESS)


def log(entry):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("repeated key")
    return dict(pairs)


def strict_object(text):
    """(op, "") for exactly one JSON object and nothing else, else (None, reason)."""
    try:
        op = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except ValueError as e:
        return None, "not one JSON object (%s)" % e
    if not isinstance(op, dict):
        return None, "not one JSON object"
    return op, ""


def cmd_reply(text):
    reqs = requests()
    p = read_progress()
    if p["done"] >= len(reqs):
        print("No open request: all %d are answered." % len(reqs))
        return 0
    cur = reqs[p["done"]]
    step, rid = cur["step"], cur["request_id"]
    op, why = strict_object(text)
    status, detail = "parse_error", why
    if op is not None:
        if op.get("request_id") != rid:
            status, detail = "parse_error", "request_id must be %s, the id of the current request" % rid
        else:
            conn = sqlite3.connect(DB, isolation_level=None)
            conn.execute("PRAGMA foreign_keys = ON")
            status, detail = sqlops.apply_sql(conn, op, step)
            conn.close()
    attempt = p["attempts"] + 1
    entry = dict(step=step, request_id=rid, attempt=attempt, reply=text, status=status, detail=detail)
    if status in ("committed", "refused"):
        entry["op"] = op
        log(entry)
        write_progress(dict(done=p["done"] + 1, attempts=0))
        print(prompts.result_line(status))
    elif attempt >= MAX_ATTEMPTS:
        entry["closed"] = "exhausted"
        log(entry)
        write_progress(dict(done=p["done"] + 1, attempts=0))
        print(prompts.result_line("exhausted", detail), "The request is closed.")
    else:
        log(entry)
        write_progress(dict(done=p["done"], attempts=attempt))
        print("Not accepted: %s. Nothing changed. You may reply again to the same request (attempt %d of %d used)." % (detail, attempt, MAX_ATTEMPTS))
    return 0


def main(argv):
    if not argv or argv[0] not in ("start", "next", "reply", "status"):
        print(__doc__.split("\n\n")[0])
        return 2
    init()
    cmd = argv[0]
    reqs = requests()
    if cmd == "start":
        print("Starting state of the database:\n" + start_state())
    elif cmd == "next":
        p = read_progress()
        if p["done"] >= len(reqs):
            print("No more requests: all %d are answered." % len(reqs))
        else:
            print(reqs[p["done"]]["text"])
    elif cmd == "status":
        print("%d of %d requests answered." % (read_progress()["done"], len(reqs)))
    else:
        if len(argv) != 2:
            print("usage: desk reply '<one JSON object>'")
            return 2
        return cmd_reply(argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
