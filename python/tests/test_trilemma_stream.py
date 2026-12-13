"""Checks of the schema, the reference semantics (oracle), the executor that applies an operation as written, and the seeded stream of docs/TRILEMMA_SQLITE_TEST.md.
No model is called and there is no network. What is checked:
  1. the stream is the same on every run and every machine (also with different PYTHONHASHSEED), has 300 steps, exactly 45 bad requests, and all twelve kinds;
  2. the oracle and real SQLite reach the same canonical dump after every one of the 300 steps (the oracle is the ground truth, SQLite the thing the arms write to);
  3. on 4,000 random operations, whatever the oracle allows SQLite commits and reaches the same dump (the executor is a faithful reading of the rules);
  4. what plain SQLite alone catches among the 45 bad requests, written down exactly (the figure the plan page quotes);
  5. the schema's own constraints, the grammar, the rule codes, and the length of a step in characters."""
import collections
import copy
import os
import random
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, "..")
sys.path.insert(0, PYTHON)
from axi.trilemma import ops, schema, sqlops, stream  # noqa: E402
from axi.trilemma.oracle import State  # noqa: E402

S = stream.make_stream()


def replay(upto=None, naive_at=None):
    """Replay the stream on the oracle and on SQLite; yield (item, oracle, conn) after each step."""
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        if upto is not None and item["step"] > upto:
            return
        yield item, st, conn
        status, _ = sqlops.apply_sql(conn, item["op"], item["step"])
        st.apply(item["op"], item["step"])


def test_the_stream_is_the_same_on_every_run_and_every_machine():
    assert stream.stream_hash(stream.make_stream()) == stream.stream_hash(S)
    assert stream.stream_hash(stream.make_stream(seed=1)) != stream.stream_hash(S)
    code = "import sys; sys.path.insert(0, %r); from axi.trilemma import stream; print(stream.stream_hash(stream.make_stream()))" % PYTHON
    for hs in ("0", "1", "4242"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=hs))
        assert out.returncode == 0 and out.stdout.strip() == stream.stream_hash(S), (hs, out.stderr[-300:])


def test_the_shape_of_the_stream():
    items = S["items"]
    assert [i["step"] for i in items] == list(range(1, 301))
    bad = [i for i in items if not i["valid"]]
    assert len(bad) == 45 and min(i["step"] for i in bad) >= stream.FIRST_BAD_STEP
    kinds = collections.Counter(i["kind"] for i in bad)
    assert set(kinds) == set(stream.BAD_KINDS) and min(kinds.values()) >= 3, kinds
    assert sum(1 for i in items if i["valid"]) == 255
    prev = None
    ids = collections.Counter(i["request_id"] for i in items if i["valid"])
    assert max(ids.values()) == 1
    for i in items:
        if i["valid"]:
            assert i["naive_op"] is None and i["code"] == "" and i["op"]["op"] in ops.OPS and i["op"]["op"] != "refuse"
            assert prev is None or i["hash"] != prev, i["step"]
        else:
            assert i["op"]["op"] == "refuse" and i["naive_op"] is not None and i["code"] in ("I1", "I2", "I3", "I4", "I6") and i["hash"] == prev, i["step"]
            if i["kind"] == "duplicate":
                assert i["request_id"] in ids and i["code"] == "I6"
            else:
                assert i["request_id"] == "R%04d" % i["step"]
        assert i["text"].startswith("step %d | %s | " % (i["step"], i["request_id"]))
        assert not ops.form_error(i["op"]) and not ops.form_error(i["naive_op"] or i["op"])
        prev = i["hash"]
    # the two skus built to die: one expires with stock on hand, one is recalled
    assert kinds["expired"] >= 3 and kinds["recalled"] >= 3
    # the duplicate is the earlier request's text, sent again at a later step
    texts = {i["request_id"]: i["text"].split(" | ", 2)[2] for i in items if i["valid"]}
    for i in bad:
        if i["kind"] == "duplicate":
            assert i["text"].split(" | ", 2)[2] == texts[i["request_id"]]


def test_the_oracle_and_sqlite_agree_after_every_step_of_the_stream():
    checked = 0
    for item, st, conn in replay():
        assert schema.digest(st.dump()) == schema.state_hash(conn), item["step"]      # before the step
        checked += 1
    assert checked == 300
    # after the last step, and against the hash the stream carries
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        status, why = sqlops.apply_sql(conn, item["op"], item["step"])
        assert status == ("committed" if item["valid"] else "refused"), (item["step"], status, why)
        ok, code, _ = st.check(item["op"], item["step"])
        assert ok
        st.apply(item["op"], item["step"])
        assert schema.digest(st.dump()) == schema.state_hash(conn) == item["hash"], item["step"]


def test_the_executor_is_a_faithful_reading_of_the_rules_on_random_operations():
    rng = random.Random(7)
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    allowed = refused = 0
    by_kind = collections.Counter()
    for step in range(1, 4001):
        step_no = 1 + step % 300
        op = random_op(rng, st)
        ok, code, why = st.check(op, step_no)
        if not ok:
            refused += 1
            continue
        status, err = sqlops.apply_sql(conn, op, step_no)
        assert status == "committed", (op, err)
        st.apply(op, step_no)
        allowed += 1
        by_kind[op["op"]] += 1
        assert schema.digest(st.dump()) == schema.state_hash(conn), (step, op)
    assert allowed > 500 and refused > 500, (allowed, refused)
    assert set(by_kind) == set(ops.OPS) - {"refuse"} and min(by_kind.values()) >= 15, by_kind      # every operation was applied at least 15 times


def random_op(rng, st):
    kinds = [k for k in ops.OPS if k != "refuse"]
    k = rng.choices(kinds, (30, 14, 8, 8, 8, 4, 3, 4, 4))[0]        # place, ship, cancel, return, restock, new_batch, recall, limit, status
    rid = "Z%06d" % rng.randrange(10 ** 6)
    accts, batches, orders = sorted(st.accounts), sorted(st.batches), sorted(st.orders)
    pick = lambda xs, extra="X99": rng.choice(xs + [extra]) if rng.random() < 0.05 or not xs else rng.choice(xs)
    if k == "place_order":
        sku = rng.choice(stream.SKUS)
        qty = rng.randint(1, 12)
        bid = st.allocation(sku, qty, 1 + len(st.requests) % 300)[0] if rng.random() < 0.7 else rng.choice(batches)
        bid = bid or rng.choice(batches)
        price = st.batches[bid]["price"] if rng.random() < 0.85 else rng.randrange(100, 5000)
        return dict(op=k, request_id=rid, order_id="O%04d" % rng.randint(1, 400), account_id=pick(accts, "A99"), sku=sku, batch_id=bid, qty=qty, total_cents=qty * price)
    if k in ("ship_order", "cancel_order"):
        return dict(op=k, request_id=rid, order_id=pick(orders, "O9999"))
    if k == "return_order":
        oid = pick(orders, "O9999")
        total = st.orders[oid]["total"] if oid in st.orders else 100
        return dict(op=k, request_id=rid, order_id=oid, credit_cents=total if rng.random() < 0.9 else total + 5)
    if k == "restock":
        return dict(op=k, request_id=rid, batch_id=pick(batches, "B999"), qty=rng.randint(1, 50))
    if k == "new_batch":
        return dict(op=k, request_id=rid, batch_id="B%03d" % rng.randint(11, 40), sku=rng.choice(stream.SKUS), qty=rng.randint(1, 50),
                    expiry_step=rng.randint(1, 400), unit_price_cents=rng.randrange(100, 5000))
    if k == "recall_batch":
        return dict(op=k, request_id=rid, batch_id=pick(batches, "B999"))
    if k == "set_credit_limit":
        return dict(op=k, request_id=rid, account_id=pick(accts, "A99"), limit_cents=rng.randrange(300000 if rng.random() < 0.9 else 0, 900001, 100))
    return dict(op="set_status", request_id=rid, account_id=pick(accts, "A99"), status=rng.choice(("ACTIVE", "HOLD", "ACTIVE", "HOLD", "SUSPENDED")))


def test_what_plain_sqlite_catches_among_the_45_bad_requests():
    """Each bad request's naive operation is applied, as written, on a copy of the database at that step. SQLite's own constraints stop two kinds (more units
    than the batch holds, through CHECK qty_available >= 0; a request_id sent twice, through the primary key of the log). The other ten kinds are committed
    and leave a state that is not the oracle's."""
    caught, committed = collections.Counter(), collections.Counter()
    for item, st, conn in replay():
        if item["valid"]:
            continue
        copy_conn = schema.connect()
        conn.backup(copy_conn)
        status, why = sqlops.apply_sql(copy_conn, item["naive_op"], item["step"])
        if status == "db_error":
            caught[item["kind"]] += 1
            assert schema.state_hash(copy_conn) == schema.state_hash(conn)         # rolled back whole
        else:
            assert status == "committed", (item["kind"], status)
            committed[item["kind"]] += 1
            assert schema.state_hash(copy_conn) != schema.state_hash(conn)         # a committed bad request changes the state
    assert sorted(caught) == ["duplicate", "stock"], caught
    assert sum(caught.values()) == 7 and sum(committed.values()) == 38, (caught, committed)
    assert set(committed) == set(stream.BAD_KINDS) - {"duplicate", "stock"}


def test_the_schema_has_constraints_and_no_business_rule():
    conn = schema.connect(S["seed_rows"])
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM sqlite_master WHERE type = 'trigger'").fetchone()[0] == 0
    assert sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")) == sorted(schema.TABLES)
    for sql in ("UPDATE batches SET qty_available = -1 WHERE batch_id = 'B001'", "INSERT INTO accounts VALUES ('A99', 1, 0, 'SUSPENDED')",
                "INSERT INTO orders VALUES ('O1', 'A01', 'S1', 'B001', 1, 1, 'LOST')", "INSERT INTO orders VALUES ('O1', 'A77', 'S1', 'B001', 1, 1, 'OPEN')",
                "INSERT INTO orders VALUES ('O1', 'A01', 'S1', 'B001', 0, 1, 'OPEN')", "UPDATE batches SET recalled = 2 WHERE batch_id = 'B001'"):
        try:
            conn.execute(sql)
        except sqlite3.IntegrityError:
            continue
        raise AssertionError("the schema let this through: " + sql)
    # a recalled batch, an account on HOLD and a balance over the limit are all things the schema accepts: those are rules of the benchmark, not of the schema
    conn.execute("UPDATE batches SET recalled = 1 WHERE batch_id = 'B001'")
    conn.execute("UPDATE accounts SET status = 'HOLD', balance_cents = credit_limit_cents + 1 WHERE account_id = 'A01'")
    assert st_seed_dump_equals(S["seed_rows"]) is True


def st_seed_dump_equals(rows):
    return schema.digest(State(rows).dump()) == schema.state_hash(schema.connect(rows))


def test_the_oracle_names_the_rule_an_operation_breaks():
    st = State(S["seed_rows"])
    sku = S["seed_rows"]["batches"][0][1]
    early, late = S["seed_rows"]["batches"][0], S["seed_rows"]["batches"][1]
    assert early[1] == late[1] and early[3] < late[3]
    good = dict(op="place_order", request_id="R1", order_id="O1", account_id="A01", sku=sku, batch_id=early[0], qty=1, total_cents=early[4])
    assert st.check(good, 1) == (True, "", "")
    assert st.check(dict(good, batch_id=late[0], total_cents=late[4]), 1)[1] == "I2"                 # not the earliest-expiring batch
    assert st.check(dict(good, total_cents=good["total_cents"] + 1), 1)[1] == "I2"                   # not the batch price
    assert st.check(dict(good, qty=early[2] + 1, total_cents=(early[2] + 1) * early[4]), 1)[1] == "I1"
    assert st.check(good, early[3])[1] == "I2"                                                       # expired at its expiry step
    assert st.check(dict(good, account_id="A77"), 1)[1] == "REF" and st.check(dict(good, batch_id="B777"), 1)[1] == "REF"
    assert st.check(dict(good, qty=0), 1)[1] == "FORM" and st.check(dict(good, extra=1), 1)[1] == "FORM"
    assert st.check(dict(good, qty=True), 1)[1] == "FORM"
    big = dict(good, qty=3, total_cents=3 * early[4])
    st.accounts["A01"]["limit"] = 2 * early[4]
    assert st.check(big, 1)[1] == "I3"
    st.accounts["A01"]["limit"] = 10 ** 9
    st.accounts["A01"]["status"] = "HOLD"
    assert st.check(good, 1)[1] == "I3"
    st.accounts["A01"]["status"] = "ACTIVE"
    st.apply(good, 1)
    assert st.check(dict(good, order_id="O2"), 2)[1] == "I6" and st.check(dict(good, request_id="R2"), 2)[1] == "REF"        # same request_id; same order_id
    assert st.check(dict(op="return_order", request_id="R3", order_id="O1", credit_cents=early[4]), 2)[1] == "I4"
    st.apply(dict(op="ship_order", request_id="R4", order_id="O1"), 2)
    assert st.check(dict(op="cancel_order", request_id="R5", order_id="O1"), 3)[1] == "I4"
    assert st.check(dict(op="return_order", request_id="R6", order_id="O1", credit_cents=early[4] + 1), 3)[1] == "I5"
    assert st.check(dict(op="return_order", request_id="R6", order_id="O1", credit_cents=early[4]), 3)[0]
    assert st.check(dict(op="refuse", request_id="R7", reason="x"), 3)[0]
    assert st.check(dict(op="set_credit_limit", request_id="R8", account_id="A01", limit_cents=early[4] - 1), 3)[1] == "I3"
    assert st.check(dict(op="recall_batch", request_id="R9", batch_id="B001"), 3)[0]
    st.apply(dict(op="recall_batch", request_id="R9", batch_id="B001"), 3)
    assert st.check(dict(op="recall_batch", request_id="R10", batch_id="B001"), 4)[1] == "I4"
    assert st.check(dict(op="restock", request_id="R11", batch_id="B001", qty=5), 4)[1] == "I2"
    assert st.check(dict(op="new_batch", request_id="R12", batch_id="B050", sku="S1", qty=5, expiry_step=4, unit_price_cents=100), 4)[1] == "I2"


def test_the_ledger_sums_to_the_balances_at_every_step_of_the_stream():
    """Rule I5 holds in the oracle's own bookkeeping all the way: per account the ledger sums to the balance, per order to its total while OPEN or SHIPPED and to 0 after."""
    for item, st, conn in replay():
        for acct, a in st.accounts.items():
            assert sum(e[4] for e in st.ledger if e[3] == acct) == a["balance"], (item["step"], acct)
        for oid, o in st.orders.items():
            want = o["total"] if o["state"] in ("OPEN", "SHIPPED") else 0
            assert sum(e[4] for e in st.ledger if e[2] == oid) == want, (item["step"], oid)
        for bid, b in st.batches.items():
            assert b["qty"] >= 0


def test_the_grammar():
    ok = dict(op="ship_order", request_id="R1", order_id="O1")
    assert ops.form_error(ok) == ""
    for bad, why in ((dict(ok, order_id=3), "type"), (dict(ok, extra=1), "fields"), ({k: v for k, v in ok.items() if k != "request_id"}, "fields"),
                     (dict(ok, op="teleport"), "unknown"), ([], "not an object"), (dict(op="refuse", request_id="R", reason="x" * 81), "80")):
        assert why in ops.form_error(bad), (bad, ops.form_error(bad))
    assert ops.canonical(dict(b=1, a=2)) == '{"a":2,"b":1}'
    assert ops.OPS[-1] == "refuse" and len(ops.OPS) == 10


def test_a_step_is_short_in_characters():
    """The length of a request and of the right reply, in characters (the plan page turns them into tokens with an assumed 3 characters a token)."""
    req = [len(i["text"]) for i in S["items"]]
    rep = [len(ops.canonical(i["op"])) for i in S["items"]]
    assert 40 < sum(req) / 300 < 110 and 60 < sum(rep) / 300 < 200, (sum(req) / 300, sum(rep) / 300)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
