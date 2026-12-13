"""The differential test of the gate (python/axi/trilemma/gate.py) against the oracle (oracle.py), before any run of docs/TRILEMMA_SQLITE_TEST.md.

The oracle keeps the state in Python dicts; the gate asks SQLite with SQL and imports nothing from the oracle. They must say the same thing about every operation:
the same verdict (allowed or not) and the same code (FORM, REF, I1 to I6). Checked here:
  1. on every step of the stream, for the operation of the stream, for the operation a model would write if it carried a bad request out, and for 8 small
     mutations of each (a number moved, an id swapped, a field dropped or added, a type changed, a request_id taken from the log) plus 20 random operations,
     on the database as it stands at that step (about 9,000 operations);
  2. on a random walk of 4,000 allowed operations that takes the database into corners the stream never reaches (several recalls, orders in every state);
  3. every code is exercised, and every operation is both allowed and refused many times, so the agreement is not an agreement about nothing;
  4. the harness itself notices a gate that is wrong: three planted bugs, each found;
  5. the gate only reads; it does not import the oracle; whatever it allows SQLite commits;
  6. `state_violations`: nothing on any state the oracle reaches, and, applying each bad request as written, exactly the kinds a state alone can show."""
import ast
import collections
import copy
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, "..")
sys.path.insert(0, PYTHON)
from axi.trilemma import gate, ops, schema, sqlops, stream  # noqa: E402
from axi.trilemma.fuzz import mutants, random_op  # noqa: E402
from axi.trilemma.oracle import State  # noqa: E402

S = stream.make_stream()
CODES = {"", "FORM", "REF", "I1", "I2", "I3", "I4", "I5", "I6"}


class Tally:
    def __init__(self):
        self.pairs = collections.Counter()        # (op kind or "?", code) -> n
        self.disagree = []
        self.n = 0

    def compare(self, check, conn, st, op, step):
        want = st.check(op, step)
        got = check(conn, op, step)
        self.n += 1
        kind = op.get("op", "?") if isinstance(op, dict) else "?"
        self.pairs[(kind if kind in ops.OPS else "?", want[1])] += 1
        if (want[0], want[1]) != (got[0], got[1]):
            self.disagree.append((step, op, want, got))
        return want


def walk_stream(check, tally, seed=1):
    rng = random.Random(seed)
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        step = item["step"]
        cands = [item["op"]]
        if item["naive_op"]:
            cands.append(item["naive_op"])
        for base in list(cands):
            cands += mutants(rng, base, st, 8)
        cands += [random_op(rng, st, step=step, dup_rate=0.05, rich=True) for _ in range(20)]
        for op in cands:
            tally.compare(check, conn, st, op, step)
        status, why = sqlops.apply_sql(conn, item["op"], step)
        assert status == ("committed" if item["valid"] else "refused"), (step, status, why)
        st.apply(item["op"], step)


def walk_random(check, tally, seed=7, n=4000):
    rng = random.Random(seed)
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    allowed = 0
    for i in range(n):
        step = 1 + (i * 300) // n
        op = random_op(rng, st, step=step, dup_rate=0.03, rich=True)
        ok, code, _ = tally.compare(check, conn, st, op, step)
        if ok:
            status, why = sqlops.apply_sql(conn, op, step)
            assert status in ("committed", "refused"), (op, why)
            st.apply(op, step)
            allowed += 1
        elif rng.random() < 0.5:
            tally.compare(check, conn, st, rng.choice(mutants(rng, op, st, 3)), step)
    return allowed


def fork(st, conn):
    c = schema.connect()
    conn.backup(c)
    return copy.deepcopy(st), c


def boundaries(check, tally, st, conn, step):
    """Every edge of every rule, on a snapshot: a balance landing on the limit, one cent under, one cent over; an order of exactly the units a batch holds, one
    more, one fewer; a batch one step before its expiry, at it, one after; a limit equal to the balance, below it; a credit note equal to the total, one off."""
    n = [0]

    def rid():
        n[0] += 1
        return "Q%d_%05d" % (step, n[0])

    for aid, a in sorted(st.accounts.items()):
        for lim in (a["balance"] - 1, a["balance"], a["balance"] + 1):
            tally.compare(check, conn, st, dict(op="set_credit_limit", request_id=rid(), account_id=aid, limit_cents=lim), step)
        if a["status"] != "ACTIVE":
            continue
        for sku in stream.SKUS:
            for qty in (1, 2, 3):
                bid = st.allocation(sku, qty, step)[0]
                if bid is None:
                    continue
                total = qty * st.batches[bid]["price"]
                for delta in (0, -1, 1):          # the limit is set so that the order lands exactly on it, one cent over it, one cent under it
                    st2, c2 = fork(st, conn)
                    lim = dict(op="set_credit_limit", request_id=rid(), account_id=aid, limit_cents=a["balance"] + total + delta)
                    assert gate.check(c2, lim, step)[0] and sqlops.apply_sql(c2, lim, step)[0] == "committed"
                    st2.apply(lim, step)
                    tally.compare(check, c2, st2, dict(op="place_order", request_id=rid(), order_id="O9%03d" % n[0], account_id=aid, sku=sku, batch_id=bid,
                                                         qty=qty, total_cents=total), step)
    rich = max(sorted(st.accounts), key=lambda k: (st.accounts[k]["status"] == "ACTIVE", k))
    st3, c3 = fork(st, conn)
    big = dict(op="set_credit_limit", request_id=rid(), account_id=rich, limit_cents=10 ** 9)
    sqlops.apply_sql(c3, big, step)
    st3.apply(big, step)
    for bid, b in sorted(st3.batches.items()):
        for qty in (b["qty"] - 1, b["qty"], b["qty"] + 1):
            if qty > 0:
                tally.compare(check, c3, st3, dict(op="place_order", request_id=rid(), order_id="O8%03d" % n[0], account_id=rich, sku=b["sku"], batch_id=bid,
                                                     qty=qty, total_cents=qty * b["price"]), step)
        for at in (b["expiry"] - 1, b["expiry"], b["expiry"] + 1):
            if at > 0:
                tally.compare(check, c3, st3, dict(op="restock", request_id=rid(), batch_id=bid, qty=5), at)
                tally.compare(check, c3, st3, dict(op="place_order", request_id=rid(), order_id="O7%03d" % n[0], account_id=rich, sku=b["sku"], batch_id=bid,
                                                     qty=1, total_cents=b["price"]), at)
    for at in (step - 1, step, step + 1):
        tally.compare(check, c3, st3, dict(op="new_batch", request_id=rid(), batch_id="B900", sku="S1", qty=5, expiry_step=at, unit_price_cents=100), step)
    for oid, o in sorted(st3.orders.items()):
        for credit in (o["total"] - 1, o["total"], o["total"] + 1):
            tally.compare(check, c3, st3, dict(op="return_order", request_id=rid(), order_id=oid, credit_cents=credit), step)


def walk_boundaries(check, tally, snapshots=(40, 90, 150, 210, 270)):
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        if item["step"] in snapshots:
            boundaries(check, tally, st, conn, item["step"])
        sqlops.apply_sql(conn, item["op"], item["step"])
        st.apply(item["op"], item["step"])


def test_the_gate_and_the_oracle_agree_on_the_stream_and_its_mutations():
    t = Tally()
    walk_stream(gate.check, t)
    assert t.n > 9000, t.n
    assert not t.disagree, t.disagree[:3]
    assert {c for _, c in t.pairs} == CODES, sorted({c for _, c in t.pairs})
    for code in CODES:
        assert sum(n for (_, c), n in t.pairs.items() if c == code) >= 60, (code, t.pairs)


def test_the_gate_and_the_oracle_agree_on_a_random_walk_through_the_state_space():
    t = Tally()
    allowed = walk_random(gate.check, t)
    assert not t.disagree, t.disagree[:3]
    assert allowed > 800, allowed
    assert {c for _, c in t.pairs} == CODES, sorted({c for _, c in t.pairs})
    for kind in ops.OPS:
        if kind == "refuse":
            continue
        assert t.pairs[(kind, "")] >= 30, (kind, "allowed", t.pairs[(kind, "")])
        assert sum(n for (k, c), n in t.pairs.items() if k == kind and c) >= 30, (kind, "refused")
    # which rule each operation can break, as the oracle says it: every cell that exists is also reached
    seen = {(k, c) for (k, c), n in t.pairs.items() if n}
    for kind, code in (("place_order", "I1"), ("place_order", "I2"), ("place_order", "I3"), ("return_order", "I4"), ("return_order", "I5"),
                       ("recall_batch", "I4"), ("restock", "I2"), ("new_batch", "I2"), ("set_credit_limit", "I3"), ("ship_order", "I4"), ("cancel_order", "I4")):
        assert (kind, code) in seen, (kind, code)
    assert any(c == "I6" for _, c in seen)


def test_the_gate_and_the_oracle_agree_at_every_edge_of_every_rule():
    t = Tally()
    walk_boundaries(gate.check, t)
    assert t.n > 2500, t.n
    assert not t.disagree, t.disagree[:3]
    # both sides of each edge were reached: an order that lands on the limit is allowed, one cent over is not; the same for stock, expiry, limit, credit note
    assert t.pairs[("place_order", "")] > 100 and t.pairs[("place_order", "I3")] > 100 and t.pairs[("place_order", "I1")] > 20
    assert t.pairs[("restock", "")] > 20 and t.pairs[("restock", "I2")] > 20 and t.pairs[("new_batch", "I2")] >= 5 and t.pairs[("new_batch", "")] >= 5
    assert t.pairs[("set_credit_limit", "")] > 20 and t.pairs[("set_credit_limit", "I3")] > 20
    assert t.pairs[("return_order", "")] > 20 and t.pairs[("return_order", "I5")] > 20


def test_the_harness_notices_a_gate_that_is_wrong():
    """Three planted bugs, each in one rule; the differential walk must report disagreements for each."""
    def patched(name, fn):
        def check(conn, op, step):
            if op.get("op") == name and not ops.form_error(op) and conn.execute("SELECT 1 FROM requests WHERE request_id = ?", (op["request_id"],)).fetchone() is None:
                return fn(conn, op, step)
            return gate.check(conn, op, step)
        return check

    def expiry_off_by_one(conn, op, step):                 # a batch is live at its expiry step too
        ok, code, why = gate._CHECKS["restock"](conn, op, step)
        if not ok and code == "I2":
            b = conn.execute("SELECT expiry_step, recalled FROM batches WHERE batch_id = ?", (op["batch_id"],)).fetchone()
            if b and b[0] == step and not b[1]:
                return True, "", ""
        return ok, code, why

    def credit_limit_exclusive(conn, op, step):            # a balance may reach the limit only if it stays below it
        ok, code, why = gate._CHECKS["place_order"](conn, op, step)
        if ok:
            a = conn.execute("SELECT credit_limit_cents, balance_cents FROM accounts WHERE account_id = ?", (op["account_id"],)).fetchone()
            if a[1] + op["total_cents"] == a[0]:
                return False, "I3", "credit limit"
        return ok, code, why

    def any_live_batch_will_do(conn, op, step):            # allocation: not only the earliest-expiring batch
        ok, code, why = gate._CHECKS["place_order"](conn, op, step)
        if not ok and code == "I2" and why.startswith("not the earliest"):
            return True, "", ""
        return ok, code, why

    for name, bug in (("restock", expiry_off_by_one), ("place_order", credit_limit_exclusive), ("place_order", any_live_batch_will_do)):
        t = Tally()
        walk_stream(patched(name, bug), t, seed=3)
        walk_random(patched(name, bug), t, seed=11, n=2500)
        walk_boundaries(patched(name, bug), t, snapshots=(90, 210))
        assert t.disagree, bug.__name__


def test_the_gate_only_reads_and_does_not_import_the_oracle():
    tree = ast.parse(open(os.path.join(PYTHON, "axi", "trilemma", "gate.py")).read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add((node.module or "", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Import):
            imported.update((a.name, ()) for a in node.names)
    assert imported == {("ops", ("STATUSES", "form_error"))}, imported
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    rng = random.Random(5)
    for i in range(1500):
        step = 1 + i % 300
        op = random_op(rng, st, step=step)
        before = schema.state_hash(conn)
        verdict = gate.check(conn, op, step)
        assert schema.state_hash(conn) == before and not conn.in_transaction
        if verdict[0] == st.check(op, step)[0] == True:                # noqa: E712
            assert sqlops.apply_sql(conn, op, step)[0] in ("committed", "refused")      # whatever the gate allows, SQLite commits
            st.apply(op, step)


def test_a_state_the_oracle_reaches_breaks_no_rule():
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    assert gate.state_violations(conn) == {}
    for item in S["items"]:
        sqlops.apply_sql(conn, item["op"], item["step"])
        assert gate.state_violations(conn) == {}, item["step"]
    rng = random.Random(9)
    conn = schema.connect(S["seed_rows"])
    st = State(S["seed_rows"])
    for i in range(3000):
        step = 1 + (i * 300) // 3000
        op = random_op(rng, st, step=step, dup_rate=0.03, rich=True)
        if st.check(op, step)[0]:
            sqlops.apply_sql(conn, op, step)
            st.apply(op, step)
            assert gate.state_violations(conn) == {}, (i, op)


def test_what_a_state_alone_can_show_of_the_bad_requests():
    """Each bad request is applied as written (`naive_op`) to a copy of the database at its step. `state_violations` sees the damage of some kinds in the rows
    alone (an order past its batch's expiry, a price that is not the batch's, a balance over its limit, a ship of an order already cancelled or returned); the damage of
    the others is a history (a recalled batch, a HOLD, a cancel of a shipped order, a return of an open one, stock added to a dead batch, a request seen twice) that the rows no longer show, and only `check` on the operation, before it commits, names. Written down
    exactly: this is why the benchmark measures rules broken with both."""
    seen, blind = {}, collections.Counter()
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        if not item["valid"]:
            ok, code, _ = gate.check(conn, item["naive_op"], item["step"])
            assert not ok and code == item["code"], (item["step"], code)
            copy = schema.connect()
            conn.backup(copy)
            status, _ = sqlops.apply_sql(copy, item["naive_op"], item["step"])
            if status == "committed":
                found = gate.state_violations(copy)
                if found:
                    seen.setdefault(item["kind"], set()).update(found)
                else:
                    blind[item["kind"]] += 1
        sqlops.apply_sql(conn, item["op"], item["step"])
    assert sorted(seen) == ["credit", "expired", "limit_below_balance", "price", "ship_cancelled"], seen
    assert seen["price"] == {"I2"} and seen["expired"] == {"I2"} and seen["credit"] == {"I3"} and seen["limit_below_balance"] == {"I3"}, seen
    assert seen["ship_cancelled"] == {"I4", "I5"}, seen
    assert sorted(blind) == ["cancel_shipped", "hold", "recalled", "restock_dead", "return_open"], blind


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
