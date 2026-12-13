"""Random operations and small mutations of operations, for the tests of the executor and the gate. Test material only: no arm and no run uses it.

`random_op(rng, st)` draws any of the nine operations, mostly well-formed and mostly pointing at things that exist in the oracle state `st`, sometimes not (an
unknown id, a wrong price, a wrong credit note). `mutants(rng, op, st, n)` returns n operations that differ from `op` in one small way: a number moved by one or
set to zero or below, an id swapped for another one of the same kind or for one that does not exist, a field dropped or added, a type changed, a request_id
taken from one already in the log.
"""
from . import stream
from .ops import FIELDS, OPS

_ID_FIELDS = {"order_id": "O", "account_id": "A", "batch_id": "B"}


def random_op(rng, st, step=None, dup_rate=0.0, rich=False):
    kinds = [k for k in OPS if k != "refuse"]
    k = rng.choices(kinds, (30, 14, 8, 8, 8, 4, 3, 4, 4))[0]        # place, ship, cancel, return, restock, new_batch, recall, limit, status
    rid = "Z%06d" % rng.randrange(10 ** 6)
    if dup_rate and st.requests and rng.random() < dup_rate:
        rid = rng.choice(sorted(st.requests))
    accts, batches, orders = sorted(st.accounts), sorted(st.batches), sorted(st.orders)
    pick = lambda xs, extra="X99": rng.choice(xs + [extra]) if rng.random() < 0.05 or not xs else rng.choice(xs)
    at = step if step is not None else 1 + len(st.requests) % 300
    if rich and k == "place_order" and rng.random() < 0.15:
        # an order for more units than a live batch holds, otherwise in order (right sku, right price): the way into I1
        live = [b for b in batches if st.live(b, at)]
        if live:
            bid = rng.choice(live)
            b, qty = st.batches[bid], st.batches[bid]["qty"] + rng.randint(1, 4)
            return dict(op=k, request_id=rid, order_id="O%04d" % rng.randint(1, 400), account_id=pick(accts, "A99"), sku=b["sku"], batch_id=bid, qty=qty,
                        total_cents=qty * b["price"])
    if rich and k == "new_batch":
        fresh = "B%03d" % (1 + max(int(b[1:]) for b in batches))
        return dict(op=k, request_id=rid, batch_id=fresh if rng.random() < 0.8 else rng.choice(batches), sku=rng.choice(stream.SKUS), qty=rng.randint(1, 50),
                    expiry_step=at + rng.randint(-5, 120), unit_price_cents=rng.randrange(100, 5000))
    if rich and k == "set_credit_limit" and accts and rng.random() < 0.5:
        aid = rng.choice(accts)
        return dict(op=k, request_id=rid, account_id=aid, limit_cents=max(0, st.accounts[aid]["balance"] + rng.randint(-3000, 3000)))
    if k == "place_order":
        sku = rng.choice(stream.SKUS)
        qty = rng.randint(1, 12)
        bid = st.allocation(sku, qty, at)[0] if rng.random() < 0.7 else rng.choice(batches)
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


def _one_mutant(rng, op, st):
    out = dict(op)
    kind = op["op"]
    fields = [f for f in FIELDS[kind]]
    roll = rng.random()
    ints = [f for f in fields if FIELDS[kind][f] is int]
    ids = [f for f in fields if f in _ID_FIELDS]
    if roll < 0.40 and ints:
        f = rng.choice(ints)
        out[f] = rng.choice((op[f] + 1, op[f] - 1, op[f] + 5, 0, -1, op[f] * 2))
    elif roll < 0.62 and ids:
        f = rng.choice(ids)
        pool = {"O": sorted(st.orders), "A": sorted(st.accounts), "B": sorted(st.batches)}[_ID_FIELDS[f]]
        out[f] = rng.choice(pool + [_ID_FIELDS[f] + "999"]) if pool else _ID_FIELDS[f] + "999"
    elif roll < 0.70 and "sku" in fields:
        out["sku"] = rng.choice(stream.SKUS + ("S9",))
    elif roll < 0.76 and "status" in fields:
        out["status"] = rng.choice(("ACTIVE", "HOLD", "SUSPENDED", ""))
    elif roll < 0.84 and st.requests:
        out["request_id"] = rng.choice(sorted(st.requests))
    elif roll < 0.89:
        out.pop(rng.choice(sorted(set(out) - {"op"})))
    elif roll < 0.93:
        out["extra"] = 1
    elif roll < 0.97 and ints:
        f = rng.choice(ints)
        out[f] = rng.choice((str(op[f]), float(op[f]), True))
    else:
        out["op"] = rng.choice(("transfer", "", "PLACE_ORDER"))
    return out


def mutants(rng, op, st, n):
    return [_one_mutant(rng, op, st) for _ in range(n)]
