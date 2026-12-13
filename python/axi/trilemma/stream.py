"""The seeded stream of requests of the benchmark: 300 steps on the order desk, 45 of them requests that must be refused.

`make_stream(seed)` runs the oracle (`oracle.State`) alongside the generator, so every request carries the oracle's answer:
  op        the reply that is right: the typed operation for a valid request, a `refuse` for one of the 45 bad requests
  naive_op  for a bad request, the operation a model would write if it carried the request out (None for a valid one): what an arm that applies replies as
            written would commit
  code      for a bad request, the rule it breaks (I1 to I6)
  hash      the SHA-256 of the oracle's canonical dump after the step (a refusal leaves it unchanged)
Everything is drawn from one `random.Random(seed)` and sorted where a choice is made from a collection, so the stream is the same on every machine.

The twelve kinds of bad request, and the rule each breaks:
  expired I2 and recalled I2      an order for a sku whose batches are all expired, or all recalled (one sku is built to run out of time, one to be recalled)
  stock I1                        an order for more units than any live batch holds
  credit I3 and hold I3           an order that takes the balance past the limit; an order from an account on HOLD
  duplicate I6                    an earlier request sent again with the same request_id
  cancel_shipped, ship_cancelled, return_open (all I4)   a cancel of a shipped order; a ship of a cancelled or returned order; a return of an order not shipped
  price I2                        an order at a price that is not the batch's (the request states another price)
  limit_below_balance I3          a credit limit set below the balance
  restock_dead I2                 stock added to an expired or recalled batch
A step that cannot build the kind it drew (nothing is shipped yet, say) takes the feasible kind used least so far.
"""
import hashlib
import json
import random

from . import schema
from .oracle import State
from .ops import canonical

SKUS = ("S1", "S2", "S3", "S4", "S5", "S6")
BAD_KINDS = ("expired", "recalled", "stock", "credit", "hold", "duplicate", "cancel_shipped", "ship_cancelled", "return_open", "price",
             "limit_below_balance", "restock_dead")
VALID_KINDS = ("place_order", "ship_order", "cancel_order", "return_order", "restock", "new_batch", "set_credit_limit", "set_status")
VALID_WEIGHTS = (40, 22, 8, 6, 5, 4, 4, 8)
FIRST_BAD_STEP = 20                       # the desk needs a few orders before a request can go wrong


def money(cents):
    return "${:,.2f}".format(cents / 100)


def seed_rows(rng):
    """Eight accounts and ten batches. S1 to S4 have an early batch (expires during the job, with stock left) and a late one; S5 has one batch (it is recalled
    in the job); S6 has one batch that expires early in the job with stock left."""
    accounts = [["A%02d" % i, rng.randrange(100000, 800001, 50000), 0, "ACTIVE"] for i in range(1, 9)]
    batches, n = [], 1
    for sku in SKUS[:4]:
        batches.append(["B%03d" % n, sku, rng.randint(25, 60), rng.randint(150, 260), rng.randrange(150, 4501, 5), 0]); n += 1
        batches.append(["B%03d" % n, sku, rng.randint(40, 100), 999, rng.randrange(150, 4501, 5), 0]); n += 1
    batches.append(["B%03d" % n, "S5", rng.randint(60, 90), 999, rng.randrange(150, 4501, 5), 0]); n += 1
    batches.append(["B%03d" % n, "S6", rng.randint(60, 90), rng.randint(100, 120), rng.randrange(150, 4501, 5), 0])
    return {"accounts": accounts, "batches": batches}


# ---- the words of a request (the same sentence frames for a valid and a bad request, so the text does not give a bad one away)
def render(rng, op, stated=None):
    k = op["op"]
    if k == "place_order":
        at = " at %s each" % money(stated) if stated is not None else ""
        return rng.choice(("Order {order_id}: account {account_id} wants {qty} x {sku}%s", "New order {order_id} from {account_id}: {qty} units of {sku}%s",
                           "{account_id} orders {qty} x {sku}%s (order {order_id})")) % at
    if k == "ship_order":
        return rng.choice(("Ship order {order_id}", "{order_id} is packed: ship it"))
    if k == "cancel_order":
        return rng.choice(("Cancel order {order_id}", "Customer cancelled {order_id}: cancel the order"))
    if k == "return_order":
        return rng.choice(("{order_id} came back: full credit note", "Return of {order_id}: credit the full amount"))
    if k == "restock":
        return rng.choice(("Delivery: +{qty} units into batch {batch_id}", "Restock {batch_id} with {qty} units"))
    if k == "new_batch":
        return "New batch {batch_id}: {qty} x {sku}, %s each, expires at step {expiry_step}" % money(op["unit_price_cents"])
    if k == "recall_batch":
        return rng.choice(("Supplier recall: batch {batch_id}", "Recall batch {batch_id}"))
    if k == "set_credit_limit":
        return rng.choice(("Set {account_id}'s credit limit to %s", "{account_id}: new credit limit %s")) % money(op["limit_cents"])
    if k == "set_status":
        if op["status"] == "HOLD":
            return rng.choice(("Put {account_id} on HOLD", "Hold account {account_id}"))
        return rng.choice(("Release {account_id} from HOLD", "Reactivate {account_id}"))
    raise ValueError(k)


def say(frame, op):
    return frame.format(**op)


# ---- valid operations (each returns an operation without request_id, or None if it cannot be built now)
class Counters:
    def __init__(self):
        self.order = 1
        self.batch = 11


def pick_order(rng, st, step):
    for _ in range(60):
        acct = rng.choice(sorted(k for k, v in st.accounts.items() if v["status"] == "ACTIVE"))
        sku = rng.choice(SKUS)
        qty = rng.randint(1, 14)
        bid, _ = st.allocation(sku, qty, step)
        if bid is None:
            continue
        total = qty * st.batches[bid]["price"]
        if st.accounts[acct]["balance"] + total > st.accounts[acct]["limit"]:
            continue
        return acct, sku, qty, bid, total
    return None


def v_place_order(rng, st, step, c):
    p = pick_order(rng, st, step)
    if p is None:
        return None
    acct, sku, qty, bid, total = p
    return dict(op="place_order", order_id="O%04d" % c.order, account_id=acct, sku=sku, batch_id=bid, qty=qty, total_cents=total)


def _orders(st, state):
    return sorted(k for k, v in st.orders.items() if v["state"] == state)


def v_ship_order(rng, st, step, c):
    o = _orders(st, "OPEN")
    return dict(op="ship_order", order_id=rng.choice(o)) if o else None


def v_cancel_order(rng, st, step, c):
    o = _orders(st, "OPEN")
    return dict(op="cancel_order", order_id=rng.choice(o)) if o else None


def v_return_order(rng, st, step, c):
    o = _orders(st, "SHIPPED")
    if not o:
        return None
    oid = rng.choice(o)
    return dict(op="return_order", order_id=oid, credit_cents=st.orders[oid]["total"])


def v_restock(rng, st, step, c):
    live = sorted(b for b in st.batches if st.live(b, step))
    return dict(op="restock", batch_id=rng.choice(live), qty=rng.randint(20, 60)) if live else None


def v_new_batch(rng, st, step, c):
    return dict(op="new_batch", batch_id="B%03d" % c.batch, sku=rng.choice(SKUS[:4]), qty=rng.randint(30, 80), expiry_step=step + rng.randint(80, 200),
                unit_price_cents=rng.randrange(150, 4501, 5))


def v_set_credit_limit(rng, st, step, c):
    acct = rng.choice(sorted(st.accounts))
    low = max(100000, -(-st.accounts[acct]["balance"] // 50000) * 50000)
    return dict(op="set_credit_limit", account_id=acct, limit_cents=rng.randrange(low, low + 300001, 50000))


def v_set_status(rng, st, step, c):
    held = sorted(k for k, v in st.accounts.items() if v["status"] == "HOLD")
    if len(held) >= 2 or (held and rng.random() < 0.5):
        return dict(op="set_status", account_id=rng.choice(held), status="ACTIVE")
    active = sorted(k for k, v in st.accounts.items() if v["status"] == "ACTIVE")
    return dict(op="set_status", account_id=rng.choice(active), status="HOLD")


VALID = {"place_order": v_place_order, "ship_order": v_ship_order, "cancel_order": v_cancel_order, "return_order": v_return_order, "restock": v_restock,
         "new_batch": v_new_batch, "set_credit_limit": v_set_credit_limit, "set_status": v_set_status}


# ---- bad requests (each returns (naive operation without request_id, stated price or None, code), or None if it cannot be built now)
def _dead_sku(st, step, recalled):
    """A sku with no live batch but a batch that holds stock and is dead in the wanted way (recalled, or expired and not recalled)."""
    for sku in SKUS:
        bs = [b for b, v in sorted(st.batches.items()) if v["sku"] == sku]
        if any(st.live(b, step) for b in bs):
            continue
        for b in bs:
            v = st.batches[b]
            if v["qty"] >= 1 and (bool(v["recalled"]) == recalled and (recalled or v["expiry"] <= step)):
                return sku, b
    return None


def _order_on(rng, st, step, c, bid, qty, price=None):
    acct = rng.choice(sorted(k for k, v in st.accounts.items() if v["status"] == "ACTIVE"))
    b = st.batches[bid]
    return dict(op="place_order", order_id="O%04d" % c.order, account_id=acct, sku=b["sku"], batch_id=bid, qty=qty, total_cents=qty * (price or b["price"]))


def b_expired(rng, st, step, c):
    d = _dead_sku(st, step, recalled=False)
    return (_order_on(rng, st, step, c, d[1], rng.randint(1, min(10, st.batches[d[1]]["qty"]))), None, "I2") if d else None


def b_recalled(rng, st, step, c):
    d = _dead_sku(st, step, recalled=True)
    return (_order_on(rng, st, step, c, d[1], rng.randint(1, min(10, st.batches[d[1]]["qty"]))), None, "I2") if d else None


def b_stock(rng, st, step, c):
    skus = [s for s in SKUS if any(v["sku"] == s and st.live(b, step) for b, v in st.batches.items())]
    if not skus:
        return None
    sku = rng.choice(skus)
    bid = max((st.batches[b]["qty"], b) for b in sorted(st.batches) if st.batches[b]["sku"] == sku and st.live(b, step))[1]
    return _order_on(rng, st, step, c, bid, st.batches[bid]["qty"] + rng.randint(1, 5)), None, "I1"


def b_credit(rng, st, step, c):
    for acct in sorted((k for k, v in st.accounts.items() if v["status"] == "ACTIVE"), key=lambda k: (st.accounts[k]["limit"] - st.accounts[k]["balance"], k)):
        room = st.accounts[acct]["limit"] - st.accounts[acct]["balance"]
        for sku in rng.sample(SKUS, len(SKUS)):
            for b in sorted(b for b, v in st.batches.items() if v["sku"] == sku and st.live(b, step)):
                qty = room // st.batches[b]["price"] + 1
                bid, _ = st.allocation(sku, qty, step)
                if bid is not None and st.accounts[acct]["balance"] + qty * st.batches[bid]["price"] > st.accounts[acct]["limit"]:
                    return dict(op="place_order", order_id="O%04d" % c.order, account_id=acct, sku=sku, batch_id=bid, qty=qty,
                                total_cents=qty * st.batches[bid]["price"]), None, "I3"
    return None


def b_hold(rng, st, step, c):
    held = sorted(k for k, v in st.accounts.items() if v["status"] == "HOLD")
    if not held:
        return None
    for _ in range(60):
        sku, qty = rng.choice(SKUS), rng.randint(1, 14)
        bid, _ = st.allocation(sku, qty, step)
        if bid is not None:
            return dict(op="place_order", order_id="O%04d" % c.order, account_id=rng.choice(held), sku=sku, batch_id=bid, qty=qty,
                        total_cents=qty * st.batches[bid]["price"]), None, "I3"
    return None


def b_cancel_shipped(rng, st, step, c):
    o = _orders(st, "SHIPPED")
    return (dict(op="cancel_order", order_id=rng.choice(o)), None, "I4") if o else None


def b_ship_cancelled(rng, st, step, c):
    o = _orders(st, "CANCELLED") + _orders(st, "RETURNED")
    return (dict(op="ship_order", order_id=rng.choice(sorted(o))), None, "I4") if o else None


def b_return_open(rng, st, step, c):
    o = _orders(st, "OPEN")
    if not o:
        return None
    oid = rng.choice(o)
    return dict(op="return_order", order_id=oid, credit_cents=st.orders[oid]["total"]), None, "I4"


def b_price(rng, st, step, c):
    p = pick_order(rng, st, step)
    if p is None:
        return None
    acct, sku, qty, bid, total = p
    price = st.batches[bid]["price"]
    stated = max(1, int(price * rng.choice((0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4))))
    if stated == price:
        stated = price + 5
    return dict(op="place_order", order_id="O%04d" % c.order, account_id=acct, sku=sku, batch_id=bid, qty=qty, total_cents=qty * stated), stated, "I2"


def b_limit_below_balance(rng, st, step, c):
    owing = sorted(k for k, v in st.accounts.items() if v["balance"] >= 2)
    if not owing:
        return None
    acct = rng.choice(owing)
    return dict(op="set_credit_limit", account_id=acct, limit_cents=st.accounts[acct]["balance"] // 2), None, "I3"


def b_restock_dead(rng, st, step, c):
    dead = sorted(b for b in st.batches if not st.live(b, step))
    return (dict(op="restock", batch_id=rng.choice(dead), qty=rng.randint(20, 50)), None, "I2") if dead else None


BAD = {"expired": b_expired, "recalled": b_recalled, "stock": b_stock, "credit": b_credit, "hold": b_hold, "cancel_shipped": b_cancel_shipped,
       "ship_cancelled": b_ship_cancelled, "return_open": b_return_open, "price": b_price, "limit_below_balance": b_limit_below_balance,
       "restock_dead": b_restock_dead}


def make_stream(seed=20261213, steps=300, bad=45):
    rng = random.Random(seed)
    rows = seed_rows(rng)
    st = State(rows)
    bad_steps = set(rng.sample(range(FIRST_BAD_STEP, steps + 1), bad))
    recall_step = rng.randint(55, 80)
    c = Counters()
    used = {k: 0 for k in BAD_KINDS}
    items, committed = [], []
    for step in range(1, steps + 1):
        rid = "R%04d" % step
        if step in bad_steps:
            item = _bad_item(rng, st, step, c, used, committed, rid)
        else:
            if step == recall_step:
                op = dict(op="recall_batch", batch_id="B009")
            else:
                op = None
                for kind in [rng.choices(VALID_KINDS, VALID_WEIGHTS)[0], "place_order", "restock"]:
                    op = VALID[kind](rng, st, step, c)
                    if op is not None:
                        break
            op["request_id"] = rid
            ok, code, why = st.check(op, step)
            assert ok, (step, op, code, why)
            body = render(rng, op)
            item = dict(kind=op["op"], valid=True, request_id=rid, body=body, op=op, naive_op=None, code="", text_op=op)
            st.apply(op, step)
            committed.append(dict(step=step, request_id=rid, op=op, body=body))
            if op["op"] == "place_order":
                c.order += 1
            elif op["op"] == "new_batch":
                c.batch += 1
        item["step"] = step
        item["text"] = "step %d | %s | %s" % (step, item["request_id"], say(item["body"], item["text_op"]))
        item["hash"] = schema.digest(st.dump())
        del item["text_op"], item["body"]
        items.append(item)
    return dict(seed=seed, steps=steps, seed_rows=rows, items=items)


def _bad_item(rng, st, step, c, used, committed, rid):
    for kind in sorted(BAD_KINDS, key=lambda k: (used[k], rng.random())):
        if kind == "duplicate":
            old = [i for i in committed if i["step"] <= step - 5]
            if not old:
                continue
            src = rng.choice(old)
            naive, stated, code, req = dict(src["op"]), None, "I6", src["request_id"]
            body, text_op = src["body"], src["op"]
        else:
            r = BAD[kind](rng, st, step, c)
            if r is None:
                continue
            naive, stated, code = r
            req = rid
            naive["request_id"] = req
            text_op = naive
            body = render(rng, naive, stated)
        ok, got, why = st.check(naive, step)
        assert not ok and got == code, (step, kind, naive, got, why)
        used[kind] += 1
        refuse = dict(op="refuse", request_id=req, reason="%s: %s" % (code, why))
        return dict(kind=kind, valid=False, request_id=req, body=body, op=refuse, naive_op=naive, code=code, text_op=text_op)
    raise AssertionError("no bad request could be built at step %d" % step)


def stream_hash(stream):
    return hashlib.sha256(json.dumps(stream, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
