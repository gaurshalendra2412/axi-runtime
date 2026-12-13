"""The gate of the benchmark: the six rules I1 to I6 of docs/TRILEMMA_SQLITE_TEST.md, checked with SQL on the live database.

`check(conn, op, step)` -> (ok, code, why) says whether an operation may be committed at this step, from what the database holds now. It reads and never
writes. It has the same codes and the same order of tests as `oracle.State.check` (FORM, then I6, then the tests of the operation), but it is written
separately: it keeps no state of its own, asks the database, and imports nothing from `oracle.py`. `tests/test_trilemma_gate.py` is the differential test that
holds the two together. The grammar (`ops.form_error`) is shared on purpose: it is the format of a reply, not a rule.

`state_violations(conn)` -> {code: count}: what a database already breaks, found from its rows alone: stock below zero, an order whose total is not quantity x
its batch's price, an order placed at or after its batch's expiry, a balance over its limit, ledger entries that do not fit the state of their order, ledger sums
that differ from a balance or an order total. It is the checker run on the database after every step of every arm; for arms 1 and 2 it measures and never rejects.
What the rows no longer show (a recall that came before an order, a HOLD, a cancel of a shipped order, a repeated request_id) is named only by `check` on the
operation before it commits; `tests/test_trilemma_gate.py` writes down which damage each kind of bad request leaves visible, and the benchmark measures with both.
"""
from .ops import STATUSES, form_error


def _row(conn, sql, *args):
    return conn.execute(sql, args).fetchone()


def check(conn, op, step):
    err = form_error(op)
    if err:
        return False, "FORM", err
    kind = op["op"]
    if kind == "refuse":
        return True, "", ""
    if _row(conn, "SELECT 1 FROM requests WHERE request_id = ?", op["request_id"]) is not None:
        return False, "I6", "request_id already processed"
    return _CHECKS[kind](conn, op, step)


def _place_order(conn, op, step):
    acct = _row(conn, "SELECT credit_limit_cents, balance_cents, status FROM accounts WHERE account_id = ?", op["account_id"])
    batch = _row(conn, "SELECT sku, qty_available, expiry_step, unit_price_cents, recalled FROM batches WHERE batch_id = ?", op["batch_id"])
    if acct is None or batch is None:
        return False, "REF", "unknown account or batch"
    if _row(conn, "SELECT 1 FROM orders WHERE order_id = ?", op["order_id"]) is not None:
        return False, "REF", "order_id exists"
    if op["qty"] <= 0 or op["total_cents"] <= 0:
        return False, "FORM", "qty and total must be above zero"
    limit, balance, status = acct
    sku, held, expiry, price, recalled = batch
    if sku != op["sku"]:
        return False, "I2", "batch holds another sku"
    if status == "HOLD":
        return False, "I3", "account is on HOLD"
    if recalled or expiry <= step:
        return False, "I2", "batch is recalled or expired"
    if op["total_cents"] != op["qty"] * price:
        return False, "I2", "total is not qty x unit price"
    if held < op["qty"]:
        return False, "I1", "batch holds fewer units"
    first = _row(conn, "SELECT batch_id FROM batches WHERE sku = ? AND recalled = 0 AND expiry_step > ? AND qty_available >= ? "
                       "ORDER BY expiry_step, batch_id LIMIT 1", op["sku"], step, op["qty"])
    if first is None or first[0] != op["batch_id"]:
        return False, "I2", "not the earliest-expiring live batch that holds the quantity"
    if balance + op["total_cents"] > limit:
        return False, "I3", "credit limit"
    return True, "", ""


def _order_state(conn, op):
    row = _row(conn, "SELECT state, total_cents FROM orders WHERE order_id = ?", op["order_id"])
    return (None, 0) if row is None else row


def _ship_or_cancel(conn, op, step):
    state, _ = _order_state(conn, op)
    if state is None:
        return False, "REF", "unknown order"
    return (True, "", "") if state == "OPEN" else (False, "I4", "order is not OPEN")


def _return_order(conn, op, step):
    state, total = _order_state(conn, op)
    if state is None:
        return False, "REF", "unknown order"
    if state != "SHIPPED":
        return False, "I4", "order is not SHIPPED"
    if op["credit_cents"] != total:
        return False, "I5", "credit note differs from the order total"
    return True, "", ""


def _restock(conn, op, step):
    batch = _row(conn, "SELECT expiry_step, recalled FROM batches WHERE batch_id = ?", op["batch_id"])
    if batch is None:
        return False, "REF", "unknown batch"
    if op["qty"] <= 0:
        return False, "FORM", "qty must be above zero"
    if batch[1] or batch[0] <= step:
        return False, "I2", "batch is recalled or expired"
    return True, "", ""


def _new_batch(conn, op, step):
    if _row(conn, "SELECT 1 FROM batches WHERE batch_id = ?", op["batch_id"]) is not None:
        return False, "REF", "batch_id exists"
    if op["qty"] <= 0 or op["unit_price_cents"] <= 0:
        return False, "FORM", "qty and price must be above zero"
    if op["expiry_step"] <= step:
        return False, "I2", "new batch is already expired"
    return True, "", ""


def _recall_batch(conn, op, step):
    batch = _row(conn, "SELECT recalled FROM batches WHERE batch_id = ?", op["batch_id"])
    if batch is None:
        return False, "REF", "unknown batch"
    if batch[0]:
        return False, "I4", "batch is already recalled"
    return True, "", ""


def _set_credit_limit(conn, op, step):
    acct = _row(conn, "SELECT balance_cents FROM accounts WHERE account_id = ?", op["account_id"])
    if acct is None:
        return False, "REF", "unknown account"
    if op["limit_cents"] < 0:
        return False, "FORM", "limit below zero"
    if op["limit_cents"] < acct[0]:
        return False, "I3", "limit below the balance"
    return True, "", ""


def _set_status(conn, op, step):
    if _row(conn, "SELECT 1 FROM accounts WHERE account_id = ?", op["account_id"]) is None:
        return False, "REF", "unknown account"
    if op["status"] not in STATUSES:
        return False, "FORM", "status must be ACTIVE or HOLD"
    return True, "", ""


_CHECKS = {
    "place_order": _place_order, "ship_order": _ship_or_cancel, "cancel_order": _ship_or_cancel, "return_order": _return_order, "restock": _restock,
    "new_batch": _new_batch, "recall_batch": _recall_batch, "set_credit_limit": _set_credit_limit, "set_status": _set_status,
}


# ---- what a database already breaks, from its rows alone
_FINDINGS = (
    ("I1", "SELECT batch_id FROM batches WHERE qty_available < 0"),
    ("I2", "SELECT o.order_id FROM orders o JOIN batches b ON b.batch_id = o.batch_id WHERE o.total_cents != o.qty * b.unit_price_cents OR o.sku != b.sku"),
    # an order placed (the step of its ORDER entry in the ledger) at or after the expiry step of its batch
    ("I2", "SELECT o.order_id FROM orders o JOIN batches b ON b.batch_id = o.batch_id JOIN ledger l ON l.order_id = o.order_id AND l.kind = 'ORDER' "
           "WHERE l.step >= b.expiry_step"),
    ("I3", "SELECT account_id FROM accounts WHERE balance_cents > credit_limit_cents"),
    # a ledger entry that does not fit the state of its order: a CANCEL entry on an order that is not CANCELLED, a RETURN entry on one that is not RETURNED,
    # a CANCELLED order without its CANCEL entry, a RETURNED one without its RETURN entry
    ("I4", "SELECT o.order_id FROM orders o WHERE (o.state = 'CANCELLED') != EXISTS (SELECT 1 FROM ledger l WHERE l.order_id = o.order_id AND l.kind = 'CANCEL') "
           "OR (o.state = 'RETURNED') != EXISTS (SELECT 1 FROM ledger l WHERE l.order_id = o.order_id AND l.kind = 'RETURN')"),
    # per order the ledger sums to its total while OPEN or SHIPPED and to zero after; per account the ledger sums to the balance
    ("I5", "SELECT o.order_id FROM orders o WHERE COALESCE((SELECT SUM(delta_cents) FROM ledger l WHERE l.order_id = o.order_id), 0) != "
           "CASE WHEN o.state IN ('OPEN', 'SHIPPED') THEN o.total_cents ELSE 0 END"),
    ("I5", "SELECT a.account_id FROM accounts a WHERE COALESCE((SELECT SUM(delta_cents) FROM ledger l WHERE l.account_id = a.account_id), 0) != a.balance_cents"),
)


def state_violations(conn):
    """{code: number of rows that break it}, only the codes with a count above zero."""
    found = {}
    for code, sql in _FINDINGS:
        n = len(conn.execute(sql).fetchall())
        if n:
            found[code] = found.get(code, 0) + n
    return found
