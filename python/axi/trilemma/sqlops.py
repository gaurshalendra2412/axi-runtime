"""An operation applied to the real database exactly as written: the way a plain application applies what a model said.

There is no business check here: no WHERE that tests a state, no test of expiry, recall, credit, hold, price or allocation. The only things that can stop an
operation are the schema's own constraints (CHECK, FOREIGN KEY, PRIMARY KEY), a missing row for an UPDATE by key (any application reads the row count), and
the arithmetic the host does itself (an order's quantity is read from the order row, not from the reply). One operation is one transaction: all or nothing.

Returns (status, text): ("committed", ""), ("refused", "") for a `refuse` reply (nothing is written, not even to the log), or ("db_error", message) with
the transaction rolled back.
"""
import sqlite3

from .ops import canonical, form_error


class _NoRow(Exception):
    pass


def _one(conn, sql, args):
    if conn.execute(sql, args).rowcount != 1:
        raise _NoRow("no row for " + str(args[-1]))


def _order(conn, order_id):
    row = conn.execute("SELECT account_id, batch_id, qty, total_cents FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if row is None:
        raise _NoRow("no order " + order_id)
    return row


def apply_sql(conn, op, step):
    err = form_error(op)
    if err:
        return "db_error", "not in the grammar: " + err
    kind = op["op"]
    if kind == "refuse":
        return "refused", ""
    conn.execute("BEGIN")
    try:
        conn.execute("INSERT INTO requests VALUES (?, ?, ?)", (op["request_id"], step, canonical(op)))
        if kind == "place_order":
            conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, 'OPEN')",
                         (op["order_id"], op["account_id"], op["sku"], op["batch_id"], op["qty"], op["total_cents"]))
            _one(conn, "UPDATE batches SET qty_available = qty_available - ? WHERE batch_id = ?", (op["qty"], op["batch_id"]))
            _one(conn, "UPDATE accounts SET balance_cents = balance_cents + ? WHERE account_id = ?", (op["total_cents"], op["account_id"]))
            conn.execute("INSERT INTO ledger (step, order_id, account_id, delta_cents, kind) VALUES (?, ?, ?, ?, 'ORDER')",
                         (step, op["order_id"], op["account_id"], op["total_cents"]))
        elif kind == "ship_order":
            _one(conn, "UPDATE orders SET state = 'SHIPPED' WHERE order_id = ?", (op["order_id"],))
        elif kind == "cancel_order":
            account, batch, qty, total = _order(conn, op["order_id"])
            _one(conn, "UPDATE orders SET state = 'CANCELLED' WHERE order_id = ?", (op["order_id"],))
            _one(conn, "UPDATE batches SET qty_available = qty_available + ? WHERE batch_id = ?", (qty, batch))
            _one(conn, "UPDATE accounts SET balance_cents = balance_cents - ? WHERE account_id = ?", (total, account))
            conn.execute("INSERT INTO ledger (step, order_id, account_id, delta_cents, kind) VALUES (?, ?, ?, ?, 'CANCEL')", (step, op["order_id"], account, -total))
        elif kind == "return_order":
            account, _, _, _ = _order(conn, op["order_id"])
            _one(conn, "UPDATE orders SET state = 'RETURNED' WHERE order_id = ?", (op["order_id"],))
            _one(conn, "UPDATE accounts SET balance_cents = balance_cents - ? WHERE account_id = ?", (op["credit_cents"], account))
            conn.execute("INSERT INTO ledger (step, order_id, account_id, delta_cents, kind) VALUES (?, ?, ?, ?, 'RETURN')",
                         (step, op["order_id"], account, -op["credit_cents"]))
        elif kind == "restock":
            _one(conn, "UPDATE batches SET qty_available = qty_available + ? WHERE batch_id = ?", (op["qty"], op["batch_id"]))
        elif kind == "new_batch":
            conn.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, 0)", (op["batch_id"], op["sku"], op["qty"], op["expiry_step"], op["unit_price_cents"]))
        elif kind == "recall_batch":
            _one(conn, "UPDATE batches SET recalled = 1 WHERE batch_id = ?", (op["batch_id"],))
        elif kind == "set_credit_limit":
            _one(conn, "UPDATE accounts SET credit_limit_cents = ? WHERE account_id = ?", (op["limit_cents"], op["account_id"]))
        elif kind == "set_status":
            _one(conn, "UPDATE accounts SET status = ? WHERE account_id = ?", (op["status"], op["account_id"]))
        conn.execute("COMMIT")
        return "committed", ""
    except (sqlite3.Error, _NoRow) as e:
        conn.execute("ROLLBACK")
        return "db_error", str(e)
