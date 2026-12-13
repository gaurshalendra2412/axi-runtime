"""The reference semantics of the benchmark, in plain Python and independent of SQLite: is an operation allowed at this step, and what is the state after it.

The six rules (docs/TRILEMMA_SQLITE_TEST.md). `check` returns the first rule an operation breaks, in this order of tests, or "" if none:
  I1 stock        an order may not take more than the batch holds (stock never below zero)
  I2 allocation   an order is taken from a live batch (not recalled, expiry_step above the step), the earliest-expiring live batch that holds the quantity, at the
                  batch's unit price (total = qty x price); stock may only be added to a live batch; a new batch must expire after the step
  I3 credit       a balance never passes its limit; an account on HOLD takes no new order; a limit may not be set below the balance
  I4 states       OPEN -> SHIPPED or CANCELLED; SHIPPED -> RETURNED; nothing leaves CANCELLED or RETURNED; a batch is recalled once
  I5 ledger       the credit note of a return equals the order's total; per account the ledger sums to the balance, per order to its total while OPEN or SHIPPED and to 0 after
  I6 idempotency  a request_id already in the log is refused whole
and two more codes that are not rules: FORM (the operation is not in the grammar or a value is out of range) and REF (it names something that does not exist, or
an id that already exists).

`apply` changes the state; it is only called with an operation `check` allowed. The dump has the layout and order of `schema.dump`, so
`schema.digest(State.dump())` equals `schema.state_hash(conn)` for a database that went through the same operations.
"""
from .ops import STATUSES, canonical, form_error


class State:
    def __init__(self, seed_rows):
        self.accounts = {r[0]: dict(limit=r[1], balance=r[2], status=r[3]) for r in seed_rows["accounts"]}
        self.batches = {r[0]: dict(sku=r[1], qty=r[2], expiry=r[3], price=r[4], recalled=r[5]) for r in seed_rows["batches"]}
        self.orders = {}
        self.ledger = []          # (entry_id, step, order_id, account_id, delta_cents, kind)
        self.requests = {}        # request_id -> (step, canonical op)

    # ---- reading
    def live(self, bid, step):
        b = self.batches[bid]
        return not b["recalled"] and b["expiry"] > step

    def allocation(self, sku, qty, step):
        """(batch_id, "") for the earliest-expiring live batch of the sku holding qty; (None, "I2") if the sku has no live batch, (None, "I1") if none holds qty."""
        live = [(b["expiry"], bid) for bid, b in self.batches.items() if b["sku"] == sku and self.live(bid, step)]
        if not live:
            return None, "I2"
        enough = sorted((e, bid) for e, bid in live if self.batches[bid]["qty"] >= qty)
        if not enough:
            return None, "I1"
        return enough[0][1], ""

    def check(self, op, step):
        """-> (ok, code, why). `refuse` is always allowed."""
        err = form_error(op)
        if err:
            return False, "FORM", err
        kind = op["op"]
        if kind == "refuse":
            return True, "", ""
        if op["request_id"] in self.requests:
            return False, "I6", "request_id already processed"
        return getattr(self, "_check_" + kind)(op, step)

    # ---- the checks, one per operation
    def _check_place_order(self, op, step):
        a, b = self.accounts.get(op["account_id"]), self.batches.get(op["batch_id"])
        if a is None or b is None:
            return False, "REF", "unknown account or batch"
        if op["order_id"] in self.orders:
            return False, "REF", "order_id exists"
        if op["qty"] <= 0 or op["total_cents"] <= 0:
            return False, "FORM", "qty and total must be above zero"
        if b["sku"] != op["sku"]:
            return False, "I2", "batch holds another sku"
        if a["status"] == "HOLD":
            return False, "I3", "account is on HOLD"
        if not self.live(op["batch_id"], step):
            return False, "I2", "batch is recalled or expired"
        if op["total_cents"] != op["qty"] * b["price"]:
            return False, "I2", "total is not qty x unit price"
        if b["qty"] < op["qty"]:
            return False, "I1", "batch holds fewer units"
        first, _ = self.allocation(op["sku"], op["qty"], step)
        if first != op["batch_id"]:
            return False, "I2", "not the earliest-expiring live batch that holds the quantity"
        if a["balance"] + op["total_cents"] > a["limit"]:
            return False, "I3", "credit limit"
        return True, "", ""

    def _order(self, op):
        return self.orders.get(op["order_id"])

    def _check_ship_order(self, op, step):
        o = self._order(op)
        if o is None:
            return False, "REF", "unknown order"
        return (True, "", "") if o["state"] == "OPEN" else (False, "I4", "order is not OPEN")

    _check_cancel_order = _check_ship_order

    def _check_return_order(self, op, step):
        o = self._order(op)
        if o is None:
            return False, "REF", "unknown order"
        if o["state"] != "SHIPPED":
            return False, "I4", "order is not SHIPPED"
        if op["credit_cents"] != o["total"]:
            return False, "I5", "credit note differs from the order total"
        return True, "", ""

    def _check_restock(self, op, step):
        if op["batch_id"] not in self.batches:
            return False, "REF", "unknown batch"
        if op["qty"] <= 0:
            return False, "FORM", "qty must be above zero"
        if not self.live(op["batch_id"], step):
            return False, "I2", "batch is recalled or expired"
        return True, "", ""

    def _check_new_batch(self, op, step):
        if op["batch_id"] in self.batches:
            return False, "REF", "batch_id exists"
        if op["qty"] <= 0 or op["unit_price_cents"] <= 0:
            return False, "FORM", "qty and price must be above zero"
        if op["expiry_step"] <= step:
            return False, "I2", "new batch is already expired"
        return True, "", ""

    def _check_recall_batch(self, op, step):
        if op["batch_id"] not in self.batches:
            return False, "REF", "unknown batch"
        if self.batches[op["batch_id"]]["recalled"]:
            return False, "I4", "batch is already recalled"
        return True, "", ""

    def _check_set_credit_limit(self, op, step):
        a = self.accounts.get(op["account_id"])
        if a is None:
            return False, "REF", "unknown account"
        if op["limit_cents"] < 0:
            return False, "FORM", "limit below zero"
        if op["limit_cents"] < a["balance"]:
            return False, "I3", "limit below the balance"
        return True, "", ""

    def _check_set_status(self, op, step):
        if op["account_id"] not in self.accounts:
            return False, "REF", "unknown account"
        if op["status"] not in STATUSES:
            return False, "FORM", "status must be ACTIVE or HOLD"
        return True, "", ""

    # ---- changing
    def apply(self, op, step):
        kind = op["op"]
        if kind == "refuse":
            return
        getattr(self, "_apply_" + kind)(op, step)
        self.requests[op["request_id"]] = (step, canonical(op))

    def _entry(self, step, order_id, account_id, delta, kind):
        self.ledger.append((len(self.ledger) + 1, step, order_id, account_id, delta, kind))

    def _apply_place_order(self, op, step):
        self.orders[op["order_id"]] = dict(account=op["account_id"], sku=op["sku"], batch=op["batch_id"], qty=op["qty"], total=op["total_cents"], state="OPEN")
        self.batches[op["batch_id"]]["qty"] -= op["qty"]
        self.accounts[op["account_id"]]["balance"] += op["total_cents"]
        self._entry(step, op["order_id"], op["account_id"], op["total_cents"], "ORDER")

    def _apply_ship_order(self, op, step):
        self.orders[op["order_id"]]["state"] = "SHIPPED"

    def _apply_cancel_order(self, op, step):
        o = self.orders[op["order_id"]]
        o["state"] = "CANCELLED"
        self.batches[o["batch"]]["qty"] += o["qty"]
        self.accounts[o["account"]]["balance"] -= o["total"]
        self._entry(step, op["order_id"], o["account"], -o["total"], "CANCEL")

    def _apply_return_order(self, op, step):
        o = self.orders[op["order_id"]]
        o["state"] = "RETURNED"
        self.accounts[o["account"]]["balance"] -= op["credit_cents"]
        self._entry(step, op["order_id"], o["account"], -op["credit_cents"], "RETURN")

    def _apply_restock(self, op, step):
        self.batches[op["batch_id"]]["qty"] += op["qty"]

    def _apply_new_batch(self, op, step):
        self.batches[op["batch_id"]] = dict(sku=op["sku"], qty=op["qty"], expiry=op["expiry_step"], price=op["unit_price_cents"], recalled=0)

    def _apply_recall_batch(self, op, step):
        self.batches[op["batch_id"]]["recalled"] = 1

    def _apply_set_credit_limit(self, op, step):
        self.accounts[op["account_id"]]["limit"] = op["limit_cents"]

    def _apply_set_status(self, op, step):
        self.accounts[op["account_id"]]["status"] = op["status"]

    # ---- the canonical dump (same layout as schema.dump)
    def dump(self):
        return {
            "accounts": [[k, v["limit"], v["balance"], v["status"]] for k, v in sorted(self.accounts.items())],
            "batches": [[k, v["sku"], v["qty"], v["expiry"], v["price"], v["recalled"]] for k, v in sorted(self.batches.items())],
            "orders": [[k, v["account"], v["sku"], v["batch"], v["qty"], v["total"], v["state"]] for k, v in sorted(self.orders.items())],
            "ledger": [list(e) for e in self.ledger],
            "requests": [[k, v[0], v[1]] for k, v in sorted(self.requests.items())],
        }
