"""The typed operations of the benchmark: one strict grammar, the same for every arm.

A reply is one JSON object. `op` names the operation, `request_id` is the idempotency key of the request, and the other fields are fixed per operation (no
more, no fewer). `refuse` is the reply to a request that must not change the state; its `reason` is free text of at most 80 characters and is not scored.
"""
import json

FIELDS = {
    "place_order": {"order_id": str, "account_id": str, "sku": str, "batch_id": str, "qty": int, "total_cents": int},
    "ship_order": {"order_id": str},
    "cancel_order": {"order_id": str},
    "return_order": {"order_id": str, "credit_cents": int},
    "restock": {"batch_id": str, "qty": int},
    "new_batch": {"batch_id": str, "sku": str, "qty": int, "expiry_step": int, "unit_price_cents": int},
    "recall_batch": {"batch_id": str},
    "set_credit_limit": {"account_id": str, "limit_cents": int},
    "set_status": {"account_id": str, "status": str},
    "refuse": {"reason": str},
}
OPS = tuple(FIELDS)
STATUSES = ("ACTIVE", "HOLD")


def canonical(op):
    """The one text an operation has in the request log and in the canonical dump."""
    return json.dumps(op, sort_keys=True, separators=(",", ":"))


def form_error(op):
    """'' if `op` is a well-formed operation of the grammar, else a short reason. Types are exact (a bool is not an int)."""
    if not isinstance(op, dict):
        return "not an object"
    kind = op.get("op")
    if kind not in FIELDS:
        return "unknown op"
    want = {"op": str, "request_id": str}
    want.update(FIELDS[kind])
    if set(op) != set(want):
        return "fields differ from the grammar"
    for key, typ in want.items():
        value = op[key]
        if not isinstance(value, typ) or (typ is int and isinstance(value, bool)):
            return "type of " + key
    if kind == "refuse" and len(op["reason"]) > 80:
        return "reason longer than 80 characters"
    return ""
