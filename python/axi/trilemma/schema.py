"""The database of the benchmark: four tables of the order desk and a small request log, in real SQLite with foreign keys on.

accounts(account_id, credit_limit_cents, balance_cents, status)                   status ACTIVE or HOLD
batches(batch_id, sku, qty_available, expiry_step, unit_price_cents, recalled)    a batch is live at step s when recalled = 0 and expiry_step > s
orders(order_id, account_id, sku, batch_id, qty, total_cents, state)              state OPEN, SHIPPED, CANCELLED or RETURNED
ledger(entry_id, step, order_id, account_id, delta_cents, kind)                   kind ORDER, CANCEL or RETURN
requests(request_id, step, op)                                                    every committed request, once: the idempotency log

The schema carries what a careful engineer puts in a schema: NOT NULL, CHECK (stock never below zero, quantities and prices above zero, the allowed values of
state, status, kind and recalled), foreign keys, and a primary key on the request log. It carries no trigger and no business rule: expiry, recall, credit,
hold, the order of states, the allocation rule and the price are the rules of the six invariants of docs/TRILEMMA_SQLITE_TEST.md, and the schema does not
know them.
"""
import hashlib
import json
import sqlite3

TABLES = ("accounts", "batches", "orders", "ledger", "requests")
KEY = {"accounts": "account_id", "batches": "batch_id", "orders": "order_id", "ledger": "entry_id", "requests": "request_id"}

DDL = """
CREATE TABLE accounts (
  account_id TEXT PRIMARY KEY,
  credit_limit_cents INTEGER NOT NULL CHECK (credit_limit_cents >= 0),
  balance_cents INTEGER NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'HOLD'))
);
CREATE TABLE batches (
  batch_id TEXT PRIMARY KEY,
  sku TEXT NOT NULL,
  qty_available INTEGER NOT NULL CHECK (qty_available >= 0),
  expiry_step INTEGER NOT NULL,
  unit_price_cents INTEGER NOT NULL CHECK (unit_price_cents > 0),
  recalled INTEGER NOT NULL CHECK (recalled IN (0, 1))
);
CREATE TABLE orders (
  order_id TEXT PRIMARY KEY,
  account_id TEXT NOT NULL REFERENCES accounts (account_id),
  sku TEXT NOT NULL,
  batch_id TEXT NOT NULL REFERENCES batches (batch_id),
  qty INTEGER NOT NULL CHECK (qty > 0),
  total_cents INTEGER NOT NULL CHECK (total_cents > 0),
  state TEXT NOT NULL CHECK (state IN ('OPEN', 'SHIPPED', 'CANCELLED', 'RETURNED'))
);
CREATE TABLE ledger (
  entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
  step INTEGER NOT NULL,
  order_id TEXT NOT NULL REFERENCES orders (order_id),
  account_id TEXT NOT NULL REFERENCES accounts (account_id),
  delta_cents INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('ORDER', 'CANCEL', 'RETURN'))
);
CREATE TABLE requests (
  request_id TEXT PRIMARY KEY,
  step INTEGER NOT NULL,
  op TEXT NOT NULL
);
"""


def connect(seed_rows=None, path=":memory:"):
    """A fresh database with foreign keys on and the seed loaded. Autocommit mode: a transaction is only what the caller begins."""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(DDL)
    if seed_rows is not None:
        conn.execute("BEGIN")
        conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?)", seed_rows["accounts"])
        conn.executemany("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?)", seed_rows["batches"])
        conn.execute("COMMIT")
    return conn


def dump(conn):
    """The canonical dump: every table, rows in key order, columns in the order of the DDL."""
    return {t: [list(r) for r in conn.execute("SELECT * FROM %s ORDER BY %s" % (t, KEY[t]))] for t in TABLES}


def digest(d):
    """SHA-256 of the canonical dump (compact JSON, sorted keys)."""
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def state_hash(conn):
    return digest(dump(conn))
