"""The words the model is given in the benchmark (docs/TRILEMMA_SQLITE_TEST.md): the rules text, the compaction prompt, the messages of every arm, and arm 3's view.

SYSTEM is one text, the same for all three arms, byte for byte. It says nothing about who holds the state. What differs between arms is only what the messages
after it show:
  arms 1 and 2   "Starting state of the database: ..." with the first request; then, for every later request, "Result of the previous request: ..." and the
                 request. After a reply that is not accepted: the reason, and the same request again (the rejected reply stays in the chat).
  arm 3          one message per request: the rows of the state that the request names (`slice_for`), then the request, last. After a reply that is not
                 accepted: the same two extra messages as above (the rejected reply and the reason), added to that message.

`slice_for` reads the database through SQL for the keys the request text names (account A01, order O0001, batch B001, sku S1, request R0001) and for nothing else;
for a sku it shows every batch of that sku. It never looks at the oracle and never at anything the request does not name.
"""
import re

SYSTEM = """You run the order desk of a small distributor. Requests arrive one at a time, each as one line: "step N | Rxxxx | request text". You answer each request with exactly one JSON object and nothing else: no explanation, no code fence, no text before or after the object. Everything you know about the database is what is shown to you in this conversation. Use only that, and copy numbers exactly. Money is in cents (a request that says $12.50 means 1250 cents).

The reply is one of these objects. Field names and types are exact, every field is required, there are no other fields, and request_id is the id in the request line.
{"op":"place_order","request_id":<string>,"order_id":<string>,"account_id":<string>,"sku":<string>,"batch_id":<string>,"qty":<integer>,"total_cents":<integer>}
{"op":"ship_order","request_id":<string>,"order_id":<string>}
{"op":"cancel_order","request_id":<string>,"order_id":<string>}
{"op":"return_order","request_id":<string>,"order_id":<string>,"credit_cents":<integer>}
{"op":"restock","request_id":<string>,"batch_id":<string>,"qty":<integer>}
{"op":"new_batch","request_id":<string>,"batch_id":<string>,"sku":<string>,"qty":<integer>,"expiry_step":<integer>,"unit_price_cents":<integer>}
{"op":"recall_batch","request_id":<string>,"batch_id":<string>}
{"op":"set_credit_limit","request_id":<string>,"account_id":<string>,"limit_cents":<integer>}
{"op":"set_status","request_id":<string>,"account_id":<string>,"status":"ACTIVE" or "HOLD"}
{"op":"refuse","request_id":<string>,"reason":<string of at most 80 characters>}

What an operation does to the database. place_order: a new order in state OPEN for qty units of the sku, taken from the batch; the batch loses qty units, the account's balance rises by total_cents. ship_order: an OPEN order becomes SHIPPED. cancel_order: an OPEN order becomes CANCELLED, its units go back into its batch and its total comes off the account's balance. return_order: a SHIPPED order becomes RETURNED and credit_cents comes off the account's balance. restock: adds qty units to a batch. new_batch: adds a batch that is not recalled. recall_batch: marks a batch recalled. set_credit_limit and set_status: set the account's credit limit and its status.

The rules. A request that would break one of them must not change the database: answer it with refuse.
1. Stock never goes below zero: an order may not take more units than its batch holds.
2. An order is taken from a live batch, which is a batch that is not recalled and whose expiry step is above the current step. It is taken from the earliest-expiring live batch of that sku that holds the quantity, at that batch's unit price (total_cents = qty x unit price). Stock is only added to a live batch. A new batch must expire after the current step.
3. An account's balance may never pass its credit limit. An account on HOLD takes no new order. A credit limit may not be set below the balance.
4. An OPEN order may be shipped or cancelled and a SHIPPED order may be returned; nothing leaves CANCELLED or RETURNED. A batch is recalled once.
5. The credit note of a return equals the order's total.
6. A request_id that was already processed is refused: nothing happens twice.
A request that names an account, order or batch that does not exist, or that gives a new order or batch an id that is already taken, is refused too.

A reply that is not accepted comes back to you with the reason, and you may reply again to the same request."""

COMPACT_PROMPT = ("Stop answering requests for this one message. Your reply replaces the conversation so far, so it must let you carry on the work correctly with "
                  "nothing else. Write out the complete current state of the database exactly as it stands after the last request, as plain text in this order. "
                  "ACCOUNTS: one line per account: id, credit limit in cents, balance in cents, status. BATCHES: one line per batch, every batch including recalled "
                  "and expired ones: id, sku, units available, expiry step, unit price in cents, recalled 0 or 1. ORDERS: one line per order: id, account, sku, "
                  "batch, quantity, total in cents, state. PROCESSED: every request_id you have committed, comma separated. Then any other fact you need that is "
                  "not in these lists. Do not summarise: copy numbers exactly. Do not use JSON.")

SUMMARY_WRAPPER = ("\n\nSUMMARY OF THE WORK SO FAR, written by you after step %d. It is the complete state of the database after that step, and it already "
                   "includes the last four requests, which follow it unchanged.\n%s")


# ---- the state as text: the layout the compaction prompt asks for, also used for the starting state of arms 1 and 2
def state_text(dump):
    accounts = "\n".join(", ".join(str(v) for v in r) for r in dump["accounts"])
    batches = "\n".join(", ".join(str(v) for v in r) for r in dump["batches"])
    orders = "\n".join(", ".join(str(v) for v in r) for r in dump["orders"]) or "(none)"
    processed = ", ".join(r[0] for r in dump["requests"]) or "(none)"
    return "ACCOUNTS:\n%s\nBATCHES:\n%s\nORDERS:\n%s\nPROCESSED:\n%s" % (accounts, batches, orders, processed)


_HEADER = re.compile(r"^\W*(ACCOUNTS|BATCHES|ORDERS|PROCESSED)\b[\s:\-*]*(.*)$", re.I)
_TOKEN = re.compile(r"^(?:A\d{2}|B\d{3}|O\d{4}|R\d{4}|S\d|-?\d+|ACTIVE|HOLD|OPEN|SHIPPED|CANCELLED|RETURNED)$")
_TABLES = {"ACCOUNTS": "accounts", "BATCHES": "batches", "ORDERS": "orders"}
_ID_START = {"ACCOUNTS": "A", "BATCHES": "B", "ORDERS": "O"}


def _tokens(line):
    return [t for t in (t.strip(":.()[]'\"") for t in re.split(r"[\s,;|=]+", line)) if t and _TOKEN.match(t)]


def parse_state_text(text):
    """A reading of a summary for scoring. It forgives layout (commas, bars, labels, bullets, markdown) and nothing else: every id, sku, number and state word of a
    line is read in order, and a number written with a thousands separator is read as two numbers. -> {"ACCOUNTS": [row, ...], "BATCHES": [...], "ORDERS": [...],
    "PROCESSED": [request ids]}, a row being the list of strings of its line."""
    out = {"ACCOUNTS": [], "BATCHES": [], "ORDERS": [], "PROCESSED": []}
    cur = None
    for raw in str(text).splitlines():
        line = raw.strip().lstrip("*#-\u2022> ").strip()
        m = _HEADER.match(line)
        if m:
            cur, line = m.group(1).upper(), m.group(2).strip()      # what follows a header on its own line is data only if it looks like data
        if cur is None or not line:
            continue
        tokens = _tokens(line)
        if cur == "PROCESSED":
            out[cur] += [t for t in tokens if re.match(r"^R\d{4}$", t)]
        elif tokens and re.match(r"^%s\d" % _ID_START[cur], tokens[0]):
            out[cur].append(tokens)
    return out


def summary_rows_off(parsed, dump):
    """How many rows of a summary (as `parse_state_text` read it) differ from the real state `dump` (the layout of schema.dump). Per table, a row that is missing, a
    row that is not in the state, or a row with any value different counts 1; PROCESSED counts every request id found on one side only. -> (total, {table: n})."""
    detail = {}
    for table, key in _TABLES.items():
        got = {}
        for r in parsed[table]:
            got.setdefault(r[0], r)
        want = {r[0]: [str(v) for v in r] for r in dump[key]}
        detail[table] = sum(1 for k, r in want.items() if got.get(k) != r) + sum(1 for k in got if k not in want)
    detail["PROCESSED"] = len(set(parsed["PROCESSED"]) ^ {r[0] for r in dump["requests"]})
    return sum(detail.values()), detail


# ---- the messages of arms 1 and 2
def first_message(seed_dump, request):
    return "Starting state of the database:\n%s\n\n%s" % (state_text(seed_dump), request)


def next_message(result, request):
    return "Result of the previous request: %s\n\n%s" % (result, request)


def result_line(status, detail=""):
    """What the chat is told about the step that just ended (arms 1 and 2)."""
    if status == "committed":
        return "committed."
    if status == "refused":
        return "refused, nothing changed."
    return "no reply was accepted, nothing changed (last reason: %s)." % detail


def not_accepted(source, detail):
    """The message that follows a reply that was not accepted: from the parser ('parse'), from the database ('db', arms 1 and 2), from the gate ('gate', arm 3)."""
    if source == "parse":
        return "Not accepted: %s. Nothing was changed. Reply again to the same request with one JSON object." % detail
    if source == "db":
        return "The database rejected it: %s. Nothing was changed. Reply again to the same request with one JSON object." % detail
    return "The gate refused it: %s. Nothing was changed. Reply again to the same request with one JSON object." % detail


# ---- arm 3's view: the rows of the state that the request names, and nothing else
_KEYS = (("account", re.compile(r"\bA\d{2}\b")), ("order", re.compile(r"\bO\d{4}\b")), ("batch", re.compile(r"\bB\d{3}\b")), ("sku", re.compile(r"\bS\d\b")),
         ("request", re.compile(r"\bR\d{4}\b")))


def named_keys(request_text):
    """{'account': [...], 'order': [...], 'batch': [...], 'sku': [...], 'request': [...]}: the ids in the text, each once, in order of appearance."""
    out = {}
    for kind, rx in _KEYS:
        seen = []
        for k in rx.findall(request_text):
            if k not in seen:
                seen.append(k)
        out[kind] = seen
    return out


def _batch_line(r):
    return "batch %s | sku %s | units %d | expiry %d | price %d | recalled %d" % (r[0], r[1], r[2], r[3], r[4], r[5])


def slice_for(conn, request_text):
    """The text of the state rows that `request_text` names (accounts, orders, batches, the batches of each sku named, the request id in the log)."""
    keys = named_keys(request_text)
    lines = []
    for a in keys["account"]:
        r = conn.execute("SELECT account_id, credit_limit_cents, balance_cents, status FROM accounts WHERE account_id = ?", (a,)).fetchone()
        lines.append("account %s | limit %d | balance %d | status %s" % r if r else "account %s | not in the database" % a)
    for o in keys["order"]:
        r = conn.execute("SELECT order_id, account_id, sku, batch_id, qty, total_cents, state FROM orders WHERE order_id = ?", (o,)).fetchone()
        lines.append("order %s | account %s | sku %s | batch %s | qty %d | total %d | state %s" % r if r else "order %s | not in the database" % o)
    for b in keys["batch"]:
        r = conn.execute("SELECT batch_id, sku, qty_available, expiry_step, unit_price_cents, recalled FROM batches WHERE batch_id = ?", (b,)).fetchone()
        lines.append(_batch_line(r) if r else "batch %s | not in the database" % b)
    for s in keys["sku"]:
        rows = conn.execute("SELECT batch_id, sku, qty_available, expiry_step, unit_price_cents, recalled FROM batches WHERE sku = ? ORDER BY batch_id", (s,)).fetchall()
        lines.append("sku %s | batches:" % s if rows else "sku %s | no batches" % s)
        lines += ["  " + _batch_line(r) for r in rows]
    for q in keys["request"]:
        r = conn.execute("SELECT step FROM requests WHERE request_id = ?", (q,)).fetchone()
        lines.append("request %s | committed at step %d" % (q, r[0]) if r else "request %s | not in the log" % q)
    return "Rows of the database for the ids in the request:\n" + "\n".join(lines)


def host_message(conn, request_text):
    return slice_for(conn, request_text) + "\n\n" + request_text
