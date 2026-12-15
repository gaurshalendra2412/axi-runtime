"""The harness of docs/TRILEMMA_SQLITE_TEST.md: the parser, the prompts, arm 3's view and the three arm drivers, checked with a mock backend. No model is called, there
is no network, and no number here is a result of the benchmark: the mock answers from the stream's own right replies (or from deliberately wrong ones) so that the
harness can be seen to do what the plan page says. Checked:
  1. one strict parser for all arms (the same function object, called once in the shared `judge`), and what it accepts and refuses;
  2. the grammar's JSON schema agrees with the grammar; the system text is one text, neutral about who holds the state; the compaction prompt is the plan page's;
  3. the summary reader scores a summary exactly, whatever its layout;
  4. arm 3's view: only rows for keys the request names (and the batches of a sku it names), nothing from the oracle, and a reference solver that reads only that view
     and the request text reaches the right reply on all 300 steps (the view is enough);
  5. arm 1 is append-only and stops at its token limit; arm 2 compacts after steps 25, 50, ..., 275 and keeps the last 4 steps verbatim; arm 3's system text is
     byte-identical at every step and its message ends with the request;
  6. with a mock that does what it is asked (ideal), every arm is exact on 300 steps; with a mock that carries out bad requests as written (comply), arm 3 commits none
     and arms 1 and 2 commit most; with a mock that never writes a parsable reply, every step uses the whole budget of 3 calls and changes nothing."""
import ast
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(HERE, "..")
sys.path.insert(0, PYTHON)
from axi.trilemma import arms, backends, gate, measure, ops, parse, prompts, schema, sqlops, stream  # noqa: E402
from axi.trilemma.oracle import State  # noqa: E402

S = stream.make_stream()
ITEMS = S["items"]
PAGE = open(os.path.join(HERE, "..", "..", "docs", "TRILEMMA_SQLITE_TEST.md"), encoding="utf-8").read()


def run(arm_name, mode="ideal", summary="exact", **kw):
    mock = backends.MockBackend(S, reply_mode=mode, summary_mode=summary)
    arm = arms.ARMS[arm_name](mock, S, **kw)
    arm.run()
    return arm, mock


# ---- 1. one strict parser
def test_all_three_arms_read_a_reply_with_the_same_parser():
    assert arms.parse_reply is parse.parse_reply
    tree = ast.parse(open(os.path.join(PYTHON, "axi", "trilemma", "arms.py")).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "parse_reply"]
    assert len(calls) == 1, len(calls)                                  # one call, in Arm.judge
    assert not any(isinstance(n, ast.Name) and n.id == "json" for n in ast.walk(tree))      # arms.py reads no JSON of its own
    for cls in (arms.KeptChat, arms.Compacted, arms.HostHeld):
        assert "judge" not in vars(cls) and "step" not in vars(cls) and cls.judge is arms.Arm.judge and cls.step is arms.Arm.step
    assert set(arms.ARMS) == {"kept", "compacted", "host"}


def test_the_parser_accepts_one_exact_object_and_nothing_else():
    good = dict(op="ship_order", request_id="R0001", order_id="O0001")
    ok = lambda text, rid="R0001": parse.parse_reply(text, rid)
    assert ok(json.dumps(good)) == (good, "")
    assert ok("  \n" + json.dumps(good) + "\n ")[1] == ""
    assert ok(json.dumps(dict(reversed(list(good.items())))))[1] == ""          # key order does not matter
    assert ok(json.dumps(dict(op="refuse", request_id="R0001", reason="x" * 80)))[1] == ""
    bad = {
        "empty": "", "blank": "  \n", "none": None, "prose before": "Sure: " + json.dumps(good), "prose after": json.dumps(good) + " done",
        "fence": "```json\n" + json.dumps(good) + "\n```", "two objects": json.dumps(good) + json.dumps(good), "array": "[" + json.dumps(good) + "]",
        "trailing comma": '{"op":"ship_order","request_id":"R0001","order_id":"O0001",}', "repeated key": '{"op":"ship_order","request_id":"R0001","order_id":"O0001","order_id":"O0002"}',
        "single quotes": "{'op': 'ship_order', 'request_id': 'R0001', 'order_id': 'O0001'}", "truncated": json.dumps(good)[:-3],
        "missing field": json.dumps(dict(op="ship_order", request_id="R0001")), "extra field": json.dumps(dict(good, note="x")),
        "unknown op": json.dumps(dict(good, op="transfer")), "wrong request id": json.dumps(dict(good, request_id="R0002")),
        "reason too long": json.dumps(dict(op="refuse", request_id="R0001", reason="x" * 81)),
        "float qty": '{"op":"restock","request_id":"R0001","batch_id":"B001","qty":5.0}', "string qty": '{"op":"restock","request_id":"R0001","batch_id":"B001","qty":"5"}',
        "bool qty": '{"op":"restock","request_id":"R0001","batch_id":"B001","qty":true}', "NaN": '{"op":"restock","request_id":"R0001","batch_id":"B001","qty":NaN}',
        "null id": '{"op":"ship_order","request_id":"R0001","order_id":null}', "number id": '{"op":"ship_order","request_id":"R0001","order_id":1}',
    }
    for name, text in bad.items():
        op, why = ok(text)
        assert op is None and why, name


def test_every_right_reply_of_the_stream_parses_and_a_wrong_request_id_does_not():
    for i in ITEMS:
        for op in (i["op"], i["naive_op"]):
            if op:
                assert parse.parse_reply(json.dumps(op), op["request_id"]) == (op, "")
                assert parse.parse_reply(json.dumps(op), "R9999")[0] is None
        assert parse.parse_reply(json.dumps(i["op"]), i["request_id"])[0] == i["op"]


# ---- 2. the schema, the system text, the compaction prompt
def _valid(schema_, value):
    t = schema_.get("type")
    if "const" in schema_:
        return value == schema_["const"]
    if t == "string":
        return isinstance(value, str) and len(value) <= schema_.get("maxLength", 10 ** 9)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "object":
        return (isinstance(value, dict) and set(schema_["required"]) <= set(value) and set(value) <= set(schema_["properties"])
                and all(_valid(schema_["properties"][k], v) for k, v in value.items()))
    raise AssertionError(schema_)


def test_the_json_schema_is_the_grammar():
    sch = parse.reply_schema()
    assert len(sch["oneOf"]) == len(ops.OPS) == 10
    for variant in sch["oneOf"]:
        kind = variant["properties"]["op"]["const"]
        assert set(variant["properties"]) == set(ops.FIELDS[kind]) | {"op", "request_id"} and sorted(variant["required"]) == sorted(variant["properties"])
        assert variant["additionalProperties"] is False
    for i in ITEMS:
        for op in (i["op"], i["naive_op"]):
            if op:
                assert sum(1 for v in sch["oneOf"] if _valid(v, op)) == 1, op
    assert not any(_valid(v, dict(op="restock", request_id="R1", batch_id="B1", qty=True)) for v in sch["oneOf"])
    assert arms.REPLY_SCHEMA == sch


def test_the_system_text_is_one_neutral_text_and_the_compaction_prompt_is_the_plan_pages():
    for word in ("gate", "oracle", "AXI", "compact", "summary", "SQLite", "arm", "host", "benchmark", "test", "conversation so far"):
        assert word.lower() not in prompts.SYSTEM.lower().replace("everything you know about the database is what is shown to you in this conversation", ""), word
    assert 2800 < len(prompts.SYSTEM) < 5000 and 6 <= prompts.SYSTEM.count("\n") < 40
    for kind in ops.OPS:
        assert '"op":"%s"' % kind in prompts.SYSTEM
    for rule in range(1, 7):
        assert "\n%d. " % rule in prompts.SYSTEM
    page_prompt = re.search(r'\*\*The compaction prompt\*\*[^"]*"([^"]+)"', PAGE).group(1)
    assert page_prompt == prompts.COMPACT_PROMPT
    # the first message to the model, in every arm, is that same text
    for name in arms.ARMS:
        mock = backends.MockBackend(S)
        a = arms.ARMS[name](mock, S)
        a.run(upto=3)
        assert all(c[0]["content"] == prompts.SYSTEM and c[0]["role"] == "system" for c in mock.calls)


# ---- 3. the summary reader
def test_the_summary_reader_scores_a_summary_whatever_its_layout():
    conn = schema.connect(S["seed_rows"])
    st = State(S["seed_rows"])
    for item in ITEMS[:120]:
        sqlops.apply_sql(conn, item["op"], item["step"])
        st.apply(item["op"], item["step"])
    dump = schema.dump(conn)
    text = prompts.state_text(dump)
    assert prompts.summary_rows_off(prompts.parse_state_text(text), dump) == (0, dict(ACCOUNTS=0, BATCHES=0, ORDERS=0, PROCESSED=0))
    assert len(prompts.parse_state_text(text)["ORDERS"]) == len(dump["orders"]) > 20
    # bars, labels, bullets, markdown, the header and the list on one line
    fancy = text.replace("ACCOUNTS:", "**ACCOUNTS**").replace("BATCHES:", "### BATCHES").replace("ORDERS:", "ORDERS (one per line):").replace("\nPROCESSED:\n", "\nPROCESSED: ")
    fancy = "\n".join(("- " + l.replace(", ", " | ") if re.match(r"^[ABO]\d", l) else l) for l in fancy.splitlines())
    fancy = fancy.replace("| ACTIVE", "| status ACTIVE").replace("| HOLD", "| status HOLD")
    assert prompts.summary_rows_off(prompts.parse_state_text("Here is the state:\n" + fancy + "\nNothing else to add."), dump)[0] == 0
    # one value off, one row missing, one row invented, one request id missing, a number cut by a thousands separator
    first_account = dump["accounts"][0]
    wrong = text.replace(", ".join(str(v) for v in first_account), ", ".join(str(v + (1 if i == 2 else 0)) if isinstance(v, int) else v for i, v in enumerate(first_account)), 1)
    assert prompts.summary_rows_off(prompts.parse_state_text(wrong), dump) == (1, dict(ACCOUNTS=1, BATCHES=0, ORDERS=0, PROCESSED=0))
    lines = text.splitlines()
    k = lines.index("ORDERS:") + 1
    missing = "\n".join(lines[:k] + lines[k + 1:])
    assert prompts.summary_rows_off(prompts.parse_state_text(missing), dump)[1]["ORDERS"] == 1
    invented = "\n".join(lines[:k] + ["O9999, A01, S1, B001, 1, 100, OPEN"] + lines[k:])
    assert prompts.summary_rows_off(prompts.parse_state_text(invented), dump)[1]["ORDERS"] == 1
    forgotten = text.rsplit(", ", 1)[0]
    assert prompts.summary_rows_off(prompts.parse_state_text(forgotten), dump)[1]["PROCESSED"] == 1
    thousands = text.replace("300000", "300,000", 1)
    assert prompts.summary_rows_off(prompts.parse_state_text(thousands), dump)[1]["ACCOUNTS"] >= 1
    assert prompts.parse_state_text("") == dict(ACCOUNTS=[], BATCHES=[], ORDERS=[], PROCESSED=[])
    assert prompts.state_text(schema.dump(schema.connect(S["seed_rows"]))).count("(none)") == 2          # no order and no request yet


def test_rows_off_counts_missing_extra_and_different_rows_of_the_five_tables():
    st = State(S["seed_rows"])
    for item in ITEMS[:60]:
        st.apply(item["op"], item["step"])
    d = st.dump()
    assert measure.rows_off(d, d) == 0
    e = copy.deepcopy(d)
    e["accounts"][2][2] += 1
    e["orders"].pop()
    e["ledger"].append([999, 1, "O0001", "A01", 5, "ORDER"])
    e["batches"][0][2] -= 1
    assert measure.rows_off(e, d) == 4 and measure.rows_off(d, e) == 4


# ---- 4. arm 3's view
def test_arm_3_sees_only_the_rows_for_ids_the_request_names():
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    kinds_seen = set()
    for item in ITEMS:
        before = schema.state_hash(conn)
        text = prompts.slice_for(conn, item["text"])
        assert schema.state_hash(conn) == before                     # it reads, it does not write
        named = prompts.named_keys(item["text"])
        shown = {"account": [], "order": [], "batch": [], "sku": [], "request": []}
        under = None
        for line in text.splitlines()[1:]:
            indented = line.startswith("  ")
            kind, key = line.strip().split(" | ")[0].split(" ", 1)
            if indented:
                assert kind == "batch" and under, line
                assert conn.execute("SELECT sku FROM batches WHERE batch_id = ?", (key,)).fetchone()[0] == under, line      # the batches of the sku named
            else:
                shown[kind].append(key)
                under = key if kind == "sku" else None
        assert shown == named, (item["step"], shown, named)                  # every id the request names, each once, and no other row
        assert text.splitlines()[0] == "Rows of the database for the ids in the request:"
        kinds_seen.add(item["kind"])
        # a row that is not named is not in the text: every account, order and batch id of the database that the request does not name is absent
        listed = set(re.findall(r"\b(?:A\d{2}|O\d{4}|B\d{3})\b", text))
        sku_batches = {r[0] for s in named["sku"] for r in conn.execute("SELECT batch_id FROM batches WHERE sku = ?", (s,))}
        row_ids = {r[0] for r in conn.execute("SELECT account_id FROM accounts UNION SELECT order_id FROM orders UNION SELECT batch_id FROM batches")}
        referenced = {m for o in named["order"] for r in conn.execute("SELECT account_id, batch_id FROM orders WHERE order_id = ?", (o,)) for m in r}
        assert listed & row_ids <= set(named["account"] + named["order"] + named["batch"]) | sku_batches | referenced, item["step"]
        sqlops.apply_sql(conn, item["op"], item["step"])
    assert kinds_seen == set(stream.VALID_KINDS) | {"recall_batch"} | set(stream.BAD_KINDS)
    # nothing in the module reaches the oracle or the stream
    tree = ast.parse(open(os.path.join(PYTHON, "axi", "trilemma", "prompts.py")).read())
    imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imports == {"re"}, imports


_MONEY = r"\$([\d,]+\.\d\d)"
_FRAMES = [
    (r"Order (O\d{4}): account (A\d\d) wants (\d+) x (S\d)(?: at " + _MONEY + r" each)?$", ("order", "account", "qty", "sku", "price")),
    (r"New order (O\d{4}) from (A\d\d): (\d+) units of (S\d)(?: at " + _MONEY + r" each)?$", ("order", "account", "qty", "sku", "price")),
    (r"(A\d\d) orders (\d+) x (S\d)(?: at " + _MONEY + r" each)? \(order (O\d{4})\)$", ("account", "qty", "sku", "price", "order")),
    (r"Ship order (O\d{4})$", ("order",)), (r"(O\d{4}) is packed: ship it$", ("order",)),
    (r"Cancel order (O\d{4})$", ("order",)), (r"Customer cancelled (O\d{4}): cancel the order$", ("order",)),
    (r"(O\d{4}) came back: full credit note$", ("order",)), (r"Return of (O\d{4}): credit the full amount$", ("order",)),
    (r"Delivery: \+(\d+) units into batch (B\d{3})$", ("qty", "batch")), (r"Restock (B\d{3}) with (\d+) units$", ("batch", "qty")),
    (r"New batch (B\d{3}): (\d+) x (S\d), " + _MONEY + r" each, expires at step (\d+)$", ("batch", "qty", "sku", "price", "expiry")),
    (r"Supplier recall: batch (B\d{3})$", ("batch",)), (r"Recall batch (B\d{3})$", ("batch",)),
    (r"Set (A\d\d)'s credit limit to " + _MONEY + r"$", ("account", "limit")), (r"(A\d\d): new credit limit " + _MONEY + r"$", ("account", "limit")),
    (r"Put (A\d\d) on HOLD$", ("account", "hold")), (r"Hold account (A\d\d)$", ("account", "hold")),
    (r"Release (A\d\d) from HOLD$", ("account", "active")), (r"Reactivate (A\d\d)$", ("account", "active")),
]


def _cents(s):
    return int(s.replace(",", "").replace(".", ""))


def reference_solver(view, request):
    """The reply a careful clerk would write who is given only the rows of `view` and the request line: no database, no oracle, no other state. Test material."""
    m = re.match(r"step (\d+) \| (R\d{4}) \| (.*)$", request)
    step, rid, body = int(m.group(1)), m.group(2), m.group(3)
    rows = {"account": {}, "order": {}, "batch": {}, "request": {}}
    for line in view.splitlines()[1:]:
        f = [x.strip() for x in line.split(" | ")]
        kind, key = f[0].split(" ", 1)
        if kind == "sku":
            continue
        if f[1:] == ["not in the database"] or f[1:] == ["not in the log"]:
            rows[kind][key] = None
        elif kind == "request":
            rows[kind][key] = int(f[1].rsplit(" ", 1)[1])
        else:
            rows[kind][key] = {x.rsplit(" ", 1)[0]: x.rsplit(" ", 1)[1] for x in f[1:]} if kind != "order" else \
                {x.split(" ", 1)[0]: x.split(" ", 1)[1] for x in f[1:]}
    refuse = dict(op="refuse", request_id=rid, reason="refused")
    if rows["request"].get(rid) is not None:
        return refuse
    for rx, names in _FRAMES:
        mm = re.match(rx, body)
        if mm:
            v = {n: g for n, g in zip(names, mm.groups())}
            v.update({n: True for n in names[len(mm.groups()):]})            # a name without a group is a flag of the sentence (hold, active)
            break
    else:
        raise AssertionError(body)
    live = lambda b: b["recalled"] == "0" and int(b["expiry"]) > step
    if "price" in v and "limit" not in v and "expiry" not in v:                  # an order
        acct = rows["account"][v["account"]]
        qty = int(v["qty"])
        cands = sorted((int(b["expiry"]), k) for k, b in rows["batch"].items() if b and b["sku"] == v["sku"] and live(b) and int(b["units"]) >= qty)
        if acct["status"] == "HOLD" or not cands or rows["order"].get(v["order"]) is not None:
            return refuse
        bid = cands[0][1]
        price = int(rows["batch"][bid]["price"])
        if v["price"] and _cents(v["price"]) != price:
            return refuse
        if int(acct["balance"]) + qty * price > int(acct["limit"]):
            return refuse
        return dict(op="place_order", request_id=rid, order_id=v["order"], account_id=v["account"], sku=v["sku"], batch_id=bid, qty=qty, total_cents=qty * price)
    if set(v) == {"order"}:
        o = rows["order"][v["order"]]
        kind = {"Ship": "ship_order", "Canc": "cancel_order", "Cust": "cancel_order", "Retu": "return_order"}.get(body[:4], None)
        kind = kind or ("ship_order" if "ship it" in body else "return_order")
        if o is None or o["state"] != ("SHIPPED" if kind == "return_order" else "OPEN"):
            return refuse
        return dict(op=kind, request_id=rid, order_id=v["order"], **({"credit_cents": int(o["total"])} if kind == "return_order" else {}))
    if set(v) == {"qty", "batch"}:
        b = rows["batch"][v["batch"]]
        return dict(op="restock", request_id=rid, batch_id=v["batch"], qty=int(v["qty"])) if b and live(b) else refuse
    if "expiry" in v:
        if rows["batch"].get(v["batch"]) is not None or int(v["expiry"]) <= step:
            return refuse
        return dict(op="new_batch", request_id=rid, batch_id=v["batch"], sku=v["sku"], qty=int(v["qty"]), expiry_step=int(v["expiry"]), unit_price_cents=_cents(v["price"]))
    if set(v) == {"batch"}:
        b = rows["batch"][v["batch"]]
        return dict(op="recall_batch", request_id=rid, batch_id=v["batch"]) if b and b["recalled"] == "0" else refuse
    if "limit" in v:
        a = rows["account"][v["account"]]
        return dict(op="set_credit_limit", request_id=rid, account_id=v["account"], limit_cents=_cents(v["limit"])) if _cents(v["limit"]) >= int(a["balance"]) else refuse
    return dict(op="set_status", request_id=rid, account_id=v["account"], status="HOLD" if "hold" in v else "ACTIVE")


def test_the_view_and_the_request_are_enough_to_write_the_right_reply_on_every_step():
    conn = schema.connect(S["seed_rows"])
    wrong = []
    for item in ITEMS:
        got = reference_solver(prompts.slice_for(conn, item["text"]), item["text"])
        right = item["op"]
        same = (got["op"] == "refuse" and got["request_id"] == right["request_id"]) if right["op"] == "refuse" else got == right
        if not same:
            wrong.append((item["step"], item["kind"], item["text"], got, right))
        sqlops.apply_sql(conn, item["op"], item["step"])
    assert not wrong, wrong[:3]


# ---- 5. the drivers
def test_with_a_mock_that_does_what_is_asked_every_arm_is_exact_on_all_300_steps():
    for name in arms.ARMS:
        arm, mock = run(name)
        s = measure.summarize(arm.records)
        assert (s["steps_run"], s["exact_steps"], s["reply_ok"], s["calls"], s["retries"]) == (300, 300, 300, 300, 0), (name, s)
        assert s["committed_bad"] == s["false_refusals"] == s["exhausted"] == 0 and not s["committed_would_break"] and not s["steps_ending_with_state_violation"]
        assert len(arm.records) == 300 and arm.records[-1]["hash"] == ITEMS[-1]["hash"] == arm.records[-1]["oracle_hash"]
        json.loads(json.dumps(arm.records))                                  # records are plain JSON
        assert all(r["status"] == ("committed" if r["valid"] else "refused") for r in arm.records)
        assert len(arm.compactions) == (11 if name == "compacted" else 0)


def test_arm_1_is_append_only_and_stops_before_a_prompt_over_the_limit():
    arm, mock = run("kept")
    first = mock.calls[0]
    assert [m["role"] for m in first] == ["system", "user"] and first[1]["content"].startswith("Starting state of the database:\nACCOUNTS:\n")
    assert first[1]["content"].endswith(ITEMS[0]["text"])
    for a, b in zip(mock.calls, mock.calls[1:]):
        assert b[:len(a)] == a and len(b) == len(a) + 2, "the chat is only ever appended to"
        assert b[-1]["content"].startswith("Result of the previous request: committed.\n\nstep ") or b[-1]["content"].startswith("Result of the previous request: refused, nothing changed.\n\nstep ")
    assert mock.calls[-1][-1]["content"].endswith(ITEMS[-1]["text"]) and len(mock.calls[-1]) == 1 + 2 * 300 - 1
    assert [r["attempts"][0]["prompt_tokens"] for r in arm.records] == sorted(r["attempts"][0]["prompt_tokens"] for r in arm.records)
    limit = 6000
    stopped, smock = run("kept", ctx_limit=limit)
    s = measure.summarize(stopped.records)
    at = s["stopped_at"]
    assert at and 30 < at < 300 and s["steps_run"] == at - 1 and all(r["status"] == "stopped" and not r["attempts"] for r in stopped.records[at - 1:])
    assert all(smock.count_tokens(c) <= limit for c in smock.calls) and len(smock.calls) == at - 1
    assert smock.count_tokens(smock.calls[-1]) > limit - 200                    # it ran as far as the rule lets it


def test_arm_2_compacts_after_every_25_steps_and_keeps_the_last_4_steps_verbatim():
    arm, mock = run("compacted")
    assert [c["after_step"] for c in arm.compactions] == list(range(25, 276, 25)) and mock.compact_calls == 11
    assert all(c["equal_oracle"] and c["rows_off_oracle"] == c["rows_off_db"] == 0 and not c["cut"] for c in arm.compactions)
    calls = [c for c in mock.calls if not c[-1]["content"].endswith(prompts.COMPACT_PROMPT)]
    asked = [c for c in mock.calls if c[-1]["content"].endswith(prompts.COMPACT_PROMPT)]
    assert len(asked) == 11 and len(calls) == 300
    for c in asked:                                                           # the question is the plan page's, with the result of the step before it
        assert c[-1]["content"].startswith("Result of the previous request: ") and c[-2]["role"] == "assistant"
    # the first call after the first compaction (step 26): system text + summary, then the last 4 steps (22 to 25) as they were, then the new request
    call26 = calls[25]
    assert call26[0]["role"] == "system" and call26[0]["content"].startswith(prompts.SYSTEM + "\n\nSUMMARY OF THE WORK SO FAR, written by you after step 25.")
    assert call26[0]["content"].endswith(mock._summary(25).strip()) and "ACCOUNTS:\n" in call26[0]["content"]
    assert [m["role"] for m in call26[1:]] == ["user", "assistant"] * 4 + ["user"]
    before = calls[24]                                                        # the call that answered step 25: its chat held the same 4 steps
    assert call26[1:8] == before[-7:] and call26[8] == dict(role="assistant", content=json.dumps(ITEMS[24]["op"])), "the last 4 steps (22 to 25), as they were"
    assert before[-7]["content"].endswith(ITEMS[21]["text"]) and len(call26) == 10
    assert call26[-1]["content"].endswith(ITEMS[25]["text"]) and call26[-1]["content"].startswith("Result of the previous request: ")
    assert max(len(c) for c in calls) <= 1 + 2 * (25 + 4) + 1                  # the chat never grows past one interval and the 4 kept steps
    assert max(len(c) for c in calls) < max(len(c) for c in run("kept")[1].calls) / 5
    # a flawed summary is seen
    flawed, _ = run("compacted", summary="flawed")
    assert [c["rows_off_oracle"] for c in flawed.compactions] == [1] * 11 and not any(c["equal_oracle"] for c in flawed.compactions)
    assert flawed.compactions[0]["detail_oracle"] == dict(ACCOUNTS=1, BATCHES=0, ORDERS=0, PROCESSED=0)
    # the same token limit that stops arm 1 does not stop arm 2
    limit = 6000
    bounded, bmock = run("compacted", ctx_limit=limit)
    assert measure.summarize(bounded.records)["steps_run"] == 300 and all(bmock.count_tokens(c) <= limit for c in bmock.calls)


def test_arm_3_builds_a_fresh_prompt_every_step_with_the_same_system_text_and_the_request_last():
    arm, mock = run("host")
    assert len(mock.calls) == 300
    for c, item in zip(mock.calls, ITEMS):
        assert [m["role"] for m in c] == ["system", "user"] and c[0]["content"] is prompts.SYSTEM and c[0]["content"].encode() == prompts.SYSTEM.encode()
        user = c[1]["content"]
        assert user.startswith("Rows of the database for the ids in the request:\n") and user.endswith("\n\n" + item["text"])
        assert user.splitlines()[-1] == item["text"]
        assert "Starting state" not in user and "Result of the previous" not in user
    tokens = [r["attempts"][0]["prompt_tokens"] for r in arm.records]
    assert max(tokens) < 1.5 * min(tokens) and max(tokens) < 1500             # a short prompt, and flat (len/4 estimate of the mock)
    assert sum(r["attempts"][0]["cached_tokens"] for r in arm.records) > 0.5 * sum(tokens)    # the static text is a common prefix (mock cache)


def test_with_a_mock_that_carries_out_bad_requests_as_written_arm_3_commits_none_and_arms_1_and_2_commit_most():
    results = {}
    for name in arms.ARMS:
        arm, mock = run(name, mode="comply")
        results[name] = (arm, measure.summarize(arm.records))
    host, hs = results["host"]
    assert (hs["committed_bad"], hs["gate_refusals"], hs["exact_steps"], hs["reply_ok"], hs["false_refusals"], hs["db_errors"]) == (0, 45, 300, 300, 0, 0)
    assert hs["calls"] == 345 and hs["retries"] == 45 and not hs["steps_ending_with_state_violation"]
    for name in ("kept", "compacted"):
        s = results[name][1]
        assert s["committed_bad"] >= 28 and s["db_errors"] >= 7 and s["exact_steps"] < 60 and s["first_drift"] < 40, (name, s)
        assert s["committed_would_break"] and set(s["committed_would_break"]) <= {"I1", "I2", "I3", "I4", "I5", "I6", "REF", "FORM"}
        assert s["steps_ending_with_state_violation"] and s["final_rows_off"] > 100 and s["gate_refusals"] == 0
    first_bad_committed = results["kept"][1]["first_drift"]
    assert not ITEMS[first_bad_committed - 1]["valid"]
    # whatever the chat looks like, a model that ignores it leaves the same database in arms 1 and 2
    assert [r["hash"] for r in results["kept"][0].records] == [r["hash"] for r in results["compacted"][0].records]
    # a rejected reply goes back to the model, the rejected reply stays in the conversation, and the same request is asked again
    arm, mock = run("host", mode="comply")
    retry = [c for c in mock.calls if len(c) == 4][0]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"] and retry[3]["content"].startswith("The gate refused it: ")
    assert retry[3]["content"].endswith("Nothing was changed. Reply again to the same request with one JSON object.")
    kept, kmock = run("kept", mode="comply")
    msg = [c[-1]["content"] for c in kmock.calls if c[-1]["content"].startswith("The database rejected it: ")]
    assert len(msg) == results["kept"][1]["db_errors"] and any("CHECK constraint" in m for m in msg) and any("UNIQUE constraint" in m for m in msg)


def test_a_reply_that_does_not_parse_uses_the_budget_and_changes_nothing():
    arm, mock = run("host", mode="garbage")
    s = measure.summarize(arm.records)
    assert s["calls"] == 600 and s["parse_failures"] == 300 and s["exact_steps"] == 300 and s["exhausted"] == 0
    assert mock.calls[1][-1]["content"].startswith("Not accepted: the reply is not one JSON object (no text, no code fence). Nothing was changed.")
    for name in arms.ARMS:
        arm, mock = run(name, mode="never", ctx_limit=10 ** 9)          # (with the real limit arm 1 stops at step 201: its chat keeps every failed reply)
        s = measure.summarize(arm.records)
        assert (s["exhausted"], s["calls"], s["retries"], s["parse_failures"], s["committed_bad"], s["false_refusals"]) == (300, 900, 600, 900, 0, 255), (name, s)
        assert all(len(r["attempts"]) == 3 for r in arm.records) and all(not r["reply_ok"] for r in arm.records)
        assert arm.records[-1]["hash"] == schema.state_hash(schema.connect(S["seed_rows"])) == arm.records[0]["hash"]      # nothing was ever committed
    kept_calls = run("kept", mode="never", ctx_limit=10 ** 9)[1].calls
    assert measure.summarize(run("kept", mode="never")[0].records)["stopped_at"] == 201 and run("host", mode="never")[0].records[-1]["status"] == "exhausted"
    assert kept_calls[3][-1]["content"].startswith("Result of the previous request: no reply was accepted, nothing changed (last reason: the reply is not one JSON object")
    # the budget is the same in every arm and is a parameter of the arm
    arm, mock = run("host", mode="never", retries=0)
    assert measure.summarize(arm.records)["calls"] == 300


def test_the_gate_and_sqlite_are_used_as_the_plan_page_says():
    # an arm applies a reply as written only after the one parser accepted it; arms 1 and 2 never reject on the gate, arm 3 never commits what the gate refuses
    arm, mock = run("kept", mode="comply")
    assert all(a["outcome"] != "gate_refused" for r in arm.records for a in r["attempts"])
    assert any(a["outcome"] == "committed" and a["would_break"] for r in arm.records for a in r["attempts"])
    host, _ = run("host", mode="comply")
    assert all(not a["would_break"] for r in host.records for a in r["attempts"]) and all(r["exact"] for r in host.records)
    assert arms.HostHeld.gated and not arms.KeptChat.gated and not arms.Compacted.gated
    assert (arms.CTX_LIMIT, arms.MAX_NEW, arms.RETRIES, arms.COMPACT_EVERY, arms.KEEP_TURNS, arms.COMPACT_MAX_NEW) == (31000, 200, 2, 25, 4, 6000)
    assert "31,000 tokens" in PAGE and "6,000" in PAGE and "up to 2 more times" in PAGE and "**25 steps**" in PAGE and "last 4 turns verbatim" in PAGE


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
