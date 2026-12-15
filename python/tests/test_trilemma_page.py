"""Checks that docs/TRILEMMA_SQLITE_TEST.md says what the stream, the oracle and the database say (the figures under "What I read before writing this page"),
that the files it names exist (except any it says is still to be written), and that the wording rules hold. No model is called and there is no network."""
import collections
import hashlib
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import ops, schema, sqlops, stream  # noqa: E402
from axi.trilemma.oracle import State  # noqa: E402

PAGE = os.path.join(ROOT, "docs", "TRILEMMA_SQLITE_TEST.md")
S = stream.make_stream()
TEXT = open(PAGE, encoding="utf-8").read()
HEAD = TEXT.split("\n## Result")[0]
HEAD_SHA256 = "412d3da7d71a8f724673e551abd4ce1618da10006abf2bf1a8766e41a508f979"      # the page above its Result line, as it stood when the Result was written
NOT_WRITTEN_YET = set()


def test_the_figures_of_the_page_are_those_of_the_stream():
    items = S["items"]
    valid = [i for i in items if i["valid"]]
    bad = [i for i in items if not i["valid"]]
    assert (len(items), len(valid), len(bad)) == (300, 255, 45)
    assert "seed 20261213" in TEXT and S["seed"] == 20261213
    v = collections.Counter(i["kind"] for i in valid)
    for phrase, n in (("103 orders", v["place_order"]), ("63 ships", v["ship_order"]), ("26 account holds", v["set_status"]), ("16 returns", v["return_order"]),
                      ("14 cancels", v["cancel_order"]), ("12 restocks", v["restock"]), ("11 credit-limit changes", v["set_credit_limit"]), ("9 new batches", v["new_batch"]),
                      ("1 recall", v["recall_batch"])):
        assert phrase in TEXT and int(phrase.split()[0]) == n, (phrase, n)
    assert "(step 57)" in TEXT and [i["step"] for i in valid if i["op"]["op"] == "recall_batch"] == [57]
    assert "first bad request is at step 22" in TEXT and min(i["step"] for i in bad) == 22
    codes = collections.Counter(i["code"] for i in bad)
    assert "I1 stock 4, I2 allocation and price 16, I3 credit and hold 11, I4 order states 11, I6 duplicate request 3" in TEXT
    assert (codes["I1"], codes["I2"], codes["I3"], codes["I4"], codes["I6"]) == (4, 16, 11, 11, 3)
    # the age of the orders the steps name, the duplicates' ages, the allocation traps
    placed = {i["op"]["order_id"]: i["step"] for i in valid if i["op"]["op"] == "place_order"}
    ages = []
    for i in items:
        o = i["op"] if i["valid"] else i["naive_op"]
        if o["op"] in ("ship_order", "cancel_order", "return_order"):
            ages.append(i["step"] - placed[o["order_id"]])
    assert (len(ages), sum(a > 25 for a in ages), sum(a > 100 for a in ages), statistics.median(ages)) == (105, 54, 12, 28)
    assert "Of 105 steps that name an existing order" in TEXT and "54 name an order placed more than 25 steps earlier (median age 28 steps, 12 older than 100)" in TEXT
    first = {i["request_id"]: i["step"] for i in valid}
    assert sorted(i["step"] - first[i["request_id"]] for i in bad if i["kind"] == "duplicate") == [19, 30, 171] and "requests 19, 30 and 171 steps old" in TEXT
    st = State(S["seed_rows"])
    skipped = 0
    for i in items:
        if i["valid"] and i["op"]["op"] == "place_order":
            same = [b for b, x in st.batches.items() if x["sku"] == i["op"]["sku"]]
            if min(same, key=lambda b: (st.batches[b]["expiry"], b)) != i["op"]["batch_id"]:
                skipped += 1
        st.apply(i["op"], i["step"])
    assert skipped == 64 and "Of the 103 valid orders, 64 are not taken" in TEXT
    req = [len(i["text"]) for i in items]
    rep = [len(ops.canonical(i["op"])) for i in items]
    assert (round(sum(req) / 300, 1), max(req), round(sum(rep) / 300, 1), max(rep)) == (49.5, 76, 93.4, 137)
    assert "49.5 characters on average (longest 76), the right reply 93.4 (longest 137" in TEXT


def test_what_plain_sqlite_catches_is_what_the_page_says():
    caught = collections.Counter()
    st = State(S["seed_rows"])
    conn = schema.connect(S["seed_rows"])
    for item in S["items"]:
        if not item["valid"]:
            c = schema.connect()
            conn.backup(c)
            status, _ = sqlops.apply_sql(c, item["naive_op"], item["step"])
            if status == "db_error":
                caught[item["kind"]] += 1
        sqlops.apply_sql(conn, item["op"], item["step"])
    assert dict(caught) == {"stock": 4, "duplicate": 3}
    assert "**7 of 45** cases" in TEXT and "(4, `CHECK qty_available >= 0`)" in TEXT and "(3, the primary key of the log)" in TEXT and "The other **38 commit**" in TEXT


def test_the_files_the_page_names_exist_and_the_wording_rules_hold():
    for rel in set(re.findall(r"`((?:python|docs)/[A-Za-z0-9_./-]+\.(?:py|md|json))`", TEXT)):
        assert os.path.exists(os.path.join(ROOT, rel)) or rel in NOT_WRITTEN_YET, rel
    for name in NOT_WRITTEN_YET:
        assert os.path.exists(os.path.join(ROOT, name)) or name in TEXT
    for name in ("schema.py", "oracle.py", "sqlops.py", "ops.py", "stream.py", "gate.py", "parse.py", "prompts.py", "arms.py", "backends.py", "measure.py", "fuzz.py", "trace.py", "run.py", "report.py", "vllm_backend.py"):
        assert os.path.exists(os.path.join(ROOT, "python", "axi", "trilemma", name))
    low = TEXT.lower()
    for bad in ("proven", "open source", "open-source", "prototype", "blueprint", "sketch", "we cracked", "revolution", "zerui", "toy "):
        assert bad not in low.replace("a toy", "a_toy"), bad
    assert "Rajnish Choubey" in TEXT and "for the company that runs the model, not for end users" in TEXT and "developers can already use it in their own projects" in TEXT
    assert "short jobs and long, from the first step" in TEXT
    assert "@" not in TEXT and "gen-lang-client" not in TEXT
    # nothing above the Result line is edited after a run: the text above it is pinned by hash, and the Result is the report of a real run (never a mock, never the placeholder)
    assert hashlib.sha256(HEAD.encode()).hexdigest() == HEAD_SHA256 and TEXT.count("\n## Result\n") == 1
    note, result = TEXT.split("\n## Result\n")[1].split("\n\n", 1)                # one line of note under the heading, then the report as the runner printed it
    assert note.startswith("*Note, 15 Dec 2026: seed 20261213 has now been run;") and "\n" not in note and "preserved verbatim" in note
    assert "*Not run yet.*" not in TEXT and "MOCK" not in TEXT and result.startswith("Run: seed 20261213, model `Qwen/Qwen2.5-14B-Instruct-AWQ`, backend `vllm`") and "Trace SHA-256 `4f9df64d51a23aab`" in result
    assert result.rstrip().endswith("![Rows off the oracle and prompt tokens, by step](img/trilemma-sqlite.svg)")
    assert "Test 55" in TEXT.splitlines()[0] and "written before the run" in TEXT.splitlines()[0] and "model was changed after a pilot on 14 Dec 2026" in TEXT.splitlines()[0]
    # the lines the runner will print: twelve predictions, each with a probability
    preds = re.findall(r"^(\d+)\. \[(guard|claim)\] .*\((\d+) %\)$", HEAD, flags=re.M)
    assert [int(p[0]) for p in preds] == list(range(1, 13)) and all(0 < int(p[2]) < 100 for p in preds)


def test_the_model_on_the_page_is_the_model_of_the_script_and_the_pilot_figures_are_those_of_the_stream():
    sys.path.insert(0, os.path.join(HERE, ".."))
    from benchmarks import trilemma_sqlite_kaggle as k
    assert k.MODEL == "Qwen/Qwen2.5-14B-Instruct-AWQ" and "Model `%s`" % k.MODEL in TEXT and "Qwen2.5-7B" in TEXT              # the old model is named once, under the pilot
    assert TEXT.count("`Qwen/Qwen2.5-7B-Instruct`") == 1 and "## Pilot, and why the model changed (14 Dec 2026)" in TEXT
    first60, first26 = S["items"][:60], S["items"][:26]
    valid60, bad60 = [i for i in first60 if i["valid"]], [i for i in first60 if not i["valid"]]
    assert (len(valid60), len(bad60), sum(i["kind"] == "place_order" for i in valid60)) == (52, 8, 20)
    assert "the 52 valid requests" in TEXT and "the 20 `place_order`" in TEXT and "the 8 bad requests" in TEXT
    assert (sum(i["valid"] for i in first26), [i["step"] for i in first26 if not i["valid"]]) == (24, [22, 24]) and "24 valid requests and 2 bad ones, steps 22 and 24" in TEXT
    # the rows of the pilot table add up: valid + bad = all, for each model
    table = re.findall(r"^\| (right, all 60|right, the 52 valid requests|of them, the 20 `place_order`|right, the 8 bad requests) \| (\d+) \| (\d+) \|$", TEXT, flags=re.M)
    got = {name: (int(a), int(b)) for name, a, b in table}
    assert len(got) == 4
    for col in (0, 1):
        assert got["right, all 60"][col] == got["right, the 52 valid requests"][col] + got["right, the 8 bad requests"][col]
        assert got["of them, the 20 `place_order`"][col] <= got["right, the 52 valid requests"][col]
    assert got["right, all 60"] == (33, 49)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
