"""Checks the saved result of Test 49 (docs/TAU2_REST_RETAIL.md, docs/results/tau2_rest_retail.json), with no call to any model and no network:
  1. the saved file (hash);
  2. the totals, the two pairs and their sign-test p, recounted below with plain loops from the per-task rows the file holds;
  3. the pooled pair over the 114 base tasks, recounted from the rows here and the saved rows of Test 47 (docs/results/tau2_pilot.json);
  4. the 28 refusals: one per refusal in the rows, the class counts the page carries, and the gate's own matcher run on the messages short enough to be saved whole;
  5. that the page carries those figures, that nothing above its line was changed (the plan's text is still there word for word at the top), and that the wording rules hold."""
import hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
DOCS = os.path.join(HERE, "..", "..", "docs")
FILE = os.path.join(DOCS, "results", "tau2_rest_retail.json")
T47 = os.path.join(DOCS, "results", "tau2_pilot.json")
PAGE = os.path.join(DOCS, "TAU2_REST_RETAIL.md")
SHA = "f646b1a49e1e1a1294b9dada043f8d0ea56c2611d60f7f578a2c85978f347847"
PLAN_SHA = "b99bebbf9c30a9becfe5913da945ab9549d6c9bb63d33e88d0e91518b90d2678"  # the page as merged before the run (PR #45): everything above the Result line

R = json.load(open(FILE, encoding="utf-8"))
ROWS = R["rows"]
page = open(PAGE, encoding="utf-8").read()
below = page.split("## Result (3 Dec 2026", 1)[1]
above = page.split("## Result (3 Dec 2026", 1)[0]


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def test_file_is_the_saved_one():
    assert hashlib.sha256(open(FILE, "rb").read()).hexdigest() == SHA
    print("PASS test_file_is_the_saved_one")


def test_tasks_and_runs():
    assert len(ROWS) == 64 and [r["task"] for r in ROWS] == R["tasks"] and len(set(R["tasks"])) == 64
    assert len(R["judged_tasks"]) == 24 and set(R["judged_tasks"]) <= set(R["tasks"])
    ids = "0, 1, 2, 3, 4, 5, 7, 9, 10, 12, 15, 20, 24, 27, 28, 29, 31, 33, 34, 35, 37, 41, 43, 44, 45, 46, 48, 51, 54, 55, 57, 60, 61, 62, 67, 69, 72, 73, 75, 76, 77, 81, 82, 84, 87, 88, 90, 91, 92, 93, 94, 95, 96, 98, 99, 100, 101, 103, 106, 108, 109, 110, 111, 113"
    assert ", ".join(str(t) for t in R["tasks"]) == ids and ids in above  # the same list as the plan page
    assert all(r["B_reward"] in (0, 1) and r["A_reward"] in (0, 1) for r in ROWS)
    assert sum(r["A_fallbacks"] for r in ROWS) == 0
    print("PASS test_tasks_and_runs")


def test_totals_recounted():
    for arm in ("B", "A"):
        t = R["totals"][arm]
        p = sum(r[arm + "_prompt"] for r in ROWS); c = sum(r[arm + "_completion"] for r in ROWS)
        ca = sum(r[arm + "_cached"] for r in ROWS); n = sum(r[arm + "_calls"] for r in ROWS)
        passed = sum(1 for r in ROWS if r[arm + "_reward"] == 1)
        lst = (p * 0.75 + c * 3.75) / 1e6; cch = ((p - ca) * 0.75 + ca * 0.075 + c * 3.75) / 1e6
        assert (t["prompt"], t["completion"], t["cached"], t["calls"], t["passed"]) == (p, c, ca, n, passed)
        assert t["prompt_per_call"] == round(p / n) and t["cached_share"] == round(ca / p, 3)
        assert t["list_usd"] == round(lst, 2) and t["cached_usd"] == round(cch, 2)
        assert t["list_usd_per_pass"] == round(lst / passed, 4) and t["cached_usd_per_pass"] == round(cch / passed, 4)
    B, A = R["totals"]["B"], R["totals"]["A"]
    assert (B["passed"], A["passed"], B["calls"], A["calls"]) == (56, 56, 853, 870)
    assert (B["prompt"], A["prompt"], B["completion"], A["completion"]) == (5968812, 6056665, 307866, 439158)
    assert A["refusals"] == sum(r["A_refusals"] for r in ROWS) == 28
    assert R["user_simulator_both_arms"]["list_usd"] == round((sum(r["user_prompt_both"] for r in ROWS) * 0.75 + sum(r["user_completion_both"] for r in ROWS) * 3.75) / 1e6, 2) == 1.27
    print("PASS test_totals_recounted")


def pair(rs):
    ao = sum(1 for r in rs if r["A_reward"] == 1 and r["B_reward"] == 0)
    bo = sum(1 for r in rs if r["B_reward"] == 1 and r["A_reward"] == 0)
    both = sum(1 for r in rs if r["A_reward"] == 1 and r["B_reward"] == 1)
    return ao, bo, both, len(rs) - ao - bo - both


def test_pairs_and_pooled():
    judged = set(R["judged_tasks"])
    p64, p40 = pair(ROWS), pair([r for r in ROWS if r["task"] not in judged])
    assert p64 == (4, 4, 52, 4) and round(sign_p(*p64[:2]), 3) == 1.0
    assert p40 == (2, 4, 32, 2) and round(sign_p(*p40[:2]), 3) == 0.688
    for key, got in (("paired_64", p64), ("paired_40_no_judge", p40)):
        s = R[key]
        assert (s["A_only"], s["B_only"], s["both"], s["neither"]) == got
    t47 = json.load(open(T47, encoding="utf-8"))["rows"]
    b47 = {str(r["task"]): r["reward"] for r in t47["B"]}; a47 = {str(r["task"]): r["reward"] for r in t47["A"]}
    assert len(b47) == 50 and set(b47) == set(a47) and not (set(b47) & {str(t) for t in R["tasks"]})
    ao = sum(1 for t in b47 if a47[t] >= 1 and b47[t] < 1); bo = sum(1 for t in b47 if b47[t] >= 1 and a47[t] < 1)
    both = sum(1 for t in b47 if a47[t] >= 1 and b47[t] >= 1)
    pooled = (p64[0] + ao, p64[1] + bo, p64[2] + both)
    assert pooled == (6, 5, 94) and 114 - sum(pooled) == 9 and round(sign_p(6, 5), 3) == 1.0
    assert (pooled[0] + pooled[2], pooled[1] + pooled[2]) == (100, 99)
    pl = R["pooled_114_with_test47"]
    assert (pl["A_only"], pl["B_only"], pl["both"], pl["neither"], pl["A_passed"], pl["B_passed"]) == (6, 5, 94, 9, 100, 99)
    print("PASS test_pairs_and_pooled")


def test_refusals():
    from axi.experiments.tau2_retail_core import is_confirmation
    ref = R["refusals_of_A"]
    assert [x["n"] for x in ref] == list(range(1, 29))
    for r in ROWS:
        assert sum(1 for x in ref if x["task"] == r["task"]) == r["A_refusals"]
    assert all(x["tool"] for x in ref)
    cls = {c: sum(1 for x in ref if x["cls"] == c) for c in ("wrongly counted", "correct", "not decidable")}
    assert cls == {"wrongly counted": 22, "correct": 1, "not decidable": 5}
    assert sum(1 for x in ref if x["cause"].startswith("hedge")) == 10 and sum(1 for x in ref if x["cause"].startswith("yes used")) == 12
    assert R["refusal_classes"] == dict(wrongly_counted=22, correct=1, not_decidable=5, hedge_word=10, used_up=12)
    # the matcher's verdict in the file, on the messages that are whole (no ellipsis)
    whole = 0
    for x in ref:
        msg = x["customer_last_message_opening"]
        if "..." in msg.replace("Yeah...", ""):
            continue
        whole += 1
        assert is_confirmation(msg) == (x["matcher"] == "counted"), (x["n"], msg)
    assert whole >= 15
    print("PASS test_refusals")


def test_page_carries_the_figures():
    for s in ("56 (87.5 %)", "passed 100 and the benchmark's own agent (B) 99", "Of the 28, 22 fell on a message", "6 against 5", "p = 0.69", "6,056,665", "5,968,812", "6,962", "6,997",
              "$0.1105", "$0.1006", "28 calls in 19 runs", "78.6 %", "3.6 %", "17.9 %", "$6.19", "$5.63", "$1.27",
              "439,158", "307,866", "21 %", "63 %", "5,772,663", "5,821,828", "137,018", "87,853", "164 gated runs", "A passed 15, B 17", "A passed 41, B 39", "$0.49", "$0.07"):
        assert s in below, s
    assert "Five of the eight readings are yes (1, 2, 3, 4, 6); readings 5, 7 and 8 are no." in below
    assert below.count("| **YES** |") == 5 and below.count("| **NO** |") == 3
    assert below.count("\n| ") >= 100  # the tables: 64 tasks, 28 refusals, totals, pairs, readings
    for t in R["tasks"]:
        assert f"\n| {t} | " in below
    print("PASS test_page_carries_the_figures")


def test_nothing_above_the_line_changed_and_wording_rules():
    assert above.endswith("\n---\n\n")
    assert hashlib.sha256(above[: -len("\n---\n\n")].encode("utf-8")).hexdigest() == PLAN_SHA
    for bad in ("proven", "open source", "open-source", "prototype", "blueprint", "sketch", "not a product"):
        assert bad not in below.lower(), bad
    assert "host-side layer" in below and "Rajnish Choubey" in below
    print("PASS test_nothing_above_the_line_changed_and_wording_rules")


def test_split_by_refusal_and_cost_split():
    ref_tasks = {x["task"] for x in R["refusals_of_A"]}
    w = [r for r in ROWS if r["task"] in ref_tasks]; wo = [r for r in ROWS if r["task"] not in ref_tasks]
    assert (len(w), sum(r["A_reward"] for r in w), sum(r["B_reward"] for r in w)) == (19, 15, 17)
    assert (len(wo), sum(r["A_reward"] for r in wo), sum(r["B_reward"] for r in wo)) == (45, 41, 39)
    B, A = R["totals"]["B"], R["totals"]["A"]
    dp = (A["prompt"] - B["prompt"]) * 0.75 / 1e6; dc = (A["completion"] - B["completion"]) * 3.75 / 1e6
    assert round(dp, 2) == 0.07 and round(dc, 2) == 0.49 and round(A["list_usd"] - B["list_usd"], 2) == 0.56
    t47 = json.load(open(T47, encoding="utf-8"))["rows"]  # gated runs of Test 47 (G and A) with the fallback sent
    assert sum(r["fallbacks"] for arm in ("G", "A") for r in t47[arm]) == 0 and len(t47["G"]) + len(t47["A"]) == 100
    print("PASS test_split_by_refusal_and_cost_split")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
