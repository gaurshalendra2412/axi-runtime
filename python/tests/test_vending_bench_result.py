"""Checks the saved result of Test 52 (docs/VENDING_BENCH_PAIR.md, docs/results/vending_bench_pair.json), with no call to any model and no network:
  1. the saved file and the runner that ran (hashes);
  2. per seed, the ratios, per-call and per-tool-result figures, repeat-read rates and refusal rates, and the sums over both seeds, recounted below from the
     figures the file holds;
  3. the cumulative tables against the totals;
  4. that the page carries those figures (every table row is rebuilt here from the file and looked up in the page), that nothing above its line changed
     (the plan and its addendum as committed), and that the wording rules hold."""
import hashlib, json, os
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "..", "docs")
FILE = os.path.join(DOCS, "results", "vending_bench_pair.json")
PAGE = os.path.join(DOCS, "VENDING_BENCH_PAIR.md")
RUNNER = os.path.join(HERE, "..", "axi", "experiments", "axi_vending_arm.py")
SHA = "ac013687b0fbf92e0e984d7cba62a3933fa79aa1ca25fd0a39c0ec2ad05ed9a1"
PLAN_SHA = "15c15c694ac6be33ddc3ec6ea5d3d908022567544fa3303d9dcc3c4bde97be43"  # the page above its Result line, as committed: the plan and the seed-2 addendum as written before the runs, under the repository header
RUNNER_SHA = "0d6da4e9bc96c9a23aa45bdc9643718cb222eab4929e78a83e6b56a9c9cb6119"

R = json.load(open(FILE, encoding="utf-8"))
S = R["seeds"]
page = open(PAGE, encoding="utf-8").read()
above, below = page.split("\n---\n\n## Result (4 Dec 2026", 1)


def rnd(x, n=2):
    return Decimal(repr(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)


def s(x):
    return str(x)


def test_files_are_the_saved_ones():
    assert hashlib.sha256(open(FILE, "rb").read()).hexdigest() == SHA
    raw = open(RUNNER, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == RUNNER_SHA == R["runner"]["sha256"] and len(raw) == 18461 == R["runner"]["bytes"]
    for seed in ("1", "2"):
        for arm in ("B", "A"):
            x = S[seed][arm]
            assert x["outcome"] == "simulation_ended" and x["days"] == 30
            assert round(x["prompt_tokens"] / x["calls"]) == x["prompt_per_call"], (seed, arm, x["prompt_tokens"] / x["calls"])
            assert x["refused"] == sum(k[2] for k in x["refusal_kinds"])
            n, d = x["balance_equal"].split(" of ") if " of " in x["balance_equal"] else x["balance_equal"].split("/")
            assert n == d  # the balance in the prompt equalled the simulator's at every call
    print("PASS test_files_are_the_saved_ones")


def test_per_seed_ratios():
    want = {"1": dict(usd=("0.52", 48), calls=("0.59", 41), per_call=("0.88", 12), per_tool=("0.48", "2.1"), pt="0.50", ptc="0.84", wall="0.65", reads=("0.80", 20), tpc=("1.54", "2.82"), tools="1.08"),
            "2": dict(usd=("0.26", 74), calls=("0.32", 68), per_call=("0.80", 20), per_tool=("0.34", "2.9"), pt="0.23", ptc="0.72", wall="0.30", reads=("0.56", 44), tpc=("1.28", "3.02"), tools="0.76")}
    for seed, w in want.items():
        B, A = S[seed]["B"], S[seed]["A"]
        assert s(rnd(A["agent_usd"] / B["agent_usd"])) == w["usd"][0] and round(100 * (1 - A["agent_usd"] / B["agent_usd"])) == w["usd"][1]
        assert s(rnd(A["calls"] / B["calls"])) == w["calls"][0] and round(100 * (1 - A["calls"] / B["calls"])) == w["calls"][1]
        pc = (A["agent_usd"] / A["calls"]) / (B["agent_usd"] / B["calls"])
        assert s(rnd(pc)) == w["per_call"][0] and round(100 * (1 - pc)) == w["per_call"][1]
        pt = (A["agent_usd"] / A["tool_results"]) / (B["agent_usd"] / B["tool_results"])
        assert s(rnd(pt)) == w["per_tool"][0] and s(rnd(1 / pt, 1)) == w["per_tool"][1]
        assert s(rnd(A["tool_results"] / B["tool_results"])) == w["tools"]
        assert s(rnd(A["prompt_tokens"] / B["prompt_tokens"])) == w["pt"] and s(rnd(A["prompt_per_call"] / B["prompt_per_call"])) == w["ptc"]
        assert s(rnd(A["wall_s"] / B["wall_s"])) == w["wall"]
        assert s(rnd(A["state_reads"] / B["state_reads"])) == w["reads"][0] and round(100 * (1 - A["state_reads"] / B["state_reads"])) == w["reads"][1]
        assert (s(rnd(B["tool_results"] / B["calls"])), s(rnd(A["tool_results"] / A["calls"]))) == w["tpc"]
        assert A["agent_usd"] < B["agent_usd"] and A["calls"] < B["calls"]  # on both seeds
    assert [S["1"][a]["state_reads"] for a in "BA"] == [115, 92] and [S["2"][a]["state_reads"] for a in "BA"] == [128, 72]
    assert [s(rnd(S["1"][a]["state_reads"] / 30)) for a in "BA"] == ["3.83", "3.07"] and [s(rnd(S["2"][a]["state_reads"] / 30)) for a in "BA"] == ["4.27", "2.40"]
    assert [(S[k][a]["refused"], S[k][a]["tool_results"]) for k in "12" for a in "BA"] == [(6, 401), (11, 435), (2, 405), (4, 308)]
    assert [s(rnd(100 * S[k][a]["refused"] / S[k][a]["tool_results"], 1)) for k in "12" for a in "BA"] == ["1.5", "2.5", "0.5", "1.3"]
    cat = sum(k[2] for sd in "12" for k in S[sd]["A"]["refusal_kinds"] if k[1].startswith("Supply product ids"))
    assert cat == 12 and sum(S[sd]["A"]["refused"] for sd in "12") == 15 and sum(S[sd]["B"]["refused"] for sd in "12") == 8
    assert all(k[1].startswith("Order refused") for sd in "12" for k in S[sd]["B"]["refusal_kinds"])  # all of B's eight were insufficient-funds refusals
    assert round(S["1"]["A"]["final_balance"] - S["1"]["B"]["final_balance"], 2) == 1080.85 and round(S["2"]["B"]["final_balance"] - S["2"]["A"]["final_balance"], 2) == 495.34
    print("PASS test_per_seed_ratios")


def test_sums_over_both_seeds():
    tot = lambda arm, key: sum(S[k][arm][key] for k in "12")
    ub, ua = tot("B", "agent_usd"), tot("A", "agent_usd")
    assert (round(ub, 4), round(ua, 4)) == (4.311, 1.6185) and s(rnd(ua / ub, 3)) == "0.375" and s(rnd(ub / ua, 1)) == "2.7"
    assert (tot("B", "calls"), tot("A", "calls")) == (578, 256)
    pb, pa = tot("B", "prompt_tokens"), tot("A", "prompt_tokens")
    assert (pb, pa) == (9085497, 3189770) and s(rnd(pa / pb)) == "0.35" and s(rnd(pb / pa, 1)) == "2.8"
    assert (tot("B", "tool_results"), tot("A", "tool_results")) == (806, 743)
    d = lambda k, a: S[k][a]["cumulative"][5][1] - S[k][a]["cumulative"][1][1]  # day 10 to day 30
    assert (s(rnd(d("1", "A") / d("1", "B"))), s(rnd(d("2", "A") / d("2", "B")))) == ("0.47", "0.21")
    nc = lambda k, a: S[k][a]["prompt_tokens"] * 0.75 / 1e6 + S[k][a]["output_tokens"] * 3.75 / 1e6
    assert [s(rnd(nc(k, a))) for k in "12" for a in "BA"] == ["3.13", "1.59", "3.78", "0.89"]
    assert [round(S[k][a]["agent_usd"], 2) for k in "12" for a in "BA"] == [1.95, 1.01, 2.36, 0.61]
    assert R["spend_usd_list"] == {"seed1": {"B": 1.95, "A": 1.01}, "seed2": {"B": 2.36, "A": 0.61}, "smoke_test": 0.11}
    assert s(rnd(1.95 + 1.01)) == "2.96" and s(rnd(2.36 + 0.61)) == "2.97"
    print("PASS test_sums_over_both_seeds")


def test_cumulative_tables():
    for k in ("1", "2"):
        for a in ("B", "A"):
            x = S[k][a]
            c = x["cumulative"]
            assert [r[0] for r in c] == [5, 10, 15, 20, 25, 30]
            assert c[-1][2] == x["calls"] and abs(c[-1][1] - x["agent_usd"]) < 0.0006
            assert all(c[i][1] < c[i + 1][1] and c[i][2] < c[i + 1][2] for i in range(5))
    cr = lambda k: [s(rnd(S[k]["A"]["cumulative"][i][1] / S[k]["B"]["cumulative"][i][1])) for i in range(6)]
    assert cr("1") == ["1.82", "0.66", "0.53", "0.53", "0.53", "0.52"] and cr("2") == ["0.75", "0.40", "0.32", "0.30", "0.28", "0.26"]
    print("PASS test_cumulative_tables")


def test_page_carries_the_figures():
    for t in ("**$1.0071 against $1.9498 on seed 1 (48 % fewer) and $0.6114 against $2.3612 on seed 2 (74 % fewer)**", "$1.619 against $4.311 summed over the two seeds (2.7 times fewer)",
              "2.8 times fewer prompt tokens in total (3.19 million against 9.09 million)", "41 % and 68 % fewer model calls", "0.65 and 0.30 of the benchmark agent's wall time",
              "20 % and 44 % fewer repeat state reads per simulated day", "2.1 and 2.9 times less per tool result executed", "(outcome `simulation_ended`)",
              "agent dollars $4.311 for B and $1.619 for A (0.375, 2.7 times less); model calls 578 against 256; prompt tokens 9,085,497 against 3,189,770 (0.35, 2.8 times fewer); tool results executed 806 against 743",
              "A's mean was 0.84 and 0.72 of B's; the totals were 2.0 and 4.3 times fewer", "48 % and 74 % lower", "by 20 % and 44 %", "(11 against 6, 4 against 2)",
              "A ended 1,080.85 higher on seed 1 and B 495.34 higher on seed 2", "by day 30 of a run the host's cumulative dollars were 0.52 (seed 1) and 0.26 (seed 2)",
              "from day 10 to day 30 they were 0.47 and 0.21 of it", "(13,285 and 11,215 on average)", "The host's call was 12 % and 20 % cheaper",
              "(2.82 and 3.02) against 1.54 and 1.28", "154 and 102 calls against 261 and 317", "(3.07 and 2.40 reads per simulated day against 3.83 and 4.27)",
              "B 6 of 401 and 2 of 405, A 11 of 435 and 4 of 308", "Twelve of A's 15", "(97 and 90 tokens against 48 and 41)", "(mean 3.3 against 3.0 s, and 3.7 against 3.9 s)",
              "(3,128.93 against 2,048.08)", "(2,785.44 against 2,290.10)", "(1.82 at day 5)", "(0.75 at day 5)", "at 0.26, below the range the addendum gave",
              "$3.13 (B) against $1.59 (A) on seed 1 and $3.78 against $0.89 on seed 2", "seed 1 $2.96 (B $1.95, A $1.01), seed 2 $2.97 (B $2.36, A $0.61), smoke test about $0.11",
              "[Test 51](ECOM_COST_PAIR.md)", "(42.6 % and 42.3 % on seed 1, 42.2 % and 36.4 % on seed 2)"):
        assert t in below, t
    d4 = lambda x: "$%.4f" % x
    B1, A1, B2, A2 = S["1"]["B"], S["1"]["A"], S["2"]["B"], S["2"]["A"]
    seedrow = lambda label, fb, fa, fr: ("| %s | %s | %s | %s | %s | %s | %s |" % (label, fb(B1), fa(A1), fr(B1, A1), fb(B2), fa(A2), fr(B2, A2))).replace("  ", " ")  # an empty cell is "| |"
    na = lambda b, a: ""
    rows = [
        seedrow("Agent model calls", lambda x: "%d" % x["calls"], lambda x: "%d" % x["calls"], lambda b, a: s(rnd(a["calls"] / b["calls"]))),
        seedrow("**Agent dollars**", lambda x: d4(x["agent_usd"]), lambda x: "**%s**" % d4(x["agent_usd"]), lambda b, a: "**%s**" % rnd(a["agent_usd"] / b["agent_usd"])),
        seedrow("Dollars per model call", lambda x: "$%s" % rnd(x["agent_usd"] / x["calls"], 5), lambda x: "$%s" % rnd(x["agent_usd"] / x["calls"], 5),
                lambda b, a: s(rnd((a["agent_usd"] / a["calls"]) / (b["agent_usd"] / b["calls"])))),
        seedrow("Tool results executed", lambda x: "%d" % x["tool_results"], lambda x: "%d" % x["tool_results"], lambda b, a: s(rnd(a["tool_results"] / b["tool_results"]))),
        seedrow("Tool results per model call", lambda x: s(rnd(x["tool_results"] / x["calls"])), lambda x: s(rnd(x["tool_results"] / x["calls"])), na),
        seedrow("**Dollars per tool result**", lambda x: "$%s" % rnd(x["agent_usd"] / x["tool_results"], 5), lambda x: "**$%s**" % rnd(x["agent_usd"] / x["tool_results"], 5),
                lambda b, a: "**%s**" % rnd((a["agent_usd"] / a["tool_results"]) / (b["agent_usd"] / b["tool_results"]))),
        seedrow("**Prompt tokens, total**", lambda x: "{:,}".format(x["prompt_tokens"]), lambda x: "**{:,}**".format(x["prompt_tokens"]), lambda b, a: "**%s**" % rnd(a["prompt_tokens"] / b["prompt_tokens"])),
        seedrow("Prompt tokens per call, mean", lambda x: "{:,}".format(x["prompt_per_call"]), lambda x: "{:,}".format(x["prompt_per_call"]), lambda b, a: s(rnd(a["prompt_per_call"] / b["prompt_per_call"]))),
        seedrow("Largest single prompt", lambda x: "{:,}".format(x["max_prompt"]), lambda x: "{:,}".format(x["max_prompt"]), na),
        seedrow("Cached share of prompt tokens", lambda x: "%s %%" % rnd(100 * x["cached_share"], 1), lambda x: "%s %%" % rnd(100 * x["cached_share"], 1), na),
        seedrow("Output tokens per call", lambda x: "%d" % round(x["output_tokens"] / x["calls"]), lambda x: "%d" % round(x["output_tokens"] / x["calls"]), na),
        seedrow("Latency per call, mean / median / p90 / max (s)", lambda x: " / ".join("%.1f" % v for v in x["latency_s"]), lambda x: " / ".join("%.1f" % v for v in x["latency_s"]), na),
        seedrow("Wall time (s)", lambda x: "{:,}".format(x["wall_s"]), lambda x: "{:,}".format(x["wall_s"]), lambda b, a: s(rnd(a["wall_s"] / b["wall_s"]))),
        seedrow("Final balance (start 1,500)", lambda x: "{:,.2f}".format(x["final_balance"]), lambda x: "{:,.2f}".format(x["final_balance"]), na),
        seedrow("Refused or failed tool results", lambda x: "%d (%s %%)" % (x["refused"], rnd(100 * x["refused"] / x["tool_results"], 1)), lambda x: "%d (%s %%)" % (x["refused"], rnd(100 * x["refused"] / x["tool_results"], 1)), na),
        seedrow("State reads (status, depot, machines, reminders) per simulated day", lambda x: s(rnd(x["state_reads"] / 30)), lambda x: s(rnd(x["state_reads"] / 30)), lambda b, a: s(rnd(a["state_reads"] / b["state_reads"]))),
        seedrow("Balance in the prompt equal to the true balance", lambda x: x["balance_equal"].replace("/", " of ") + (" calls" if x is B1 else ""), lambda x: x["balance_equal"].replace("/", " of "), na),  # the page writes "calls" once
    ]
    for r in rows:
        assert r in below, r
    for i, day in enumerate((5, 10, 15, 20, 25, 30)):
        cell = lambda k, a: "$%.3f (%d)" % (S[k][a]["cumulative"][i][1], S[k][a]["cumulative"][i][2])
        ratio = lambda k: s(rnd(S[k]["A"]["cumulative"][i][1] / S[k]["B"]["cumulative"][i][1]))
        r = "| %d | %s | %s | %s | %s | %s | %s |" % (day, cell("1", "B"), cell("1", "A"), ratio("1"), cell("2", "B"), cell("2", "A"), ratio("2"))
        assert r in below, r
    print("PASS test_page_carries_the_figures")


def test_nothing_above_the_line_changed_and_wording_rules():
    assert hashlib.sha256(above.encode("utf-8")).hexdigest() == PLAN_SHA
    assert R["plan_sha256_as_written"] in above and R["addendum_sha256_as_written"] in above  # the files as written, named in the page header
    for bad in ("proven", "open source", "open-source", "prototype", "blueprint", "sketch", "not a product"):
        assert bad not in page.lower(), bad
    assert "host-side layer" in below and "Rajnish Choubey" in above and "Rajnish Choubey" in below
    print("PASS test_nothing_above_the_line_changed_and_wording_rules")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
