"""Checks the saved result of Test 51 (docs/ECOM_COST_PAIR.md, docs/results/ecom_cost_pair.json), with no call to any model and no network:
  1. the saved file and the runner that ran (hashes);
  2. the totals, ratios, per-call and per-tool-result figures and the no-cache arithmetic, recounted below from the figures the file holds;
  3. the quarter and cumulative tables against those totals;
  4. that the page carries those figures (every table row is rebuilt here from the file and looked up in the page), that nothing above its line changed
     (the plan as committed), and that the wording rules hold.
Not recounted here, because the per-call rows stay in the Colab session: the tool counts, the balance-gap counts and the hung-call detail on the page
(the page says so)."""
import hashlib, json, os
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "..", "docs")
FILE = os.path.join(DOCS, "results", "ecom_cost_pair.json")
PAGE = os.path.join(DOCS, "ECOM_COST_PAIR.md")
RUNNER = os.path.join(HERE, "..", "axi", "experiments", "axi_ecom_arm.py")
SHA = "a7941e6e03ff0b9d576e02c526ad3c3aef82d36715a63b8c0ce9c8b4fde7cc28"
PLAN_SHA = "146a0565e6c9b21e3e2b7ddf3a12bdb26f2ff1f645f78aeaaa1709408fc08790"  # the page above its Result line, as committed: the plan as written before the run, under the repository header
RUNNER_SHA = "061839dcb4d755cec9bc3b2759ee09f5ccdc30299ab3a8e15b437d63264c421f"
PLAN_FILE_SHA = "74e3e7031c11a70a2b68561520f25533df5acd10b41666768caca795498f7ecf"  # the plan file as first written, named in the page header

R = json.load(open(FILE, encoding="utf-8"))
B, A = R["arms"]["B"], R["arms"]["A"]
page = open(PAGE, encoding="utf-8").read()
above, below = page.split("\n---\n\n## Result (4 Dec 2026", 1)


def rnd(x, n=2):
    return Decimal(repr(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)


def test_files_are_the_saved_ones():
    assert hashlib.sha256(open(FILE, "rb").read()).hexdigest() == SHA
    raw = open(RUNNER, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == RUNNER_SHA == R["runner"]["sha256"] and len(raw) == 15924 == R["runner"]["bytes"]
    assert R["termination"] == {"B": "env_completed", "A": "env_completed"}
    print("PASS test_files_are_the_saved_ones")


def test_totals_recounted():
    for a in (B, A):
        assert round(a["prompt_tokens"] / a["calls"]) == a["prompt_per_call"], (a["prompt_tokens"] / a["calls"], a["prompt_per_call"])
    assert (B["calls"], A["calls"]) == (311, 242) and rnd(A["calls"] / B["calls"]) == Decimal("0.78") and rnd(1 - A["calls"] / B["calls"], 2) == Decimal("0.22")
    assert rnd(A["agent_usd"] / B["agent_usd"]) == Decimal("0.68") and rnd(1 - A["agent_usd"] / B["agent_usd"], 3) == Decimal("0.318")
    assert rnd(B["agent_usd"] / A["agent_usd"]) == Decimal("1.47")
    assert rnd(A["prompt_tokens"] / B["prompt_tokens"]) == Decimal("0.18") and rnd(B["prompt_tokens"] / A["prompt_tokens"], 1) == Decimal("5.5")
    assert rnd(A["prompt_per_call"] / B["prompt_per_call"]) == Decimal("0.23") and rnd(B["prompt_per_call"] / A["prompt_per_call"], 1) == Decimal("4.3")
    assert (rnd(B["agent_usd"] / B["calls"], 5), rnd(A["agent_usd"] / A["calls"], 5)) == (Decimal("0.00658"), Decimal("0.00577"))
    assert rnd((A["agent_usd"] / A["calls"]) / (B["agent_usd"] / B["calls"])) == Decimal("0.88")
    assert (rnd(B["agent_usd"] / B["tool_results"], 5), rnd(A["agent_usd"] / A["tool_results"], 5)) == (Decimal("0.00636"), Decimal("0.00264"))
    assert rnd((A["agent_usd"] / A["tool_results"]) / (B["agent_usd"] / B["tool_results"])) == Decimal("0.42")
    assert rnd((B["agent_usd"] / B["tool_results"]) / (A["agent_usd"] / A["tool_results"]), 1) == Decimal("2.4")
    assert (rnd(B["tool_results"] / B["calls"]), rnd(A["tool_results"] / A["calls"])) == (Decimal("1.04"), Decimal("2.18"))
    assert (round(B["output_tokens"] / B["calls"]), round(A["output_tokens"] / A["calls"])) == (30, 73) and rnd(A["output_tokens"] / B["output_tokens"]) == Decimal("1.89")
    tb, ta = B["agent_usd"] + B["supplier_usd"], A["agent_usd"] + A["supplier_usd"]
    assert (rnd(tb, 4), rnd(ta, 4)) == (Decimal("2.2856"), Decimal("1.8598")) and rnd(ta / tb) == Decimal("0.81") and rnd(1 - ta / tb, 3) == Decimal("0.186")
    assert rnd(A["supplier_usd"] / B["supplier_usd"]) == Decimal("1.94") and B["supplier_calls"] == A["supplier_calls"] == 36
    nb = B["prompt_tokens"] * 0.75 / 1e6 + B["output_tokens"] * 3.75 / 1e6
    na = A["prompt_tokens"] * 0.75 / 1e6 + A["output_tokens"] * 3.75 / 1e6
    assert (rnd(nb), rnd(na), rnd(nb / na, 1)) == (Decimal("14.58"), Decimal("2.72"), Decimal("5.4"))
    assert rnd((1 - A["cached_share"]) * A["prompt_tokens"] * 0.75 / 1e6) == Decimal("1.18")
    assert rnd(A["final_balance"] / B["final_balance"] - 1, 3) == Decimal("0.015")
    # the hung call: the mean and wall time without it, from the saved latency rows (mean, median, p90, max)
    mean_wo = (A["latency_s"][0] * A["calls"] - A["latency_s"][3]) / (A["calls"] - 1)
    assert abs(mean_wo - 4.5) < 0.1 and abs((A["wall_s"] - A["latency_s"][3] + mean_wo) - 1700) < 20
    assert rnd(R["spend_registered_runs_usd"]["B"] + R["spend_registered_runs_usd"]["A"]) == Decimal("4.15")
    print("PASS test_totals_recounted")


def test_quarters_and_cumulative():
    q = R["quarters"]
    assert [x["days"] for x in q] == ["0-14", "15-29", "30-44", "45-60"]
    assert sum(x["B"]["calls"] for x in q) == B["calls"] and sum(x["A"]["calls"] for x in q) == A["calls"]
    assert all(x["A"]["usd_per_call"] < x["B"]["usd_per_call"] for x in q)
    cut = [1 - x["A"]["usd_per_call"] / x["B"]["usd_per_call"] for x in q[1:]]  # "from the second quarter on"
    assert 0.10 <= min(cut) < 0.11 and 0.18 <= max(cut) < 0.19
    assert (min(x["A"]["mean_prompt"] for x in q), max(x["A"]["mean_prompt"] for x in q)) == (13941, 15671)
    assert (min(x["B"]["mean_prompt"] for x in q), max(x["B"]["mean_prompt"] for x in q)) == (47064, 81847)
    assert (A["max_prompt"], B["max_prompt"]) == (43343, 102548)
    c = R["cumulative_agent_usd"]
    assert [x["day"] for x in c] == [10, 20, 30, 40, 50, 60]
    assert c[-1]["B"] == [round(B["agent_usd"], 3), B["calls"]] and c[-1]["A"] == [round(A["agent_usd"], 3), A["calls"]]
    assert all(c[i]["B"][0] < c[i + 1]["B"][0] and c[i]["A"][0] < c[i + 1]["A"][0] for i in range(5))
    assert [str(rnd(x["A"][0] / x["B"][0])) for x in c] == ["0.90", "0.77", "0.75", "0.70", "0.68", "0.68"]
    print("PASS test_quarters_and_cumulative")


def test_page_carries_the_figures():
    for s in ("**5.5 times fewer prompt tokens** than the benchmark's own agent (3,536,752 against 19,392,451)", "22 % fewer model calls (242 against 311)",
              "**32 % less on the agent side** at list prices ($1.3960 against $2.0469)", "stayed between 13,941 and 15,671 tokens in every quarter of the run",
              "ranged from 47,064 to 81,847 (largest single prompt 43,343 against 102,548)", "2.4 times less ($0.00264 against $0.00636)",
              "(termination `env_completed`)", "118,329.33 (host) and 116,545.79 (benchmark agent)",
              "about $14.58 for B and $2.72 for A, 5.4 times", "about $1.18 is uncached input", "Prompt tokens fell 5.5 times and agent dollars 1.47 times",
              "$0.00577 against $0.00658", "2.18 tool results per model call against 1.04", "($0.4638 against $0.2387", "($1.8598 against $2.2856)", "18.6 % lower",
              "17,550 output tokens in all against 9,294; about 73 per call against 30", "its mean was 4.3 times the host's", "$1.396 against $2.047, 31.8 % lower",
              "about 4.5 s and its wall time about 1,700 s", "Registered runs cost $4.15 at list prices (B $2.29, A $1.86)", "[Test 52](VENDING_BENCH_PAIR.md)",
              "15,671, 14,163, 14,173 and 13,941 tokens by quarter", "81,847, 51,262, 63,860, 47,064; peak 102,548"):
        assert s in below, s
    d4 = lambda x: "$%.4f" % x
    lat = lambda v: " / ".join(["%.1f" % x for x in v[:3]] + ["%g" % v[3]])  # mean, median, p90 to one decimal; the maximum as written
    rows = [
        "| Agent model calls | %d | %d | %s |" % (B["calls"], A["calls"], rnd(A["calls"] / B["calls"])),
        "| **Agent dollars** | %s | **%s** | **%s** |" % (d4(B["agent_usd"]), d4(A["agent_usd"]), rnd(A["agent_usd"] / B["agent_usd"])),
        "| Supplier-simulator dollars (36 calls each) | %s | %s | %s |" % (d4(B["supplier_usd"]), d4(A["supplier_usd"]), rnd(A["supplier_usd"] / B["supplier_usd"])),
        "| Total dollars, both | %s | %s | %s |" % (d4(B["agent_usd"] + B["supplier_usd"]), d4(A["agent_usd"] + A["supplier_usd"]), rnd((A["agent_usd"] + A["supplier_usd"]) / (B["agent_usd"] + B["supplier_usd"]))),
        "| **Prompt tokens, total** | {:,} | **{:,}** | **{} (5.5 times fewer)** |".format(B["prompt_tokens"], A["prompt_tokens"], rnd(A["prompt_tokens"] / B["prompt_tokens"])),
        "| Prompt tokens per call, mean | {:,} | {:,} | {} |".format(B["prompt_per_call"], A["prompt_per_call"], rnd(A["prompt_per_call"] / B["prompt_per_call"])),
        "| Largest single prompt | {:,} | {:,} | |".format(B["max_prompt"], A["max_prompt"]),
        "| Cached share of prompt tokens | %s %% | %s %% | |" % (rnd(100 * B["cached_share"], 1), rnd(100 * A["cached_share"], 1)),
        "| Output tokens (agent) | {:,} | {:,} | {} |".format(B["output_tokens"], A["output_tokens"], rnd(A["output_tokens"] / B["output_tokens"])),
        "| Agent dollars per model call | $%s | $%s | %s |" % (rnd(B["agent_usd"] / B["calls"], 5), rnd(A["agent_usd"] / A["calls"], 5), rnd((A["agent_usd"] / A["calls"]) / (B["agent_usd"] / B["calls"]))),
        "| Tool results executed | %d | %d | |" % (B["tool_results"], A["tool_results"]),
        "| Tool results per model call | %s | %s | |" % (rnd(B["tool_results"] / B["calls"]), rnd(A["tool_results"] / A["calls"])),
        "| **Agent dollars per tool result executed** | $%s | **$%s** | **%s** |" % (rnd(B["agent_usd"] / B["tool_results"], 5), rnd(A["agent_usd"] / A["tool_results"], 5), rnd((A["agent_usd"] / A["tool_results"]) / (B["agent_usd"] / B["tool_results"]))),
        "| Latency per call, mean / median / p90 / max (s) | %s | %s | |" % (lat(B["latency_s"]), lat(A["latency_s"])),
        "| Wall time (s) | {:,} | {:,} | |".format(B["wall_s"], A["wall_s"]),
        "| Final balance at day 60 | {:,.2f} | {:,.2f} | +{} % |".format(B["final_balance"], A["final_balance"], rnd(100 * (A["final_balance"] / B["final_balance"] - 1), 1)),
        "| Final score | %s | %s | |" % (B["score"], A["score"]),
    ]
    for r in rows:
        assert r in below, r
    for x in R["quarters"]:
        row = "| %s | %d | {:,} | %d %% | %.4f | %d | {:,} | %d %% | %.4f |".format(x["B"]["mean_prompt"], x["A"]["mean_prompt"]) % (
            x["days"], x["B"]["calls"], round(100 * x["B"]["cached"]), x["B"]["usd_per_call"], x["A"]["calls"], round(100 * x["A"]["cached"]), x["A"]["usd_per_call"])
        assert row in below, row
    for x in R["cumulative_agent_usd"]:
        row = "| %d | $%.3f (%d) | $%.3f (%d) | %s |" % (x["day"], x["B"][0], x["B"][1], x["A"][0], x["A"][1], rnd(x["A"][0] / x["B"][0]))
        assert row in below, row
    print("PASS test_page_carries_the_figures")


def test_nothing_above_the_line_changed_and_wording_rules():
    assert hashlib.sha256(above.encode("utf-8")).hexdigest() == PLAN_SHA
    assert PLAN_FILE_SHA in above and R["plan_sha256_as_written"] == PLAN_FILE_SHA  # the plan file as first written, named in the page header
    for bad in ("proven", "open source", "open-source", "prototype", "blueprint", "sketch", "not a product"):
        assert bad not in page.lower(), bad
    assert "host-side layer" in below and "Rajnish Choubey" in above and "Rajnish Choubey" in below
    print("PASS test_nothing_above_the_line_changed_and_wording_rules")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
