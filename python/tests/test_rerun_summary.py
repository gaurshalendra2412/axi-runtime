"""Checks python/axi/experiments/rerun_summary.py (the summary the rerun notebook prints for Tests 51 and 52), with no call to any model and no network:
  1. the figures it reads from a usage log (calls, dollars at list prices, prompt tokens, cached share, latency) against sums done here by hand on a small
     synthetic log;
  2. the split of an E-Commerce Bench usage log into agent calls and supplier-simulator calls, and the cumulative-by-day table of a Vending Bench run;
  3. that the printed report carries the saved figures of the pages next to the rerun's (read from docs/results), and that the command line runs end to end;
  4. that the module imports nothing that could reach a network."""
import io, json, os, re, sys, tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.experiments import rerun_summary as S  # noqa: E402

PI, PC, PO = 0.75e-6, 0.075e-6, 3.75e-6  # list prices per token, as on the pages


def usd(pt, cached, ct):
    return (pt - cached) * PI + cached * PC + ct * PO


# (pt, cached, ct, dt, truth_day, n_calls)
CALLS = [(1000, 0, 50, 2.0, 1, 1), (2000, 1000, 40, 3.0, 3, 2), (3000, 2000, 30, 4.0, 5, 1), (4000, 3000, 20, 5.0, 8, 3), (5000, 4000, 10, 6.0, 30, 1)]


def vrow(c):
    pt, cached, ct, dt, day, n = c
    return {"dt": dt, "pt": pt, "ct": ct, "cached": cached, "usd": usd(pt, cached, ct), "truth_day": day, "n_calls": n}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_usage_figures_against_sums_done_here():
    f = S.usage_figures([vrow(c) for c in CALLS])
    assert f["calls"] == 5 and f["prompt_tokens"] == 15000 and f["prompt_per_call"] == 3000 and f["max_prompt"] == 5000 and f["output_tokens"] == 150
    assert f["agent_usd"] == round(sum(usd(c[0], c[1], c[2]) for c in CALLS), 4)
    assert f["cached_share"] == round(10000 / 15000, 3)
    assert f["latency_s"] == [4.0, 4.0, 6.0, 6]  # mean, median, nearest-rank p90, max
    assert S.usage_figures([])["calls"] == 0 and S.p90([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 9
    print("PASS test_usage_figures_against_sums_done_here")


def test_ecom_split_and_vending_cumulative():
    with tempfile.TemporaryDirectory() as d:
        rows = [dict(vrow(c), agent=True) for c in CALLS] + [{"dt": 1.0, "pt": 500, "ct": 100, "cached": 0, "usd": usd(500, 0, 100), "agent": False}] * 2
        write_jsonl(os.path.join(d, "u.jsonl"), rows)
        json.dump({"arm": "A", "wall_s": 61.4, "termination": "env_completed", "final_day": 60, "final_balance": 123456.78}, open(os.path.join(d, "s.json"), "w"))
        e = S.ecom_arm(os.path.join(d, "u.jsonl"), os.path.join(d, "s.json"))
        assert e["calls"] == 5 and e["supplier_calls"] == 2 and e["supplier_usd"] == round(2 * usd(500, 0, 100), 4)
        assert e["termination"] == "env_completed" and e["final_balance"] == 123456.78 and e["wall_s"] == 61
        assert e["final_day"] == 60
        run = os.path.join(d, "run"); os.mkdir(run)
        write_jsonl(os.path.join(run, "usage.jsonl"), [vrow(c) for c in CALLS])
        json.dump({"outcome": "simulation_ended", "days_operated": 30, "final_balance": 2048.08, "wall_s": 99.6}, open(os.path.join(run, "result.json"), "w"))
        v = S.vending_arm(run)
        assert v["calls"] == 5 and v["tool_calls_requested"] == 8 and v["outcome"] == "simulation_ended" and v["days"] == 30 and v["wall_s"] == 100
        by_day = {d_: (u, n) for d_, u, n in v["cumulative"]}
        assert [by_day[x][1] for x in S.CHECKPOINTS] == [3, 4, 4, 4, 4, 5]  # calls made by day 5, 10, 15, 20, 25, 30
        assert by_day[30][0] == round(sum(usd(c[0], c[1], c[2]) for c in CALLS), 3) and by_day[5][0] == round(sum(usd(c[0], c[1], c[2]) for c in CALLS[:3]), 3)
    print("PASS test_ecom_split_and_vending_cumulative")


def test_report_carries_the_saved_figures_and_the_command_line_runs():
    ecom = json.load(open(S.SAVED["ecom"], encoding="utf-8"))
    vend = json.load(open(S.SAVED["vending"], encoding="utf-8"))
    mine = {"calls": 10, "agent_usd": 0.5, "prompt_tokens": 1000, "prompt_per_call": 100, "max_prompt": 200, "cached_share": 0.5, "output_tokens": 20,
            "supplier_usd": 0.1, "latency_s": [1.0, 1.0, 1.0, 2], "wall_s": 5, "final_balance": 1.0, "termination": "x", "cumulative": [[d, 0.1 * i, i] for i, d in enumerate(S.CHECKPOINTS)],
            "days": 30, "outcome": "simulation_ended"}
    text = S.report("ecom", mine, mine)
    for s in ("{:,}".format(ecom["arms"]["B"]["calls"]), "{:,}".format(ecom["arms"]["A"]["calls"]), "19,392,451", "3,536,752", "env_completed"):
        assert s in text, s
    assert "| agent model calls | 10 | 10 | 1.00 | 311 | 242 | 0.78 |" in text
    for seed, calls in (("1", (261, 154)), ("2", (317, 102))):
        t = S.report("vending", mine, mine, seed)
        assert "| agent model calls | 10 | 10 | 1.00 | %d | %d | %s |" % (calls[0], calls[1], "%.2f" % (calls[1] / calls[0])) in t and "seed %s" % seed in t
        saved_b = vend["seeds"][seed]["B"]["cumulative"]
        assert "$%.3f (%d)" % (saved_b[-1][1], saved_b[-1][2]) in t
    with tempfile.TemporaryDirectory() as d:
        for arm in "BA":
            os.mkdir(os.path.join(d, arm))
            write_jsonl(os.path.join(d, arm, "usage.jsonl"), [vrow(c) for c in CALLS])
        out = os.path.join(d, "figures.json")
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert S.main(["vending", "--seed", "1", "--b", os.path.join(d, "B"), "--a", os.path.join(d, "A"), "--json", out]) == 0
        assert "Test 52, Vending Bench, seed 1" in buf.getvalue() and set(json.load(open(out))) == {"A", "B"}
        write_jsonl(os.path.join(d, "bu.jsonl"), [dict(vrow(c), agent=True) for c in CALLS])
        write_jsonl(os.path.join(d, "au.jsonl"), [dict(vrow(c), agent=True) for c in CALLS])
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert S.main(["ecom", "--b-usage", os.path.join(d, "bu.jsonl"), "--a-usage", os.path.join(d, "au.jsonl")]) == 0
        assert "Test 51, E-Commerce Bench" in buf.getvalue()
    print("PASS test_report_carries_the_saved_figures_and_the_command_line_runs")


def test_short_runs_say_so_and_leave_days_not_reached_empty():
    """A short check (QUICK) must not read as a full run: the report says how many days were covered and leaves later days empty."""
    with tempfile.TemporaryDirectory() as d:
        # E-Commerce Bench rows carry the simulated day; a row without it takes the day of the call before
        rows = [{"dt": 1.0, "pt": 1000, "ct": 10, "cached": 0, "usd": 0.5, "agent": True, "day": 3},
                {"dt": 1.0, "pt": 1000, "ct": 10, "cached": 0, "usd": 0.25, "agent": True},
                {"dt": 1.0, "pt": 1000, "ct": 10, "cached": 0, "usd": 0.125, "agent": True, "day": 12},
                {"dt": 1.0, "pt": 500, "ct": 10, "cached": 0, "usd": 9.0, "agent": False, "day": 12}]
        write_jsonl(os.path.join(d, "u.jsonl"), rows)
        e = S.ecom_arm(os.path.join(d, "u.jsonl"))
        assert e["cumulative"][0] == [10, 0.75, 2] and e["cumulative"][1] == [20, 0.875, 3] and e["cumulative"][-1] == [60, 0.875, 3]  # supplier call (9.0) not counted
        b = dict(e, final_day=10)
        a = dict(e, final_day=10)
        text = S.report("ecom", b, a)
        assert "your runs covered 10 (B) and 10 (A) simulated days" in text and "all 60" in text
        assert "| 10 | $0.750 (2) | $0.750 (2) | 1.00 |" in text and "| 20 | - | - |  |" in text
        # a full run carries no note
        full = S.report("ecom", dict(e, final_day=60), dict(e, final_day=60))
        assert "not like for like" not in full
        v = {"cumulative": [[x, 0.1, 1] for x in S.CHECKPOINTS], "days": 5}
        vt = S.report("vending", v, v, 1)
        assert "your runs covered 5 (B) and 5 (A) simulated days" in vt and "| 5 | $0.100 (1) | $0.100 (1) | 1.00 |" in vt and "| 10 | - | - |  |" in vt
    print("PASS test_short_runs_say_so_and_leave_days_not_reached_empty")


def test_module_reaches_no_network():
    src = open(S.__file__, encoding="utf-8").read()
    imported = set(re.findall(r"^(?:import|from)\s+([A-Za-z_][\w.]*)", src, flags=re.M)) | {m.strip() for line in re.findall(r"^import (.+)$", src, flags=re.M) for m in line.split(",")}
    assert not ({"requests", "httpx", "urllib", "urllib3", "socket", "http", "openai", "aiohttp", "anthropic"} & {x.split(".")[0] for x in imported}), imported
    print("PASS test_module_reaches_no_network")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
