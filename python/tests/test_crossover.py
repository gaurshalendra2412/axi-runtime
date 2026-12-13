"""Checks docs/COST_CROSSOVER.md and docs/img/cost-crossover.svg (made by python/axi/crossover.py) with no call to any model and no network:
  1. the page and the chart are what the generator prints from the saved result files now;
  2. the measured anchors (which step the kept chat last cost less on, the two totals, the exactness counts) and that the straight-line model reproduces the measured cost per step of both arms of the 400-step job;
  3. the tie solver against answers worked out by hand, and the calculator command;
  4. the retail numbers against docs/results/tau2_rest_retail.json, and the figures the page borrows from other pages against those pages;
  5. that every file the page points to exists, and that the wording rules hold."""
import io
import json
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import crossover as C  # noqa: E402
from axi import price_check as P  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DOCS = os.path.join(ROOT, "docs")
PAGE = os.path.join(DOCS, "COST_CROSSOVER.md")
CHART = os.path.join(DOCS, "img", "cost-crossover.svg")


def read(path):
    return open(path, encoding="utf-8", newline="").read()


def prices():
    return P.load("price_check.json")["prices"][C.PRICE_MODEL]


def test_the_page_and_the_chart_are_what_the_generator_prints_from_the_saved_files():
    assert read(PAGE) == C.render(), "docs/COST_CROSSOVER.md differs from `python3 axi/crossover.py page`"
    assert read(CHART) == C.svg(), "docs/img/cost-crossover.svg differs from `python3 axi/crossover.py svg`"
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main(["page"])
    assert buf.getvalue() == read(PAGE)
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main(["svg"])
    assert buf.getvalue() == read(CHART)


def test_the_commands_on_the_page_work_from_the_root_of_the_repository():
    run = lambda *a: subprocess.run([sys.executable, "-I", os.path.join("python", "axi", "crossover.py"), *a], cwd=ROOT, capture_output=True, text=True)
    r = run("page")
    assert r.returncode == 0 and r.stdout == read(PAGE), r.stderr[-400:]
    r = run("svg")
    assert r.returncode == 0 and r.stdout == read(CHART), r.stderr[-400:]
    r = run("calc", "--static", "350", "--growth", "500", "--rebuilt", "1300", "--kept-hit", "0.97", "--axi-hit", "0.0", "--kept-out", "34", "--axi-out", "145",
            "--prices", "0.75", "0.075", "3.75")
    assert r.returncode == 0 and "step from which the kept chat costs more: 29" in r.stdout, r.stdout + r.stderr[-400:]
    page = read(PAGE)
    assert "python3 python/axi/crossover.py page" in page and "python3 python/axi/crossover.py calc --static 350" in page
    assert "python3 axi/crossover.py" not in page and "python3 axi/crossover.py" not in open(os.path.join(ROOT, "python", "axi", "crossover.py"), encoding="utf-8").read()


def test_the_measured_anchors():
    pr = prices()
    m = C.measured(pr)
    k, a, c = m["kept"], m["axi"], m["cold"]
    assert len(k) == len(a) == 400 and len(c) == 390
    cheaper = [i + 1 for i in range(400) if k[i] <= a[i]]
    assert max(cheaper) == 3 and len(cheaper) == 2 and sum(1 for i in range(400) if k[i] > a[i]) == 398
    assert round(sum(k), 2) == 3.85 and round(sum(a), 4) == 0.5711
    assert sum(1 for x in m["K"] if x["exact"]) == 260 and sum(1 for x in m["A"] if x["exact"]) == 400
    assert next(i + 1 for i, x in enumerate(m["K"]) if not x["exact"]) == 191
    assert next(i for i, x in enumerate(m["K"]) if x["cache_tokens"] > 0) == 28
    assert sum(x["cache_tokens"] for x in m["A"]) == 0
    p = C.params()
    assert round(100 * p["kept_hit"], 1) == 97.0
    # the page's own prices are the typed ones
    assert (pr["input"], pr["cached"], pr["output"]) == (0.75, 0.075, 3.75)


def test_the_straight_line_model_reproduces_the_measured_cost_per_step_of_both_arms():
    pr = prices()
    p = C.params()
    m = C.measured(pr)
    kept_measured = sum(m["kept"]) / 400
    axi_measured = sum(m["axi"]) / 400
    kept_model = C.job_average(400, p, p["kept_hit"], pr)
    axi_model = C.axi_average(400, p, pr)
    assert abs(kept_model / kept_measured - 1) < 0.02, (kept_model, kept_measured)      # $0.0096 against $0.0096
    assert abs(axi_model / axi_measured - 1) < 0.03, (axi_model, axi_measured)          # $0.0014 against $0.0014
    # the fitted line is the least-squares line: the residuals of the measured prompts sum to zero
    K, A, _ = C.rows()
    for rows_, (s, g) in ((K, (p["static"], p["growth"])), (A, (p["axi_static"], p["axi_growth"]))):
        res = [r["prompt_tokens"] - (s + g * (i + 1)) for i, r in enumerate(rows_)]
        assert abs(sum(res)) < 1e-6 * len(res) * 1e3
    # the ties the page states
    ties = {name: (C.tie_step(p, p["kept_hit"] if h is None else h, pr), C.tie_job(p, p["kept_hit"] if h is None else h, pr)) for name, h in C.CONDITIONS}
    assert list(ties.values()) == [(23, 45), (6, 10), (3, 5), (3, 4)], ties
    sonnet = P.load("price_check.json")["prices"]["Claude Sonnet 5.5"]
    assert [C.tie_step(p, p["kept_hit"] if h is None else h, sonnet) for _, h in C.CONDITIONS] == [39, 6, 3, 3]
    # a warmer cache can only move the tie later, a colder one earlier
    steps = [C.tie_step(p, h, pr) for h in (0.0, 0.18, 0.58, 0.97)]
    assert steps == sorted(steps)
    # and the kept chat's whole job is dearer from the job length found, and not before it
    for h in (0.0, 0.58, 0.97):
        n = C.tie_job(p, h, pr)
        before = sum(C.kept_step(i, p, h, pr) - C.axi_step(p, pr, i) for i in range(1, n))
        upto = before + C.kept_step(n, p, h, pr) - C.axi_step(p, pr, n)
        assert before <= 0 < upto


def test_the_tie_solver_against_answers_worked_out_by_hand():
    # prices 1, 0.1, 1 per million. Kept chat prompt 1000 + 0 n... use: static 0, growth 100, no cache, no output; host-held prompt 1000, level.
    # kept step n costs 100 n; host-held 1000. Dearer when 100 n > 1000: n = 11. Whole job: 50 N (N + 1) > 1000 N  <=>  N > 19: N = 20.
    pr = dict(input=1.0, cached=0.1, output=1.0)
    p = dict(static=0.0, growth=100.0, kept_hit=0.0, kept_out=0.0, axi_static=1000.0, axi_growth=0.0, axi_out=0.0, axi_hit=0.0)
    assert C.tie_step(p, 0.0, pr) == 11 and C.tie_job(p, 0.0, pr) == 20
    # a cache serving half the prompt at a tenth of the price: 100 n * 0.55 > 1000 when n > 18.18: 19
    assert C.tie_step(p, 0.5, pr) == 19
    # a kept chat that costs more from the first step: 0
    p2 = dict(p, static=5000.0)
    assert C.tie_step(p2, 0.0, pr) == 0
    # output tokens count at the output price: kept 100 n + 500 against 1000 + 0: n = 6 (1100 > 1000); with a host-held output of 100 tokens: 1100 -> n = 7 (1200 > 1100)
    p3 = dict(p, kept_out=500.0)
    assert C.tie_step(p3, 0.0, pr) == 6
    assert C.tie_step(dict(p3, axi_out=100.0), 0.0, pr) == 7 and C.tie_step(dict(p3, axi_out=100.0), 0.0, pr) > C.tie_step(p3, 0.0, pr)
    # the calculator command prints the same answers
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main(["calc", "--static", "0", "--growth", "100", "--rebuilt", "1000", "--prices", "1", "0.1", "1"])
    out = buf.getvalue()
    assert "first step from which the kept chat costs more: 11" in out and "whole kept-chat job costs more: 20" in out, out
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main(["calc", "--static", "0", "--growth", "100", "--rebuilt", "1000", "--rebuilt-growth", "10", "--prices", "1", "0.1", "1"])
    out = buf.getvalue()      # host-held 1000 + 10 n: 100 n > 1000 + 10 n  <=>  n > 11.1: 12
    assert "first step from which the kept chat costs more: 12" in out, out
    buf = io.StringIO()
    with redirect_stdout(buf):
        C.main(["calc", "--static", "350", "--growth", "500", "--rebuilt", "1300", "--kept-hit", "0.97", "--axi-hit", "0.0", "--kept-out", "34", "--axi-out", "145",
                "--prices", "0.75", "0.075", "3.75"])
    assert "step from which the kept chat costs more: 29" in buf.getvalue()          # the example printed on the page


def test_the_retail_numbers_are_those_of_the_saved_run():
    t = P.load("tau2_rest_retail.json")["totals"]
    r = C.retail(prices())
    assert (r["B"]["calls"], r["A"]["calls"]) == (t["B"]["calls"], t["A"]["calls"]) == (853, 870)
    assert (r["B"]["passed"], r["A"]["passed"]) == (56, 56)
    assert round(r["B"]["prompt_per_call"]) == 6997 and round(r["A"]["prompt_per_call"]) == 6962
    assert round(100 * r["B"]["cached_share"]) == 63 and round(100 * r["A"]["cached_share"]) == 21
    page = read(PAGE)
    for s in ("| 853 |", "| 870 |", "6,997", "6,962", "63 %", "21 %", "$0.0036", "$0.0061", "64 of the 114 base tasks",
              "On these 64 tasks the benchmark's own agent passed 56 and the held-state agent 56",
              "the held-state agent passed 100 and the benchmark's own agent 99"):
        assert s in page, s
    assert "A 100, B 99" in read(os.path.join(DOCS, "TAU2_REST_RETAIL.md"))
    assert "50-task subset" in read(os.path.join(DOCS, "TAU2_REST_RETAIL.md"))


def test_the_figures_taken_from_other_pages_are_on_those_pages():
    page = read(PAGE)
    long_run = read(os.path.join(DOCS, "GEMINI_LONG_TEST.md"))
    bill = read(os.path.join(DOCS, "BILLING_CHECK.md"))
    for s in ("476,835", "2,824", "457"):
        assert s in page and s in long_run, s
    for s in ("0.0014", "0.0148", "0.0870"):
        assert "$" + s in page and s in bill, s
    assert "1,500 steps" in page and "950,000" in page
    for s in ("260 of 400", "first wrong turn 191", "400 of 400"):
        assert s in page, s
    assert "2612.11778" in page and "Nixon, Tian, Zheng, Gunawi and Yang" in page


def test_the_prices_carry_their_dates_and_the_page_does_not_say_sonnet_was_run():
    page = read(PAGE)
    meta = P.load("price_check.json")
    assert meta["read_on"] == "2026-11-26" and "read on 26 Nov 2026" in page
    assert "billing report on 25 Nov 2026" in page and os.path.exists(os.path.join(DOCS, "results", "google_bill_check_2026-11-25.json"))
    sentence = next(l for l in page.splitlines() if l.startswith("The same table at Claude Sonnet 5.5"))
    assert "at 97.0 % cache share: step 39" in sentence and "Claude Sonnet 5.5 was not run" in sentence
    assert "observed on the warm run" not in page


def test_every_file_the_page_points_to_exists_and_the_wording_rules_hold():
    page = read(PAGE)
    for rel in set(re.findall(r"`(docs/[A-Za-z0-9_./-]+\.(?:md|json))`", page)):
        assert os.path.exists(os.path.join(DOCS, "..", rel)), rel
    for name in set(re.findall(r"`([A-Z_]+\.md)`", page)):
        assert os.path.exists(os.path.join(DOCS, name)), name
    for rel in re.findall(r"\]\((img/[^)]+)\)", page):
        assert os.path.exists(os.path.join(DOCS, rel)), rel
    assert "img/cost-crossover.svg" in page
    low = page.lower()
    for bad in ("proven", "open source", "open-source", "prototype", "blueprint", "sketch", "we cracked", "revolution", "zerui"):
        assert bad not in low, bad
    assert "Rajnish Choubey" in page and "company that runs the model" in page and "host side" in page
    assert "short jobs and long" in page
    assert "@" not in page
    chart = read(CHART)
    assert chart.startswith("<svg ") and chart.rstrip().endswith("</svg>") and "kept chat" in chart and "host-held state" in chart
    assert "Measured: the kept chat costs more on every step from step 4" in chart


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
