"""Checks docs/RESULT_CARD.md against the saved result files and the pages each figure comes from. No model call, no network."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import price_check as P  # noqa: E402

DOCS = os.path.join(HERE, "..", "..", "docs")


def read(name):
    return open(os.path.join(DOCS, name), encoding="utf-8").read()


CARD = read("RESULT_CARD.md")


def test_cost_table_is_recomputed_from_the_saved_files():
    prices = P.load("price_check.json")["prices"]
    for name, r in P.table().items():
        p, pv, tv = prices[name], r["per_verified"], r["times_verified"]
        row = "| %s (%g / %g / %g) | $%.4f | $%.4f | %.1f | $%.4f | %.1f |" % (
            name, p["input"], p["cached"], p["output"], pv["A"], pv["KW"], tv["KW"], pv["KC"], tv["KC"])
        assert row in CARD, row


def test_title_range_is_the_table_range():
    t = P.table()
    warm = [r["times_verified"]["KW"] for r in t.values()]
    cold = [r["times_verified"]["KC"] for r in t.values()]
    assert "%.1f to %.0f times cheaper per verified step than a kept chat with a warm cache, %.0f to %.0f times than a cold one" % (min(warm), max(warm), min(cold), max(cold)) in CARD.splitlines()[0]


def test_verified_steps():
    a = P.arms()
    assert [(a[k]["steps"], a[k]["verified"]) for k in ("A", "KW", "KC")] == [(400, 400), (400, 260), (390, 328)]
    assert "AXI 400 of 400; kept chat warm 260 of 400; kept chat cold 328 of 390" in CARD


def test_google_bill():
    d = P.load("google_bill_check_2026-11-25.json")
    assert d["ranges"]["22_nov"]["total_inr"] == 2805.0
    assert "₹2,805.00 (about $29.45) against $29.09" in CARD
    b = read("BILLING_CHECK.md")
    assert "₹2,805.00 = $29.45" in b and "$29.09" in b and "+1.25 %" in b and "1.25 percent" in CARD


def test_hybrid_figures_are_the_saved_ones():
    h = P.load("hybrid_sessions.json")["variants"]["FP32 state (AutomatosX's setup)"]["rows"]
    row = dict(h)["kept chat at 131,072"]
    assert round(dict(h)["AXI step"]["session_mib"], 1) == 323.3
    assert round(row["bytes_ratio_to_axi_step"], 1) == 25.8
    assert "One AXI-step session is 323.3 MiB" in CARD and "25.8 times more bytes" in CARD


def test_figures_taken_from_other_pages_are_on_those_pages():
    long_page = read("GEMINI_LONG_TEST.md")
    for needle in ("476,835", "2,824", "2.27", "5.06", "463,161", "15 of 457", "222"):
        assert needle in long_page, needle
    assert "1,500 of 1,500 steps" in CARD and round(476835 / 2824) == 169
    sessions = read("SESSIONS_PER_CHIP_TEST.md")
    assert "25,557" in sessions and "256" in sessions and "25,557 step" in CARD
    memory = read("MEMORY_ARMS_TEST.md")
    for needle in ("413.7", "8,228.8", "0.3034", "1.7224", "21.8", "123.1", "2,334.2", "2,395.6", "910.0", "956.8"):
        assert needle in memory, needle
    for needle in ("413.7 tokens a step with AXI against 8,228.8", "0.3034 s a step against 1.7224 s", "21.8 board joules a step against 123.1", "910 to 2,396"):
        assert needle in CARD, needle
    assert "80,000 of 80,000" in read("ENDURANCE_7B_TEST.md") and "80,000 of 80,000" in CARD


def test_wording_rules_of_the_repository():
    low = CARD.lower()
    for banned in ("open source", "open-source", "prototype", "blueprint", "not a product"):
        assert banned not in low, banned
    assert "Rajnish Choubey's" in CARD and "host side" in CARD and "pip install axi-runtime" in CARD
