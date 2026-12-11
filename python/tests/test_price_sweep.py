"""Checks docs/COST_PRICE_SWEEP.md against the saved result files through axi.price_sweep. No model call, no network."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import price_check as P  # noqa: E402
from axi import price_sweep as S  # noqa: E402

PAGE = os.path.join(HERE, "..", "..", "docs", "COST_PRICE_SWEEP.md")


def page():
    return open(PAGE, encoding="utf-8").read()


def test_page_is_the_render():
    assert page() == S.render()


def test_units_come_from_the_cache_pair_counts():
    a = P.arms()
    assert (a["A"]["prompt"], a["KW"]["prompt"], a["KW"]["cached"], a["A"]["out"], a["KW"]["out"]) == (470669, 39923458, 38728988, 57527, 13456)
    assert [(a[k]["steps"], a[k]["verified"]) for k in ("A", "KW")] == [(400, 400), (400, 260)]


def test_sweep_rows():
    want = {0.0: (3121, 1.8, 2.7), 0.01: (4089, 2.3, 3.6), 0.05: (7962, 4.5, 7.0), 0.1: (12803, 7.3, 11.2), 0.25: (27326, 15.6, 24.0), 0.5: (51532, 29.4, 45.3), 1.0: (99943, 57.0, 87.8)}
    for c, (kept, step, ver) in want.items():
        r = S.ratios(c, 4.0)
        assert (round(r["axi_step"]), round(r["kept_step"]), round(r["step"], 1), round(r["verified"], 1)) == (1752, kept, step, ver), c
        assert r["step"] > 1 and r["verified"] > 1


def test_four_corners_all_favour_axi():
    r = [S.ratios(c, p) for c, p in S.CORNERS]
    assert all(x["step"] > 1 and x["verified"] > 1 for x in r)
    assert (round(min(x["step"] for x in r), 1), round(max(x["step"] for x in r), 1)) == (2.7, 7.3)
    assert (round(min(x["verified"] for x in r), 1), round(max(x["verified"] for x in r), 1)) == (4.2, 11.2)


def test_flip_points_and_cache_read_shares():
    s, v = S.flip_output_weight(0.0)
    assert (round(s, 1), round(v, 1)) == (16.4, 37.1)
    assert S.ratios(0.0, s)["step"] - 1 < 1e-9 and abs(S.ratios(0.0, v)["verified"] - 1) < 1e-9
    assert round(100 * S.cache_read_share((2.0, 0.1, 10.0)), 1) == 60.5 and round(100 * S.cache_read_share((1.0, 0.1, 4.0)), 1) == 75.6


def test_page_carries_the_figures_and_no_banned_words():
    t = page()
    for needle in ("2611.22238", "2611.12122", "33 combinations", "1.8 to 57.0", "16.4", "37.1", "60.5 %", "75.6 %", "12,803", "99,943", "Rajnish Choubey"):
        assert needle in t, needle
    for banned in ("prototype", "blueprint", "open source", "open-source"):
        assert banned not in t.lower(), banned
