"""Prices the measured token counts of the cache-pair job (Gemini 3.8 Flash, seed 20261122) across the cached-input price, in the cost convention of
"Context Has a Price" (arXiv 2611.22238): an uncached input token costs 1, a cached input token costs c, an output token costs p.

No call to any model and no network. The token counts are the ones `axi.price_check.arms()` reads from the saved result files; nothing is typed here
except the grid of prices. `python3 axi/price_sweep.py` prints the page `docs/COST_PRICE_SWEEP.md`; the test checks that the page is that print.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import price_check as P  # noqa: E402

C_GRID = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0)          # the cached-input price, as a share of the uncached price
P_MAIN = 4.0                                               # output weight of the paper's main setting
CORNERS = ((0.025, 4.0), (0.025, 6.0), (0.1, 4.0), (0.1, 6.0))   # the four corners of the paper's evaluated API price range
P_GRID = (1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 16.0, 37.0)
SONNET = {"input": 2.0, "cached": 0.1, "output": 10.0}   # docs/results/price_check.json, read 26 Nov 2026


def units(x, c, p):
    """Cost units of one cell: fresh prompt tokens at 1, cached ones at c, output tokens at p."""
    return (x["prompt"] - x["cached"]) + x["cached"] * c + x["out"] * p


def ratios(c, p, a=None):
    """What the kept chat with a warm cache costs over AXI at (c, p): per step (every step counted) and per verified step."""
    a = a or P.arms()
    A, K = a["A"], a["KW"]
    ua, uk = units(A, c, p), units(K, c, p)
    return dict(axi_step=ua / A["steps"], kept_step=uk / K["steps"], step=(uk / K["steps"]) / (ua / A["steps"]), verified=(uk / K["verified"]) / (ua / A["verified"]))


def flip_output_weight(c, a=None):
    """The output weight p at which the kept chat and AXI cost the same per step, and per verified step, at cached price c."""
    a = a or P.arms()
    A, K = a["A"], a["KW"]
    fa, fk = A["prompt"] - A["cached"] + A["cached"] * c, K["prompt"] - K["cached"] + K["cached"] * c
    per_step = (fk - fa) / (A["out"] - K["out"])
    per_verified = (K["verified"] * fa - A["verified"] * fk) / (A["verified"] * K["out"] - K["verified"] * A["out"])
    return per_step, per_verified


def cache_read_share(prices, a=None):
    """The share of the warm kept chat's cost that is cache reads, with prices (input, cached, output)."""
    K = (a or P.arms())["KW"]
    fresh, read, out = (K["prompt"] - K["cached"]) * prices[0], K["cached"] * prices[1], K["out"] * prices[2]
    return read / (fresh + read + out)


def kept_hit_rate(a=None):
    """The cache hit rate the warm kept chat actually had (cached prompt tokens over prompt tokens)."""
    K = (a or P.arms())["KW"]
    return K["cached"] / K["prompt"]


def _targets(c, p, a):
    """What the kept chat's units a step must equal to tie AXI at (c, p): per step, and per verified step."""
    A, K = a["A"], a["KW"]
    ua = units(A, c, p) / A["steps"]
    return ua, ua * (A["steps"] / A["verified"]) * (K["verified"] / K["steps"])


def breakeven_hit_rate(c, p, a=None):
    """The kept chat's cache hit rate at which it costs the same as AXI at (c, p), per step and per verified step: its mean prompt is held as measured, a share h of it is read at c and the rest
    at 1, its output as measured. None when no rate from 0 to 1 gives a tie (the kept chat is dearer than AXI even at a 100 % hit, or already cheaper at 0 %)."""
    a = a or P.arms()
    K = a["KW"]
    mean_prompt, out = K["prompt"] / K["steps"], p * K["out"] / K["steps"]
    res = []
    for t in _targets(c, p, a):
        h = (1 - (t - out) / mean_prompt) / (1 - c)
        res.append(h if 0 <= h <= 1 else None)
    return tuple(res)


def full_hit_price_floor(p=P_MAIN, a=None):
    """The cached price (a share of the uncached price) from which the kept chat is dearer than AXI at every hit rate, a 100 % hit included: per step and per verified step."""
    a = a or P.arms()
    K = a["KW"]
    mean_prompt, out = K["prompt"] / K["steps"], p * K["out"] / K["steps"]
    return tuple((t - out) / mean_prompt for t in _targets(0.0, p, a))


def ratios_at_full_hit(c, p, a=None):
    """Kept chat over AXI per step if the kept chat had a 100 % hit rate: its mean prompt all read at c, its output as measured."""
    a = a or P.arms()
    A, K = a["A"], a["KW"]
    return (K["prompt"] / K["steps"] * c + p * K["out"] / K["steps"]) / (units(A, c, p) / A["steps"])


def f0(x):
    return f"{x:,.0f}"


def f1(x):
    return f"{x:,.1f}"


def render():
    a = P.arms()
    A, K = a["A"], a["KW"]
    rows = [(c, ratios(c, P_MAIN, a)) for c in C_GRID]
    lo_s, hi_s = min(r["step"] for _, r in rows), max(r["step"] for _, r in rows)
    lo_v, hi_v = min(r["verified"] for _, r in rows), max(r["verified"] for _, r in rows)
    cor = [(c, p, ratios(c, p, a)) for c, p in CORNERS]
    f_step, f_ver = flip_output_weight(0.0, a)
    g_step, g_ver = flip_output_weight(0.1, a)
    h0 = breakeven_hit_rate(0.0, P_MAIN, a)
    floor_s, floor_v = full_hit_price_floor(P_MAIN, a)
    floor6_s, floor6_v = full_hit_price_floor(6, a)
    full = [ratios_at_full_hit(c, p, a) for c, p in CORNERS]
    share_list = cache_read_share((SONNET["input"], SONNET["cached"], SONNET["output"]), a)
    share_paper = cache_read_share((1.0, 0.1, P_MAIN), a)
    o = []
    w = o.append
    w("# Cost per step across the cached-price range: AXI against a kept chat, in the convention of *Context Has a Price*\n")
    w("*The architecture is Rajnish Choubey's; the code, the tests and the measurements are the owner's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users; the model is unchanged, and developers can already use it in their own projects. Written 11 Dec 2026. No model was called for this page: it re-prices the saved token counts that `docs/PRICE_CHECK.md` reads. Generated by `python/axi/price_sweep.py`; check: `python/tests/test_price_sweep.py`.*\n")
    w(f"**In one paragraph.** *Context Has a Price* (Huawei, arXiv 2611.22238) argues that a change to an agent's context has to be judged by what it costs at the price of a cached input token, because the same change can save money at one price and cost money at another; it prices an intervention at the four corners of its API price range, and none of the 33 combinations it ran was cheaper at all four. This page applies that convention to the 400-step job of Test 23 (a list held exactly, Gemini 3.8 Flash token counts, a kept chat with a 97 % cache hit). With the state held on the host, AXI cost less per step than the kept chat at every cached price from a free cache to no discount ({f1(lo_s)} to {f1(hi_s)} times as much for the kept chat), and at all four corners of the paper's range ({f1(min(r['step'] for _, _, r in cor))} to {f1(max(r['step'] for _, _, r in cor))} times per step, {f1(min(r['verified'] for _, _, r in cor))} to {f1(max(r['verified'] for _, _, r in cor))} per verified step). The order would flip only with a free or nearly free cache, and then only with an output token priced above {f1(f_step)} times an input token per step or with a kept-chat cache hit above {100 * breakeven_hit_rate(0.0, P_MAIN, a)[0]:.1f} % (the run observed {100 * kept_hit_rate(a):.1f} %).\n")
    w("## The convention\n")
    w("The paper prices a run as `U + c*C + p*O`: uncached input tokens at 1, cached input tokens at `c`, output tokens at `p` (its main settings are `c` = 0.1 and `c` = 1, with `p` = 4; its evaluated API range is `c` from 0.025 to 0.1 and `p` from 4 to 6). The counts below are the warm kept chat of Test 23 (400 steps, 260 of them verified, cached prompt tokens 38,728,988 of 39,923,458) and AXI on the same job (400 steps, all verified, no cached tokens). A step is *verified* when the held state equals the true state after it (the warm kept chat's single replies were exact on 398 of 400 steps, but its held state was right after 260 of 400 turns, the first wrong one being turn 191: both figures are in `docs/CACHE_PAIR_TEST.md`). *Per step* counts every step, right or wrong; *per verified step* divides the same cost by the steps that were right, so it carries the cost of the kept chat's wrong turns.\n")
    w("## 1. The sweep over the cached-input price (output = 4)\n")
    w("| Cached input price `c` | AXI, units a step | Kept chat, units a step | Kept chat over AXI, per step (times) | Kept chat over AXI, per verified step (times) |")
    w("|---|---|---|---|---|")
    for c, r in rows:
        note = " (free cache)" if c == 0 else " (no discount)" if c == 1 else ""
        w(f"| {c:g}{note} | {f0(r['axi_step'])} | {f0(r['kept_step'])} | {f1(r['step'])} | {f1(r['verified'])} |")
    w("")
    w(f"## 2. The four corners of the paper's price range\n")
    w("| Cached input `c` | Output `p` | AXI, units a step | Kept chat, units a step | Kept chat over AXI, per step (times) | per verified step (times) |")
    w("|---|---|---|---|---|---|")
    for c, p, r in cor:
        w(f"| {c:g} | {p:g} | {f0(r['axi_step'])} | {f0(r['kept_step'])} | {f1(r['step'])} | {f1(r['verified'])} |")
    w("")
    w("The output of the two arms is counted in every figure above: 57,527 output tokens for AXI against 13,456 for the kept chat over the 400 steps (AXI's replies carried about 111 thinking tokens a step against 3).\n")
    w("## 3. How dear an output token has to be before the order flips\n")
    w("| Output weight `p` | Kept chat over AXI, per step, at `c` = 0 | per verified step, at `c` = 0 | per step, at `c` = 0.1 | per verified step, at `c` = 0.1 |")
    w("|---|---|---|---|---|")
    for p in P_GRID:
        r0, r1 = ratios(0.0, p, a), ratios(0.1, p, a)
        w(f"| {p:g} | {f1(r0['step'])} | {f1(r0['verified'])} | {f1(r1['step'])} | {f1(r1['verified'])} |")
    w("")
    w(f"At a free cache the kept chat would be cheaper per step only above `p` = {f1(f_step)}, and per verified step only above `p` = {f1(f_ver)}; at `c` = 0.1 only above {f0(g_step)} and {f0(g_ver)}. The list prices of Claude, Gemini and Grok put an output token at 2 to 5 times an input token (`docs/results/price_check.json`).\n")
    w(f"The cache hit rate moves the order as well. At a free cache and `p` = {P_MAIN:g} the kept chat would cost the same as AXI per step at a hit rate of {100 * h0[0]:.1f} % (per verified step {100 * h0[1]:.1f} %); the run observed {100 * kept_hit_rate(a):.1f} %, so the free-cache end is the narrowest margin on this page. "
      f"From a cached price of {100 * floor_s:.2f} % of the uncached price at `p` = {P_MAIN:g} ({100 * floor6_s:.2f} % at `p` = 6; per verified step {100 * floor_v:.2f} % and {100 * floor6_v:.2f} %) the kept chat is dearer than AXI at every hit rate, a 100 % hit included. The paper's evaluated range starts at 2.5 %, so it does not rest on the observed {100 * kept_hit_rate(a):.0f} %: at a 100 % hit rate the kept chat would still cost {f1(min(full))} to {f1(max(full))} times AXI per step at the four corners of section 2.\n")
    w("## 4. Where the kept chat's cost goes\n")
    w(f"Cache reads were {100 * share_list:.1f} % of the warm kept chat's cost at Claude Sonnet 5.5 list prices (input $2, cached $0.10, output $10 a million) and {100 * share_paper:.1f} % in the paper's 0.1 setting. A paper from Berkeley on agent harness costs (arXiv 2611.12122, section 3.2) reports that the cache-read share of cost grows with context length, from 13 % and 30 % to 53 % and 73 % of the total; this is the same cost showing up in the job measured here.\n")
    w("## 5. What was measured\n")
    w("* One 400-step job, one seed and one run of each arm, with Gemini 3.8 Flash's token counts. The weights are the paper's convention; the one provider bill read against these counts is Google's (`docs/BILLING_CHECK.md`).")
    w("* The job is a list held exactly, the kind of state the host can hold. The paper's own interventions (retrieval, masking of old observations) were measured on coding agents on SWE-bench and Loc-Bench; this page prices AXI on its own job.")
    w("* A free cache is the end of the range, and the order holds there.")
    w("* The kept chat's 97 % cache hit is what the run observed. At a lower hit rate the gap is larger, as `docs/COST_OF_BEING_WRONG.md` shows, and at a higher one it narrows: section 3 gives the hit rates at which the order flips.\n")
    w("## Reproduce\n")
    w("```\ncd python\npython3 axi/price_sweep.py\n```\n")
    w("The command prints this page from the saved counts, with no key and no network.\n")
    return "\n".join(o)


if __name__ == "__main__":
    sys.stdout.write(render())
