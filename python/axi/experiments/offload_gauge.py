"""Test 48 (docs/OFFLOAD_GAUGE_TEST.md): the CPU-tier gauges of vLLM pull request #71179, read on one L4 with 256 AXI sessions and no retention hints.
The cell is Test 38's 256-session cell (`provider_side_big.py`, the `PN` jobs 192 to 447, Qwen2.5-7B-Instruct-AWQ, prefix caching on, greedy, no retry, the grammar that names the coordinates, a GPU cache
of 10,000 blocks), run on a vLLM main build with the PR's Python change applied and the CPU offload tier switched on, at two pool sizes (2 GiB and 8 GiB). After every round the engine's metrics are read and
every `vllm:kv_offload*` value is kept, so the page can say how the two gauges (`..._cache_retained_perc`, `..._cache_hint_free_perc`) move.
It imports `provider_side_big.py` and edits none of the pinned files: the CPU tier is switched on by wrapping `vllm.LLM` for the length of the engine's construction.
Not testable without a GPU: tests/test_offload_gauge.py runs it against a fake `vllm` module whose engine reports scripted metrics. A stand-in reading is never a result."""
from __future__ import annotations
import gc, hashlib, json, os, subprocess, sys, time
from typing import Dict, List, Optional

import axi.experiments.provider_side_big as B

# ---------------------------------------------------------------- the settings written on the page
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
POOLS_GIB = (2.0, 8.0)
CAPACITY_BLOCKS = 10000                                      # the GPU cache of Test 38: 160,000 tokens
K_SESSIONS, FIRST, LABEL = 256, 192, "G256"                  # Test 38's cell of 256: jobs 192 to 447 of the sixth run's jobs
KV_BYTES_PER_TOKEN = 57344                                   # Qwen2.5-7B: 2 x 28 layers x 4 KV heads x 128 x 2 bytes
TEST38_ROW = dict(steps=25557, exact=25557, computed_per_step=94.4, cached_share=0.7146, steps_per_hour=105230)
PR_DIFF_SHA256 = "d1fc592d2372d0fb66a8a089178f138fcdf41a5d7e6d1eb3842e8a80a13b7173"          # docs/results/vllm_pr71179_vllm_only.diff: the PR's change to the four vllm/ files, from the PR's own base
RETAINED = "vllm:kv_offload_cpu_cache_retained_perc"
HINT_FREE = "vllm:kv_offload_cpu_cache_hint_free_perc"
USAGE = "vllm:kv_offload_cpu_cache_usage_perc"
PREFIX = "vllm:kv_offload"
DROP_LABELS = ("engine", "model_name")                       # labels every metric carries; they say nothing about the tier


def working_set(sessions: int = K_SESSIONS, cached_share: float = TEST38_ROW["cached_share"], computed: float = TEST38_ROW["computed_per_step"]) -> dict:
    """By arithmetic from Test 38's row: a request is `computed / (1 - cached_share)` tokens, the cache holds `sessions` of them at once, a token is 57,344 bytes."""
    tokens = computed / (1.0 - cached_share); total = sessions * tokens
    return dict(tokens_per_request=tokens, tokens_all_sessions=total, gib_all_sessions=total * KV_BYTES_PER_TOKEN / 2 ** 30)


# ---------------------------------------------------------------- reading the engine's metrics
def _value(m):
    v = getattr(m, "value", None)
    if v is not None: return v
    if hasattr(m, "count") and hasattr(m, "sum"): return {"count": m.count, "sum": m.sum}
    if hasattr(m, "values"): return list(m.values)
    return None


def read_offload_metrics(llm) -> Dict[str, object]:
    """Every `vllm:kv_offload*` metric the engine reports now, keyed by its name (plus its labels, without engine and model name, where it has any)."""
    out: Dict[str, object] = {}
    for m in llm.get_metrics():
        name = getattr(m, "name", "") or ""
        if not name.startswith(PREFIX): continue
        lab = {k: v for k, v in (getattr(m, "labels", None) or {}).items() if k not in DROP_LABELS}
        out[name + (json.dumps(lab, sort_keys=True) if lab else "")] = _value(m)
    return out


def apply_patch(root: str, diff_path: str, runner=subprocess.run) -> dict:
    """Apply the PR's diff under `root` (the folder that holds `vllm/`): a dry run first, the real run only if the dry run is clean. The diff's own sha256 is recorded with the answer."""
    diff_path = os.path.abspath(diff_path); sha = hashlib.sha256(open(diff_path, "rb").read()).hexdigest()
    base = ["patch", "-p1", "-F", "0", "-d", root, "-i", diff_path]          # fuzz 0: exact lines or no change
    dry = runner(base + ["--dry-run"], capture_output=True, text=True)
    if dry.returncode != 0: return dict(applied=False, diff_sha256=sha, diff_pinned=(sha == PR_DIFF_SHA256), reason=(dry.stdout + dry.stderr)[-600:])
    real = runner(base, capture_output=True, text=True)
    return dict(applied=(real.returncode == 0), diff_sha256=sha, diff_pinned=(sha == PR_DIFF_SHA256), reason=(real.stdout + real.stderr)[-600:])


# ---------------------------------------------------------------- the engine
class GaugeEngine(B.BigEngine):
    """Test 38's engine with the CPU offload tier on (`kv_offloading_size` GiB, the native backend) and metrics on (`disable_log_stats=False`); every round's engine metrics are kept in `gauge_log`."""
    def __init__(self, pool_gib: float, **kw):
        self.pool_gib, self.gauge_log, self._round = pool_gib, [], 0
        import vllm
        real = vllm.LLM
        extra = dict(kv_offloading_size=pool_gib, kv_offloading_backend="native", disable_log_stats=False)
        def wrapped(*a, **k):
            k.update(extra); return real(*a, **k)
        vllm.LLM = wrapped
        try: super().__init__(**kw)
        finally: vllm.LLM = real

    def info(self) -> dict:
        d = super().info(); d["kv_offloading_size_gib"] = self.pool_gib; d["kv_offloading_backend"] = "native"; return d

    def generate_round(self, requests, reset_cache: bool = False):
        out = super().generate_round(requests, reset_cache)
        self._round += 1; self.gauge_log.append(dict(round=self._round, metrics=read_offload_metrics(self.llm)))
        return out


# ---------------------------------------------------------------- summaries
def series(log: List[dict], name: str) -> List[float]:
    return [row["metrics"][name] for row in log if isinstance(row["metrics"].get(name), (int, float))]


def _first_at_least(xs: List[float], t: float) -> Optional[int]:
    for i, v in enumerate(xs):
        if v >= t: return i + 1
    return None


def summarize_gauges(log: List[dict]) -> dict:
    out = {}
    for short, name in (("retained", RETAINED), ("hint_free", HINT_FREE), ("usage", USAGE)):
        xs = series(log, name)
        out[short] = dict(name=name, readings=len(xs), first=(xs[0] if xs else None), last=(xs[-1] if xs else None), minimum=(min(xs) if xs else None), maximum=(max(xs) if xs else None),
                          first_round_at_least_half=_first_at_least(xs, 0.5), first_round_at_least_90=_first_at_least(xs, 0.9))
    names = sorted({k for row in log for k in row["metrics"]})
    out["names_seen"] = names; out["rounds_logged"] = len(log); out["last_all"] = (log[-1]["metrics"] if log else {})
    return out


def summarize_pool(c: dict) -> dict:
    s = B.summarize_cell(c); g = summarize_gauges(c.get("gauge_log", []))
    return dict(pool_gib=c.get("pool_gib"), steps=s.get("steps_done"), exact_share=s.get("exact_share"), parsed_share=s.get("parsed_share"), steps_per_hour=s.get("steps_per_hour"), wall_seconds=s.get("wall_seconds"),
                computed_per_step=s.get("computed_per_step"), cached_share=s.get("cached_share"), gauges=g)


# ---------------------------------------------------------------- reading rules (fixed in docs/OFFLOAD_GAUGE_TEST.md before the run)
T_EXACT, T_SPEED_TOL, T_FILL, T_USAGE_GAP, T_PARSED = 0.99, 0.10, 0.9, 0.5, 0.995
LINES = [
    ("instrument", "both gauge names are among the engine's metrics after the first round, in both pools"),
    ("instrument", "both cells ran all their steps (25,557 each) and at least 99.5 percent of replies were accepted by the strict parser"),
    ("claim", "the retained gauge reads exactly 0.0 at every reading, in both pools"),
    ("claim", "the hint-free gauge reads between 0.0 and 1.0 at every reading, in both pools"),
    ("claim", "the hint-free gauge at the last reading is at least 0.9 with the 2 GiB pool"),
    ("claim", "the hint-free gauge at the last reading is at least 0.9 with the 8 GiB pool"),
    ("claim", "the hint-free gauge reaches 0.5 no later with the 2 GiB pool than with the 8 GiB pool (a pool that never reaches it counts as later)"),
    ("claim", "with the 2 GiB pool the existing usage gauge at the last reading is at least 0.5 below the hint-free gauge at the last reading"),
    ("claim", "the exact share is at least 99 percent in both pools"),
    ("claim", "exact steps per GPU hour are within 10 percent of Test 38's 105,230 in both pools"),
]


def verdict(res: Dict[float, dict]) -> List[dict]:
    """`res` maps a pool size in GiB to `summarize_pool`'s answer. Each line reads 'yes', 'NO', or 'not read' where a pool is missing or the engine reported none of what the line needs."""
    lo, hi = res.get(POOLS_GIB[0]), res.get(POOLS_GIB[1])
    def two():
        if not (lo and hi): raise TypeError("a pool is missing")
        return (lo, hi)
    def g(r, k): return r["gauges"][k]
    def need(r, k):
        x = g(r, k)
        if not x["readings"]: raise TypeError("no readings of " + k)
        return x
    def read(f):
        try: return "yes" if f() else "NO"
        except (TypeError, KeyError): return "not read"
    first = lambda: all(g(r, "hint_free")["readings"] > 0 and g(r, "retained")["readings"] > 0 for r in two())
    ran = lambda: all(r["steps"] == TEST38_ROW["steps"] and r["parsed_share"] >= T_PARSED for r in two())
    zero = lambda: all(need(r, "retained")["minimum"] == 0.0 and need(r, "retained")["maximum"] == 0.0 for r in two())
    bounds = lambda: all(0.0 <= need(r, "hint_free")["minimum"] and need(r, "hint_free")["maximum"] <= 1.0 for r in two())
    fill_lo = lambda: need(two()[0], "hint_free")["last"] >= T_FILL
    fill_hi = lambda: need(two()[1], "hint_free")["last"] >= T_FILL
    def earlier():
        a, b = need(two()[0], "hint_free")["first_round_at_least_half"], need(two()[1], "hint_free")["first_round_at_least_half"]
        return a is not None and (b is None or a <= b)
    gap = lambda: need(two()[0], "hint_free")["last"] - need(two()[0], "usage")["last"] >= T_USAGE_GAP
    exact = lambda: all(r["exact_share"] >= T_EXACT for r in two())
    speed = lambda: all(abs(r["steps_per_hour"] / TEST38_ROW["steps_per_hour"] - 1.0) <= T_SPEED_TOL for r in two())
    fns = [first, ran, zero, bounds, fill_lo, fill_hi, earlier, gap, exact, speed]
    return [dict(kind=k, text=t, reading=read(f)) for (k, t), f in zip(LINES, fns)]


# ---------------------------------------------------------------- the run (one pool per process, so the GPU is clean at each start)
def run_pool(pool_gib: float, out_dir: str, model: str = MODEL, capacity_blocks: int = CAPACITY_BLOCKS, say=print, sessions: int = K_SESSIONS, steps: int = B.STEPS, tag: str = "", meter=None) -> dict:
    t0 = time.time()
    eng = GaugeEngine(pool_gib, model=model, capacity_blocks=capacity_blocks)
    eng.warm_up(); eng.gauge_log.clear(); eng._round = 0
    before = sorted(read_offload_metrics(eng.llm))
    say("LOADED pool %.1f GiB in %d s; kv_offload metrics before the cell: %s" % (pool_gib, time.time() - t0, before))
    B.CELLS[LABEL] = (sessions, FIRST, "S", "coords", "named")      # the cell exists only while it runs: the pinned module's table is left as it was
    try:
        c = B.run_cell(eng, LABEL, steps=steps, meter=meter)
    finally:
        B.CELLS.pop(LABEL, None)
    c["pool_gib"] = pool_gib; c["gauge_log"] = eng.gauge_log; c["metric_names_before_cell"] = before; c["engine"] = eng.info()
    c["idle_after"] = read_offload_metrics(eng.llm)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "offload_gauge_pool_%g%s.json" % (pool_gib, tag))
    B.save_cell(c, path)
    s = summarize_pool(c); g = s["gauges"]
    say("CELL pool %.1f GiB steps %s exact%% %s parsed%% %s steps/h %s computed/step %s cached%% %s" % (pool_gib, s["steps"], None if s["exact_share"] is None else round(100 * s["exact_share"], 2),
        None if s["parsed_share"] is None else round(100 * s["parsed_share"], 2), None if s["steps_per_hour"] is None else round(s["steps_per_hour"]), None if s["computed_per_step"] is None else round(s["computed_per_step"], 1),
        None if s["cached_share"] is None else round(100 * s["cached_share"], 2)))
    for k in ("retained", "hint_free", "usage"):
        say("GAUGE %-9s readings %s first %s last %s min %s max %s first>=0.5 round %s first>=0.9 round %s" % (k, g[k]["readings"], g[k]["first"], g[k]["last"], g[k]["minimum"], g[k]["maximum"], g[k]["first_round_at_least_half"], g[k]["first_round_at_least_90"]))
    say("NAMES " + json.dumps(g["names_seen"])); say("SAVED " + path)
    del eng; gc.collect()
    return s


def load_pool(path: str) -> dict:
    return summarize_pool(json.load(open(path)))


def print_report(res: Dict[float, dict], say=print) -> List[dict]:
    for gib in sorted(res):
        r = res[gib]; g = r["gauges"]
        say("pool %g GiB: steps %s, exact %s, parsed %s, steps/h %s, computed/step %s, cached %s" % (gib, r["steps"], r["exact_share"], r["parsed_share"], None if r["steps_per_hour"] is None else round(r["steps_per_hour"]), r["computed_per_step"], r["cached_share"]))
        for k in ("retained", "hint_free", "usage"):
            say("   %-9s readings %s first %s last %s min %s max %s  first round >=0.5: %s  >=0.9: %s" % (k, g[k]["readings"], g[k]["first"], g[k]["last"], g[k]["minimum"], g[k]["maximum"], g[k]["first_round_at_least_half"], g[k]["first_round_at_least_90"]))
        say("   offload metrics seen: %d" % len(g["names_seen"]))
    v = verdict(res)
    for i, x in enumerate(v, 1): say("%2d. [%s] %s: %s" % (i, x["kind"], x["text"], x["reading"]))
    return v


def main(argv: List[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", type=float, required=True); ap.add_argument("--out", default="/content/out"); ap.add_argument("--smoke", action="store_true", help="3 sessions of 3 steps, to see that the build runs and reports the gauges")
    a = ap.parse_args(argv)
    if a.smoke: run_pool(a.pool, a.out, sessions=3, steps=3, tag="_smoke")
    else: run_pool(a.pool, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
