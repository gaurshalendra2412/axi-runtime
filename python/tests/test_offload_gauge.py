"""Engineering support for docs/OFFLOAD_GAUGE_TEST.md (Test 48): the CPU-tier gauges of vLLM pull request #71179 read on one L4 with 256 AXI sessions and no hints. Checks that need no GPU and no model:
  1. the pins: the PR's diff (its sha256 and the four files it touches), the settings, the working-set arithmetic;
  2. the engine against a fake `vllm` module: the CPU tier is switched on for the length of the construction and `vllm.LLM` is put back, every round's metrics are kept;
  3. the reader of the engine's metrics (a gauge, a counter, a histogram, a vector, labels) and the patch helper (a dry run first, nothing changed when the dry run fails);
  4. the reading rules: every line reads yes, NO or 'not read' from the numbers it names;
  5. the page: its head is locked by a sha256 written before the run."""
import hashlib, json, os, sys, tempfile, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axi.experiments.offload_gauge as G
import axi.experiments.provider_side as PS
import test_provider_side_constrained as T124

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "..", "..", "docs")
DIFF = os.path.join(DOCS, "results", "vllm_pr71179_vllm_only.diff")


def test_the_pins_the_pr_diff_the_settings_and_the_working_set():
    raw = open(DIFF, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == G.PR_DIFF_SHA256
    files = [l.split(" b/")[1] for l in raw.decode().splitlines() if l.startswith("diff --git")]
    assert files == ["vllm/v1/kv_offload/cpu/common.py", "vllm/v1/kv_offload/cpu/manager.py", "vllm/v1/kv_offload/cpu/retention.py", "vllm/v1/kv_offload/cpu/spec.py"]
    assert G.RETAINED == "vllm:kv_offload_cpu_cache_retained_perc" and G.HINT_FREE == "vllm:kv_offload_cpu_cache_hint_free_perc" and G.USAGE == "vllm:kv_offload_cpu_cache_usage_perc"
    assert (G.MODEL, G.POOLS_GIB, G.CAPACITY_BLOCKS, G.K_SESSIONS, G.FIRST, G.LABEL) == ("Qwen/Qwen2.5-7B-Instruct-AWQ", (2.0, 8.0), 10000, 256, 192, "G256")
    assert G.KV_BYTES_PER_TOKEN == 2 * 28 * 4 * 128 * 2 == 57344
    w = G.working_set()
    assert round(w["tokens_per_request"], 1) == 330.8 and round(w["tokens_all_sessions"]) == 84676 and round(w["gib_all_sessions"], 2) == 4.52
    assert round(2.0 / w["gib_all_sessions"], 2) == 0.44 and round(8.0 / w["gib_all_sessions"], 2) == 1.77


def _fake_with_metrics(scripted):
    mods, calls = T124._fake_vllm("module")
    base = mods["vllm"].LLM
    class LLM(base):
        def get_metrics(self): return scripted()
    mods["vllm"].LLM = LLM
    return mods, calls


class _M(types.SimpleNamespace): pass


def test_the_engine_switches_the_cpu_tier_on_for_the_construction_only_and_keeps_every_rounds_metrics():
    state = {"hf": 0.0}
    def scripted():
        state["hf"] = min(1.0, state["hf"] + 0.25)
        return [_M(name=G.HINT_FREE, labels={"engine": "0", "model_name": "m"}, value=state["hf"]), _M(name=G.RETAINED, labels={"engine": "0"}, value=0.0), _M(name="vllm:other", labels={}, value=7)]
    mods, calls = _fake_with_metrics(scripted)
    with T124._installed(mods):
        real = sys.modules["vllm"].LLM
        e = G.GaugeEngine(8.0, model=G.MODEL, capacity_blocks=G.CAPACITY_BLOCKS)
        assert sys.modules["vllm"].LLM is real, "vllm.LLM is put back after the construction"
        kw = calls["init"][0]
        assert kw == dict(model=G.MODEL, dtype="half", max_model_len=8192, gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=0, num_gpu_blocks_override=10000,
                          kv_offloading_size=8.0, kv_offloading_backend="native", disable_log_stats=False)
        i = e.info(); assert i["kv_offloading_size_gib"] == 8.0 and i["kv_offloading_backend"] == "native" and i["capacity_tokens"] == 160000
        for _ in range(3): e.generate_round([PS.Request([{"role": "user", "content": "a b c d"}])])
        log = e.gauge_log
        assert [r["round"] for r in log] == [1, 2, 3] and [r["metrics"][G.HINT_FREE] for r in log] == [0.25, 0.5, 0.75] and all(r["metrics"][G.RETAINED] == 0.0 for r in log)
        assert all("vllm:other" not in r["metrics"] for r in log), "only vllm:kv_offload* values are kept"
        s = G.summarize_gauges(log); assert s["hint_free"]["first_round_at_least_half"] == 2 and s["hint_free"]["first_round_at_least_90"] is None and s["retained"]["maximum"] == 0.0 and s["usage"]["readings"] == 0
        assert s["names_seen"] == [G.HINT_FREE, G.RETAINED] and s["rounds_logged"] == 3


def test_the_reader_takes_a_gauge_a_counter_a_histogram_a_vector_and_labels():
    ms = [_M(name="vllm:kv_offload_cpu_cache_usage_perc", labels={"engine": "0"}, value=0.5),
          _M(name="vllm:kv_offload_cpu_chunk_evictions", labels={"engine": "0", "ever_used": "true"}, value=12),
          _M(name="vllm:kv_offload_cpu_allocation_size", labels={"engine": "0"}, count=4, sum=9.0),
          _M(name="vllm:kv_offload_x", labels={}, values=[1, 2]), _M(name="vllm:kv_offload_nothing", labels={}), _M(name="vllm:num_requests_running", labels={}, value=3)]
    got = G.read_offload_metrics(types.SimpleNamespace(get_metrics=lambda: ms))
    assert got == {"vllm:kv_offload_cpu_cache_usage_perc": 0.5, 'vllm:kv_offload_cpu_chunk_evictions{"ever_used": "true"}': 12, "vllm:kv_offload_cpu_allocation_size": {"count": 4, "sum": 9.0},
                   "vllm:kv_offload_x": [1, 2], "vllm:kv_offload_nothing": None}


def test_the_patch_helper_does_a_dry_run_first_and_changes_nothing_when_it_fails():
    d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, "vllm")); f = os.path.join(d, "vllm", "a.py"); open(f, "w").write("x = 1\ny = 2\n")
    diff = os.path.join(d, "p.diff"); open(diff, "w").write("--- a/vllm/a.py\n+++ b/vllm/a.py\n@@ -1,2 +1,3 @@\n x = 1\n+z = 3\n y = 2\n")
    r = G.apply_patch(d, diff); assert r["applied"] is True and r["diff_pinned"] is False and open(f).read() == "x = 1\nz = 3\ny = 2\n"
    open(f, "w").write("something else\n")
    r = G.apply_patch(d, diff); assert r["applied"] is False and open(f).read() == "something else\n" and r["reason"]
    pinned = G.apply_patch(tempfile.mkdtemp(), DIFF); assert pinned["applied"] is False and pinned["diff_pinned"] is True and pinned["diff_sha256"] == G.PR_DIFF_SHA256


def _g(first, last, mn, mx, half=None, ninety=None, n=10):
    return dict(readings=n, first=first, last=last, minimum=mn, maximum=mx, first_round_at_least_half=half, first_round_at_least_90=ninety)


def _pool(hf_last, half, usage_last, steps=25557, exact=1.0, sph=105000, retained_max=0.0, parsed=1.0, n=10):
    return dict(steps=steps, exact_share=exact, parsed_share=parsed, steps_per_hour=sph, gauges=dict(retained=_g(0.0, 0.0, 0.0, retained_max, n=n), hint_free=_g(0.1, hf_last, 0.0, 1.0, half, 5 if hf_last >= 0.9 else None, n=n), usage=_g(0.0, usage_last, 0.0, 0.2, n=n)))


def test_every_reading_line_reads_from_its_own_numbers():
    base = {2.0: _pool(1.0, 2, 0.05), 8.0: _pool(0.95, 8, 0.05)}
    v = G.verdict(base); assert [x["reading"] for x in v] == ["yes"] * 10 and [x["kind"] for x in v] == ["instrument"] * 2 + ["claim"] * 8
    def one(mut, line, want):
        r = {2.0: _pool(1.0, 2, 0.05), 8.0: _pool(0.95, 8, 0.05)}; mut(r); got = G.verdict(r); assert got[line]["reading"] == want and sum(1 for x in got if x["reading"] != "yes") == 1, (line, [x["reading"] for x in got])
    one(lambda r: r[8.0]["gauges"]["retained"].update(retained_max=0.01) or r[8.0]["gauges"]["retained"].update(maximum=0.01), 2, "NO")
    one(lambda r: r[8.0]["gauges"]["hint_free"].update(maximum=1.2), 3, "NO")
    one(lambda r: r[2.0]["gauges"]["hint_free"].update(last=0.8), 4, "NO")
    one(lambda r: r[8.0]["gauges"]["hint_free"].update(last=0.5), 5, "NO")
    one(lambda r: r[2.0]["gauges"]["hint_free"].update(first_round_at_least_half=9), 6, "NO")
    one(lambda r: r[8.0]["gauges"]["usage"].update(last=0.9) or r[2.0]["gauges"]["usage"].update(last=0.7), 7, "NO")
    one(lambda r: r[8.0].update(exact_share=0.98), 8, "NO")
    one(lambda r: r[2.0].update(steps_per_hour=80000), 9, "NO")
    one(lambda r: r[2.0].update(steps=25000), 1, "NO")
    r = {2.0: _pool(1.0, 2, 0.05), 8.0: _pool(0.95, 8, 0.05)}; r[8.0]["gauges"]["hint_free"].update(first_round_at_least_half=None, last=0.4); assert G.verdict(r)[6]["reading"] == "yes", "2 GiB reaches 0.5, 8 GiB never does: no later"
    only = G.verdict({2.0: _pool(1.0, 2, 0.05)}); assert [x["reading"] for x in only] == ["not read"] * 10, "a pool that was not run reads 'not read', never yes"
    silent = {2.0: _pool(1.0, 2, 0.05), 8.0: _pool(0.95, 8, 0.05)}
    for k in ("retained", "hint_free", "usage"): silent[2.0]["gauges"][k].update(readings=0, first=None, last=None, minimum=None, maximum=None)
    got = [x["reading"] for x in G.verdict(silent)]; assert got[0] == "NO" and got[2] == got[3] == got[4] == got[6] == got[7] == "not read" and got[5] == "yes", got


def test_the_page_head_is_locked_by_the_sha256_written_before_the_run():
    t = open(os.path.join(DOCS, "OFFLOAD_GAUGE_TEST.md")).read(); head = t.split("\n## Result\n")[0]
    want = open(os.path.join(DOCS, "results", "offload_gauge_hash.txt")).read().strip()
    assert hashlib.sha256((head.rstrip("\n") + "\n").encode()).hexdigest() == want
    for line_kind, text in G.LINES: assert text in t, "every reading line of the module is on the page word for word: " + text
    assert G.PR_DIFF_SHA256 in t and "vllm_pr71179_vllm_only.diff" in t


def test_a_whole_pool_run_against_the_fake_engine_saves_the_cell_with_its_gauge_log_and_the_report_reads_it_back():
    import io, contextlib
    mods, calls = _fake_with_metrics(lambda: [_M(name=G.HINT_FREE, labels={}, value=0.5), _M(name=G.RETAINED, labels={}, value=0.0), _M(name=G.USAGE, labels={}, value=0.0)])
    d = tempfile.mkdtemp(); say = []
    with T124._installed(mods):
        s = G.run_pool(2.0, d, sessions=3, steps=2, tag="_smoke", say=say.append, meter=G.B.FakeMeter(100.0))
    assert G.LABEL not in G.B.CELLS, "the pinned module's cell table must be left as it was after a pool run"
    assert calls["init"][0]["kv_offloading_size"] == 2.0 and s["pool_gib"] == 2.0 and s["steps"] == 6 and s["gauges"]["hint_free"]["last"] == 0.5 and s["gauges"]["retained"]["maximum"] == 0.0
    path = os.path.join(d, "offload_gauge_pool_2_smoke.json"); c = json.load(open(path))
    assert c["pool_gib"] == 2.0 and len(c["gauge_log"]) == 2 and c["engine"]["kv_offloading_size_gib"] == 2.0 and G.HINT_FREE in c["metric_names_before_cell"] and c["idle_after"][G.HINT_FREE] == 0.5
    assert any(l.startswith("GAUGE hint_free") for l in say) and any(l.startswith("SAVED") for l in say)
    back = G.load_pool(path); assert back["gauges"]["hint_free"]["readings"] == 2 and back["steps"] == 6
    out = []; v = G.print_report({2.0: back}, say=out.append); assert [x["reading"] for x in v] == ["not read"] * 10 and any("pool 2 GiB" in l for l in out)
