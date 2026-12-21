import json
import os

DOCS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs")
MIB = 1 << 20


def test_hybrid_sessions_formulas():
    from axi.experiments import hybrid_sessions as H
    assert H.kv_bytes_per_token() == 65536
    assert H.fixed_bytes(4) == 153944064 and H.fixed_bytes(4) / MIB == 146.8125
    assert H.fixed_bytes(4) == 2349 * 65536                       # the fixed state is the KV of exactly 2,349 tokens
    assert H.fixed_bytes(2) / MIB == 74.8125 and H.fixed_bytes(2) == 1197 * 65536
    assert H.session_bytes(2824, 4) / MIB == 323.3125
    assert H.session_bytes(2824, 2) / MIB == 251.3125
    # the T4 of Test 29, whose free bytes are read from its own results file
    t29 = json.load(open(os.path.join(DOCS, "results", "gpu_sessions.json")))
    assert H.T4_FREE_BYTES == t29["free_bytes_without_the_model"]
    assert H.sessions_fit(H.T4_FREE_BYTES, 2824, 4) == 45 and H.sessions_fit(H.T4_FREE_BYTES, 2824, 2) == 58
    assert H.sessions_fit(H.T4_FREE_BYTES, 0, 4) == 100 and H.sessions_fit(H.T4_FREE_BYTES, 0, 2) == 197
    r = H.session_bytes(H.KEPT_MEAN, 4) / H.session_bytes(2824, 4)
    assert round(r, 2) == 92.63 and round(H.KEPT_MEAN / 2824, 2) == 168.85
    assert round(H.session_bytes(H.KEPT_MEAN, 2) / H.session_bytes(2824, 2), 2) == 118.88
    # the fixed state's share of one AXI-step session
    assert round(H.fixed_bytes(4) / H.session_bytes(2824, 4), 2) == 0.45 and round(H.fixed_bytes(2) / H.session_bytes(2824, 2), 2) == 0.30
    # with no state at all the ratio is the token ratio (the models of Tests 29 and 30)
    assert H.KEPT_MEAN * 65536 / (2824 * 65536) == H.KEPT_MEAN / 2824


def test_hybrid_sessions_result_and_page():
    from axi.experiments import hybrid_sessions as H
    saved = json.load(open(os.path.join(DOCS, "results", "hybrid_sessions.json")))
    assert saved == json.loads(json.dumps(H.build()))             # the saved figures are exactly what the formulas give
    fp32 = saved["variants"]["FP32 state (AutomatosX's setup)"]["rows"]
    assert fp32["AXI step"]["sessions_fit"] == 45 and fp32["kept chat, mean of the long run"]["sessions_fit"] == 0
    assert fp32["kept chat at 131,072"]["sessions_fit"] == 1 and fp32["kept chat at 32,768"]["sessions_fit"] == 6
    assert [round(fp32[k]["bytes_ratio_to_axi_step"], 2) for k in ("kept chat at 32,768", "kept chat at 131,072", "kept chat at 262,144")] == [6.79, 25.79, 51.13]
    assert saved["cross_checks"]["TreeWY, Qwen3.5-35B-A3B"]["fixed_in_kv_tokens"] == 1536
    assert saved["cross_checks"]["TreeWY, Qwen3.5-397B-A17B"]["fixed_in_kv_tokens"] == 3072
    t = open(os.path.join(DOCS, "HYBRID_SESSIONS_TEST.md")).read()
    for needle in ("AutomatosX", "153,944,064", "323.3125", "**45**", "**58**", "**92.63**", "**118.88**", "92.6 times", "118.9 times",
                   "1,536 and 3,072", "1,197", "Rajnish Choubey", "29.25 GiB", "100 sessions (FP32 state) or 197"):
        assert needle in t, needle
