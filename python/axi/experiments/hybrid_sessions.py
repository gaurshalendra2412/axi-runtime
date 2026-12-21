"""Test 60 (docs/HYBRID_SESSIONS_TEST.md): sessions per GPU for a hybrid model, counted in bytes.
A hybrid model (Qwen3.8-27B: 64 layers, 16 of them full attention and 48 Gated DeltaNet) keeps two kinds of memory for a live session: a KV cache that grows by the same number of bytes for every token the
session keeps, and a state of fixed size per session whatever the prompt length. The byte accounting below is AutomatosX's (ai-dynamo/dynamo discussion #19684, 19 Dec 2026): BF16 KV, FP32 Gated DeltaNet state,
BF16 convolution history, no prefix sharing. This script is arithmetic only: it allocates nothing and runs no model. A variant with BF16 state is counted next to it, because the byte ratio depends on that choice."""
import json
import os

MIB = 1 << 20
AXI_TOKENS = 2824                        # measured prompt tokens a step with AXI (GEMINI_LONG_TEST.md)
KEPT_MEAN, KEPT_PEAK = 476835, 949591    # measured kept-chat prompt tokens (mean, largest) of the same run
LENGTHS = {"AXI step": AXI_TOKENS, "kept chat at 32,768": 32768, "kept chat at 131,072": 131072, "kept chat at 262,144": 262144,
           "kept chat, mean of the long run": KEPT_MEAN, "kept chat, largest of the long run": KEPT_PEAK}
# the attention part: 16 of the 64 layers store KV (layers, kv heads, head dim), 2 bytes a number
FULL_ATTN_LAYERS, KV_HEADS, HEAD_DIM, KV_BYTES = 16, 4, 256, 2
# the Gated DeltaNet part: 48 layers, 48 heads, a 128 x 128 state each (FP32 = 4 bytes), and a convolution history in BF16
GDN_LAYERS, GDN_HEADS, GDN_DK, GDN_DV = 48, 48, 128, 128
CONV_CHANNELS, CONV_HISTORY, CONV_BYTES = 10240, 3, 2
STATE_DTYPES = {"FP32 state (AutomatosX's setup)": 4, "BF16 state (a variant)": 2}
# the free bytes of the Tesla T4 of Test 29, after the model was removed: docs/results/gpu_sessions.json, "free_bytes_without_the_model"
T4_FREE_BYTES = 15474688000

# the same kind of arithmetic from other published figures (docs/HYBRID_SESSIONS_TEST.md, "Other figures")
CROSS_CHECKS = {
    "TreeWY, Qwen3.5-35B-A3B": dict(fixed_mib=30, kv_kib_per_token=20),
    "TreeWY, Qwen3.5-397B-A17B": dict(fixed_mib=90, kv_kib_per_token=30),
}


def kv_bytes_per_token():
    return 2 * FULL_ATTN_LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES


def fixed_bytes(state_nbytes):
    """Bytes of state one live session holds whatever its prompt length: the Gated DeltaNet state plus the convolution history."""
    return GDN_LAYERS * GDN_HEADS * GDN_DK * GDN_DV * state_nbytes + GDN_LAYERS * CONV_CHANNELS * CONV_HISTORY * CONV_BYTES


def session_bytes(tokens, state_nbytes):
    return tokens * kv_bytes_per_token() + fixed_bytes(state_nbytes)


def sessions_fit(free_bytes, tokens, state_nbytes):
    return int(free_bytes // session_bytes(tokens, state_nbytes))


def build(free_bytes=T4_FREE_BYTES):
    kv = kv_bytes_per_token()
    out = dict(free_bytes=free_bytes, kv_bytes_per_token=kv, variants={})
    for name, nb in STATE_DTYPES.items():
        fixed = fixed_bytes(nb)
        rows = {}
        for label, t in LENGTHS.items():
            sb = session_bytes(t, nb)
            rows[label] = dict(tokens=t, session_bytes=sb, session_mib=sb / MIB, sessions_fit=sessions_fit(free_bytes, t, nb),
                               bytes_ratio_to_axi_step=sb / session_bytes(AXI_TOKENS, nb))
        out["variants"][name] = dict(state_nbytes=nb, fixed_bytes=fixed, fixed_mib=fixed / MIB, fixed_in_kv_tokens=fixed / kv,
                                     ceiling_at_zero_tokens=int(free_bytes // fixed), rows=rows)
    out["token_ratio"] = KEPT_MEAN / AXI_TOKENS
    out["cross_checks"] = {k: dict(v, fixed_in_kv_tokens=v["fixed_mib"] * 1024 / v["kv_kib_per_token"]) for k, v in CROSS_CHECKS.items()}
    return out


def main(out_path=None, say=print):
    res = build()
    if out_path is None:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "docs", "results", "hybrid_sessions.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    for name, v in res["variants"].items():
        say(f"{name}: fixed state {v['fixed_mib']} MiB = {v['fixed_in_kv_tokens']:.0f} KV tokens; ceiling at zero tokens {v['ceiling_at_zero_tokens']} sessions")
        for label, r in v["rows"].items():
            say(f"  {label:38s} {r['tokens']:>8,} tokens  {r['session_mib']:>11,.4f} MiB  fit {r['sessions_fit']:>3}  x{r['bytes_ratio_to_axi_step']:.2f}")
    say(f"token ratio {res['token_ratio']:.2f}")
    return res


if __name__ == "__main__":
    main()
