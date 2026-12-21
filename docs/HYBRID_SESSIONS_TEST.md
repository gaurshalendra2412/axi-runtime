# Test 60: how many sessions one GPU holds for a hybrid model, counted in bytes
## Recorded 21 Dec 2026

**Idea of the framework: Rajnish Choubey. Code, tests and measurements: Shalendra Gaur with an AI coding assistant (a tool). Byte accounting for the model: AutomatosX.**

## What this is, in plain words
AXI is a layer on the host side, for the company that runs the model: the host holds the exact state of the job and rebuilds a short prompt from it at every step, so the prompt the model sees stays flat from the first step on (2,824 tokens a step over the 1,500 steps of the long Gemini run). The model and the serving engine are unchanged.

[Test 29](GPU_SESSIONS_TEST.md) and [Test 30](TPU_SESSIONS_TEST.md) counted how many sessions fit in a chip's memory for a model whose memory per session is a KV cache that grows with the prompt. In the [Dynamo discussion #19684](https://github.com/ai-dynamo/dynamo/discussions/19684) Pzalms (11 Dec 2026) pointed out that a hybrid model also keeps a **state of fixed size for every live session**, and AutomatosX (19 Dec 2026) gave the sizes for Qwen3.8-27B. This page adds that term and counts again, in bytes.

## The accounting (AutomatosX's; Qwen3.8-27B NVFP4, one GPU, BF16 KV, FP32 Gated DeltaNet state, no prefix sharing)
* Only 16 of the model's 64 layers store attention KV: 2 x 16 x 4 kv heads x 256 head size x 2 bytes = **65,536 bytes for every token a session keeps**.
* The other 48 layers (Gated DeltaNet) keep a state per live session whatever the prompt length: 48 x 48 x 128 x 128 x 4 bytes (FP32) = 144 MiB, plus a convolution history of 48 x 10,240 x 3 x 2 bytes (BF16) = 2.8125 MiB. Together **153,944,064 bytes (146.8125 MiB)**, the KV of 2,349 tokens.
* A session's bytes = tokens x 65,536 + 153,944,064.
* The T4 of Test 29 had 15,474,688,000 bytes free (`docs/results/gpu_sessions.json`). The count below is session memory alone: nothing is taken out for model weights or allocator overhead, and no prefix is shared.

## Result
*Arithmetic from the formulas above, recomputed by a test from `docs/results/hybrid_sessions.json`. Nothing was allocated on a GPU for this page; Test 29 shows what real allocation did against its formula (430 sessions held against 445 by formula at 2,824 tokens).*

| prompt kept per session | tokens | MiB per session | sessions in the T4's free bytes | bytes against the AXI step |
|---|---|---|---|---|
| AXI step | 2,824 | 323.3125 | **45** | 1.00 |
| kept chat at 32,768 | 32,768 | 2,194.8125 | 6 | 6.79 |
| kept chat at 131,072 | 131,072 | 8,338.8125 | 1 | 25.79 |
| kept chat at 262,144 | 262,144 | 16,530.8125 | 0 | 51.13 |
| kept chat, mean of the long run | 476,835 | 29,949.0000 | 0 | **92.63** |
| kept chat, largest of the long run | 949,591 | 59,496.2500 | 0 | 184.02 |

A 0 means that one session of that length is larger than the card's free bytes.

The same count with the Gated DeltaNet state held in BF16 instead of FP32 (a variant; the fixed state is then 74.8125 MiB, the KV of 1,197 tokens):

| prompt kept per session | tokens | MiB per session | sessions in the T4's free bytes | bytes against the AXI step |
|---|---|---|---|---|
| AXI step | 2,824 | 251.3125 | **58** | 1.00 |
| kept chat at 32,768 | 32,768 | 2,122.8125 | 6 | 8.45 |
| kept chat at 131,072 | 131,072 | 8,266.8125 | 1 | 32.89 |
| kept chat at 262,144 | 262,144 | 16,458.8125 | 0 | 65.49 |
| kept chat, mean of the long run | 476,835 | 29,877.0000 | 0 | **118.88** |
| kept chat, largest of the long run | 949,591 | 59,424.2500 | 0 | 236.46 |

## What this says
* **In bytes, the kept chat at the long run's mean length takes 92.6 times the memory of one AXI step (118.9 times if the state is held in BF16).** The token ratio is 476,835 / 2,824 = 168.85. The difference between the two is the fixed state, which a kept chat and an AXI session both pay. The "about 169 times in memory" of Tests 29 and 30 holds for a model whose memory per session is KV alone; **for this hybrid model the figure to quote is 92.6 times.** It is still the difference between 29.25 GiB and 323 MiB for one session.
* At shorter lengths the ratio is smaller and still large: 25.8 times at 131,072 tokens and 51.1 times at 262,144 (FP32 state). AutomatosX notes that the 476,835-token row is beyond this model's context limit; the two longest rows are the lengths of the Gemini long run, counted for comparison.
* **What AXI changes is the per-token term**: the rebuilt prompt keeps it at 2,824 tokens at every step. The fixed state is set by the model and the engine, and it is the same for a kept chat and for AXI. Alone, with no tokens at all, it would hold this T4 to 100 sessions (FP32 state) or 197 (BF16 state). At the AXI step the fixed state is 45 % of a session's bytes with FP32 state (30 % with BF16), and the saving against a kept chat grows with the length the chat keeps.
* The precision of the state is a setting of the engine. It moves the ratio between 92.6 and 118.9 and the T4 count between 45 and 58, so the count is quoted with its precision.

## Other figures, the same kind of arithmetic
* TreeWY (Thomson Reuters, [arXiv 2608.20961](https://arxiv.org/pdf/2608.20961)) gives, in BF16, a fixed Gated DeltaNet state of 30 MiB per sequence for Qwen3.5-35B-A3B at 20 KiB of KV per token, and 90 MiB at 30 KiB per token for Qwen3.5-397B-A17B. Divided, that is the KV of 1,536 and 3,072 tokens (our division). The Qwen3.8-27B fixed state above is the KV of 1,197 to 2,349 tokens, the same order.
* PrefixChain (CUHK, Peking University, HKUST, [arXiv 2611.40264](https://arxiv.org/pdf/2611.40264)) gives a Qwen3.8-27B checkpoint of approximately 75 MiB with BF16 states, equal to the KV of about 1.2K tokens. The BF16 variant above computes 74.8125 MiB, the KV of 1,197 tokens. The paper does not give the breakdown, so the match is ours.
* What the per-token term costs in practice: Microsoft M365 Research and IISc ([arXiv 2610.22863](https://arxiv.org/pdf/2610.22863)) estimate a per-session KV working set of about 25.7 GiB at the median and 81.6 GiB at P99 for Deep Research sessions, using a Llama-2-70B KV layout (an estimate, not measured memory). HKUST, Alibaba and ByteDance ([arXiv 2608.15127](https://arxiv.org/pdf/2608.15127)) report that one Claude Code session on a large model such as DeepSeek-V4 can use up to 11 GB of GPU memory for KV cache.

## Rerun
`cd python && PYTHONPATH=. python3 -m axi.experiments.hybrid_sessions` rewrites `docs/results/hybrid_sessions.json` and prints the table; `python/tests/test_hybrid_sessions.py` recomputes every figure on this page from the formulas.
