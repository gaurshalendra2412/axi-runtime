# AXI result card: 6.5 to 26 times cheaper per verified step than a kept chat with a warm cache, 61 to 79 times than a cold one

*The architecture is Rajnish Choubey's; the tests and every measurement were built and run by Shalendra Gaur, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users. The model is unchanged, and every claim below is about the state the host holds. It fits any LLM application that holds state, short jobs and long, from the first step, and developers can already use it in their own projects (`pip install axi-runtime`). Written 22 Dec 2026 from saved results: no model was called for this page and nothing was bought. Check: `python/tests/test_result_card.py`.*

**In one paragraph.** One job of 400 steps that edit a held list from requests written in plain sentences, on Gemini 3.8 Flash, run three ways: the host holds the state (AXI), the chat is kept and its cache is cold, the chat is kept and its cache is warm. Counted per step whose state was exactly right, every call included, and priced at the published list prices of Google, Anthropic and xAI, the host-held state costs 6.5 to 26 times less than the kept chat with a warm cache and 61 to 79 times less than the cold one. Google's own bill for the day the AXI and cold-chat cells ran agreed with our logs to 1.25 percent. The state the host held was exact on 400 of 400 steps; the state of the kept chat, with each reply applied as written, on 260 of 400 steps (warm) and 328 of 390 (cold).

## What one verified step costs

Fresh prompt tokens at the input price, cached ones at the cached price, output tokens (visible and thinking) at the output price, divided by the steps whose state was exactly right. Dollars.

| model (list price, $ a million tokens: input / cached / output) | AXI (host-held state) | kept chat, cache warm | times AXI | kept chat, cache cold | times AXI |
|---|---|---|---|---|---|
| Gemini 3.8 Flash (0.75 / 0.075 / 3.75) | $0.0014 | $0.0148 | 10.4 | $0.0870 | 61.2 |
| Claude Sonnet 5.5 (2 / 0.1 / 10) | $0.0038 | $0.0246 | 6.5 | $0.2319 | 61.2 |
| Claude Opus 5.5 (4 / 0.2 / 20) | $0.0076 | $0.0492 | 6.5 | $0.4638 | 61.2 |
| Grok 4.3 (1.25 / 0.2 / 2.5) | $0.0018 | $0.0357 | 19.5 | $0.1448 | 79.1 |
| Grok 4.7 (2 / 0.5 / 6) | $0.0032 | $0.0840 | 26.1 | $0.2317 | 72.1 |

Steps with the exactly right state: AXI 400 of 400; kept chat warm 260 of 400; kept chat cold 328 of 390 (the cold run stopped at its dollar cap). Details, prices and the page each was read on: [`PRICE_CHECK.md`](PRICE_CHECK.md). The one bill we have read, Google's, is on [`BILLING_CHECK.md`](BILLING_CHECK.md): on the day of the cache pair test Google charged ₹2,805.00 (about $29.45) against $29.09 from our logs.

## The same gap in tokens, time, memory and sessions

* **A 1,500-step job with a heavy turn at every step (Gemini 3.8 Flash).** The AXI prompt stayed at about 2,824 tokens a step; the kept chat's prompt averaged 476,835 over its 457 turns (169 times more). The held state was exact on 1,500 of 1,500 steps. The kept chat was exact on its first 222 turns, then slipped on 15 of 457, every slip at a prompt of 463,161 tokens or more. Median time to first token: 2.27 s with AXI, 5.06 s for the kept chat over all its turns. [`GEMINI_LONG_TEST.md`](GEMINI_LONG_TEST.md)
* **Memory on a hybrid model (sizes from AutomatosX for Qwen3.8-27B).** One AXI-step session is 323.3 MiB; a kept chat of 131,072 tokens is 25.8 times more bytes, with the fixed state of the model counted in both. [`HYBRID_SESSIONS_TEST.md`](HYBRID_SESSIONS_TEST.md)
* **Sessions on one chip.** One NVIDIA L4 with vLLM held 256 sessions at once and every one of the 25,557 steps was exact. [`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md)
* **Six ways of keeping the state on a 14B model, one L4, 600-step jobs.** The prompt was 413.7 tokens a step with AXI against 8,228.8 for the kept chat, at 0.3034 s a step against 1.7224 s and 21.8 board joules a step against 123.1. The kept chat reached its 16,000-token limit at steps 367 to 418; the summary, window and retrieval arms ran all 600 steps and sent 910 to 2,396 tokens a step. The state the host held was exact on every step in every arm, because the same gate and repair ran in all six. [`MEMORY_ARMS_TEST.md`](MEMORY_ARMS_TEST.md)
* **Endurance.** A 7B model over 80,000 steps in four jobs of 20,000: the held state exact on 80,000 of 80,000. [`ENDURANCE_7B_TEST.md`](ENDURANCE_7B_TEST.md)

## What is measured and what is arithmetic

The token counts and the verified-step counts are measured, on Gemini 3.8 Flash, and Google's bill confirms them in total. The dollar figures are those counts times the providers' own list prices, typed from their price pages on 26 Nov 2026. No Anthropic or xAI bill was read and the job was not run on their models; a run of the same job on another model replaces the token counts with that model's own, and the ratios between the arms are the host's choice of what to put in the prompt.

## Run it on your workload

[`AXI_PILOT_OFFER.md`](AXI_PILOT_OFFER.md): one workload in, one page out with both arms side by side, in your own prices. Write to gaur.shalendra2412@gmail.com with one sentence on the workload.

## Check it

1. `python -m pytest python/tests/test_result_card.py` recomputes the table above from the saved result files and the prices in `docs/results/price_check.json`, and checks every other figure against the page it comes from.
2. The saved 4,000-step run replays in a few seconds with no key, no model and no GPU (`python3 quickstart_replay.py` in the `python` folder).

Back to the [README](../README.md).
