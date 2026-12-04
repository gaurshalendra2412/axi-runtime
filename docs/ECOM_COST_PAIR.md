# Test 51: AXI-style host around E-CommerceBench (Qwen team), 60 simulated days, the benchmark's own agent against the host-side layer, one model (plan written BEFORE the run, 4 Dec 2026)

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are Shalendra Gaur's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users; the model is unchanged, and the layer is for short jobs and long ones from the first step. The plan below was written before the paired run started (sha256 of that file as written: `74e3e7031c11a70a2b68561520f25533df5acd10b41666768caca795498f7ecf`); it is committed here together with its result, and only this header was adapted for the repository. The Result goes below the line at its end.*

## What is compared

- **Benchmark** E-CommerceBench (QwenLM/E-CommerceBench), pinned at commit b84678071c424fc94713b0a9e1ae86c519bd74c7, environment seed 20260122, 60 simulated days, unchanged tools and kernel.
- **Model** gemini-3.8-flash (reasoning effort "low"), one provider key. The simulated suppliers use the same model, as in the benchmark's own configuration.
- **Arm B** the benchmark's own agent, unchanged, with its own context management (trigger at 120K tokens).
- **Arm A** an AXI-style host around the same model and the same tools. The host keeps exact copies of the latest simulator results, rebuilds a short prompt at every step, and executes the model's tool call through the benchmark's own tool manager. Runner file: axi_ecom_arm.py, 15,924 bytes, sha256 061839dcb4d755cec9bc3b2759ee09f5ccdc30299ab3a8e15b437d63264c421f. The prompt is sent as four messages (system, stable block, short acknowledgement, live block) so that a provider that caches a repeated prefix can reuse the stable part.
- Both arms get state only through the benchmark's own tools; the host does not add any read that B does not have.

## Readings, fixed in advance

1. Agent-call dollars per run and per simulated day, at list prices ($0.75/M input, $0.075/M cached input, $3.75/M output), from the provider's usage fields. The supplier-simulator calls are the benchmark's own and are reported separately and in total.
2. Prompt tokens per call (mean and by quarter of the run), total prompt tokens, cached share.
3. Latency per agent call (mean, p90).
4. Final balance and score at day 60, shown for information only (one run per arm).
5. Agent calls per simulated day, tool errors.
6. Balance shown in the prompt against the kernel's balance at each call, shown for information only.

## Expectations written down before the run

- E1. Arm A's prompt per call stays roughly flat; arm B's grows until its context management trims it.
- E2. From the second quarter on, arm A's dollars per agent call are lower than arm B's.
- E3. Over the 60 days, arm A's total agent dollars are lower than arm B's.
- Not claimed: any difference in final balance. Not expected: lower latency for arm A.

## Limits stated up front

- One run per arm on one seed; no confidence interval.
- The arm A design went through three versions (v1, v2, v3) while being tuned on days 0 to 10 of this same seed. Costs of those dry runs, at the same horizon (10 simulated days, agent calls): B $0.2387; A v1 $1.0916; A v2 $0.5254; A v3 $0.2696. The registered run uses v3 only and covers 60 days, so days 0 to 10 are one sixth of it.
- Cached-token pricing and hit rates are the provider's; they decide much of the result. A direct probe on this endpoint showed that a repeated prefix is reused only when it ends at a message boundary.
- List prices are used for all dollars; the invoice may differ.
- Caps: arm B $5.00, arm A $4.00 (all calls, including supplier simulator). An arm that reaches its cap is reported as stopped at the cap.

## Disclosure of the earlier dry runs (10 simulated days, same seed)

| Run | Agent calls | Agent $ | Mean prompt tokens/call | Cached share |
|---|---|---|---|---|
| B (benchmark's agent) | 43 | 0.2387 | 43,521 | 93% |
| A v1 | 78 | 1.0916 | 18,636 | 1.4% |
| A v2 | 46 | 0.5254 | 14,841 | 0.0% |
| A v3 | 44 | 0.2696 | 16,350 | 57.4% |

---

## Result (4 Dec 2026; everything above this line is the plan as written before the run)

**What this test is.** It runs the host-side layer in front of an unchanged model, over a provider's API, on a benchmark the Qwen team wrote and publishes with its own agent. The tensor-level work, which is Rajnish Choubey's, is not in this repository, and this test does not measure it.

**In one paragraph.** Over 60 simulated days both arms ran to the end (termination `env_completed`). The AXI-style host sent **5.5 times fewer prompt tokens** than the benchmark's own agent (3,536,752 against 19,392,451), made 22 % fewer model calls (242 against 311) and cost **32 % less on the agent side** at list prices ($1.3960 against $2.0469). Its prompt per call stayed between 13,941 and 15,671 tokens in every quarter of the run, where the benchmark agent's ranged from 47,064 to 81,847 (largest single prompt 43,343 against 102,548), and every tool result it executed cost 2.4 times less ($0.00264 against $0.00636). Of the plan's three expectations, E2 (cheaper per call from the second quarter on) and E3 (cheaper over the 60 days) held, and E1 held for the host's flat prompt. Final balances were 118,329.33 (host) and 116,545.79 (benchmark agent); the plan made no claim on that difference and none is made.

### How it was run
Model `gemini-3.8-flash` (reasoning effort `low`) for both arms and for the benchmark's simulated suppliers, in a Colab runtime (a paid key), one run per arm, the runner `python/axi/experiments/axi_ecom_arm.py` (15,924 bytes, sha256 `061839dcb4d755cec9bc3b2759ee09f5ccdc30299ab3a8e15b437d63264c421f`, the file that ran), benchmark commit `b84678071c424fc94713b0a9e1ae86c519bd74c7`, environment seed 20260122. The registered run used the third version of the host (v3) only. The figures are the provider's usage fields at the list prices in the plan, summed from the runs' `usage.jsonl` files; they are saved as `docs/results/ecom_cost_pair.json`, and the totals, ratios and tables below are recounted from that file by `python/tests/test_ecom_cost_result.py`. The per-call rows stay in the Colab session; their sizes and hashes are in the saved file. A few figures below were read from those rows in the session and are not in the saved file, so the test does not recount them: the tool counts in item 4 of "What the numbers show", the balance-gap counts and gaps in item 5, and the fact that the 603-second call was a single hung call at day 34.

### The two arms, 60 days

| | B (the benchmark's own agent) | A (AXI-style host) | A / B |
|---|---|---|---|
| Agent model calls | 311 | 242 | 0.78 |
| **Agent dollars** | $2.0469 | **$1.3960** | **0.68** |
| Supplier-simulator dollars (36 calls each) | $0.2387 | $0.4638 | 1.94 |
| Total dollars, both | $2.2856 | $1.8598 | 0.81 |
| **Prompt tokens, total** | 19,392,451 | **3,536,752** | **0.18 (5.5 times fewer)** |
| Prompt tokens per call, mean | 62,355 | 14,615 | 0.23 |
| Largest single prompt | 102,548 | 43,343 | |
| Cached share of prompt tokens | 95.7 % | 55.4 % | |
| Output tokens (agent) | 9,294 | 17,550 | 1.89 |
| Agent dollars per model call | $0.00658 | $0.00577 | 0.88 |
| Tool results executed | 322 | 528 | |
| Tool results per model call | 1.04 | 2.18 | |
| **Agent dollars per tool result executed** | $0.00636 | **$0.00264** | **0.42** |
| Latency per call, mean / median / p90 / max (s) | 3.7 / 2.7 / 6.6 / 36 | 7.0 / 2.8 / 8.1 / 603 | |
| Wall time (s) | 1,538 | 2,304 | |
| Final balance at day 60 | 116,545.79 | 118,329.33 | +1.5 % |
| Final score | 1.1654579 | 1.1832933 | |

The 603-second maximum for the host is one call that hung at day 34 and returned after the client's timeout; without it the host's mean latency is about 4.5 s and its wall time about 1,700 s.

By quarter of the simulated run (agent calls only):

| Days | B calls | B mean prompt | B cached | B $/call | A calls | A mean prompt | A cached | A $/call |
|---|---|---|---|---|---|---|---|---|
| 0-14 | 90 | 81,847 | 96 % | 0.0083 | 79 | 15,671 | 44 % | 0.0074 |
| 15-29 | 79 | 51,262 | 95 % | 0.0057 | 60 | 14,163 | 60 % | 0.0051 |
| 30-44 | 77 | 63,860 | 96 % | 0.0064 | 56 | 14,173 | 60 % | 0.0052 |
| 45-60 | 65 | 47,064 | 94 % | 0.0054 | 47 | 13,941 | 66 % | 0.0045 |

Cumulative agent dollars up to simulated day D (model calls in brackets):

| D | B | A | A / B |
|---|---|---|---|
| 10 | $0.553 (68) | $0.500 (62) | 0.90 |
| 20 | $0.960 (122) | $0.741 (110) | 0.77 |
| 30 | $1.224 (173) | $0.914 (143) | 0.75 |
| 40 | $1.562 (227) | $1.090 (177) | 0.70 |
| 50 | $1.864 (276) | $1.269 (213) | 0.68 |
| 60 | $2.047 (311) | $1.396 (242) | 0.68 |

### The plan's expectations, judged
- **E1** (the host's prompt per call stays roughly flat; the benchmark agent's grows until its context management trims it): the first half held. The host's mean prompt was 15,671, 14,163, 14,173 and 13,941 tokens by quarter. The benchmark agent's did not grow steadily (81,847, 51,262, 63,860, 47,064; peak 102,548); its mean was 4.3 times the host's.
- **E2** (from the second quarter on, the host's dollars per call are lower): held in every quarter, by about 10 % to 19 %, and in the first quarter too (0.0074 against 0.0083).
- **E3** (the host's total agent dollars over 60 days are lower): held, $1.396 against $2.047, 31.8 % lower.
- **Not expected:** lower latency for the host. Its per-call latency was not lower (the table above).
- **Not claimed:** any difference in final balance. One run each, and the simulated suppliers are model calls, so the two runs do not stand on identical ground.

### What the numbers show
1. **Prompt size.** The host's prompt is built from the state it holds, so it stays at the size of that state: 13,941 to 15,671 tokens per call in every quarter of a 60-day run, with a largest single prompt of 43,343 tokens. The benchmark agent's chat reached 102,548.
2. **Tokens and dollars.** Prompt tokens fell 5.5 times and agent dollars 1.47 times. The gap is the provider's cache pricing: the benchmark agent's long chat is 95.7 % cached, at a tenth of the input price, so its tokens were cheap ones; of the host's $1.40 about $1.18 is uncached input. At list prices with no cache discount for either arm, the same measured tokens would cost about $14.58 for B and $2.72 for A, 5.4 times (arithmetic on the measured tokens, not a measured run).
3. **Per call and per tool result.** The host's call was 12 % cheaper ($0.00577 against $0.00658), and it executed 2.18 tool results per model call against 1.04, so per tool result executed it was 2.4 times cheaper. (This per-result reading was not in the plan; it is descriptive.)
4. **Also measured.** The 36 supplier-simulator calls cost more in the host's run ($0.4638 against $0.2387; the cause was not examined), so counting both kinds of call the host's total is 18.6 % lower ($1.8598 against $2.2856). The host wrote more output per call (17,550 output tokens in all against 9,294; about 73 per call against 30). The tool mix differed: the host ran `publish_to_store` 76 times against 12 and `check_store_status` 109 against 26. Tool errors: 0 for the benchmark agent; 1 logged argument error for the host (`publish_to_store`, missing `store_id`).
5. **What the two arms see.** Both arms learn state only through the benchmark's own tools, so this test reads cost and tokens, not state accuracy. The balance shown in the prompt against the kernel's balance at each call is in the analysis helper's output (equal on 25 of 241 calls for the host, 59 of 310 for the benchmark agent; mean absolute gap $5,079 against $9,529, both reflecting the days between checks); no reading is drawn from it.

### Scope
One run per arm on one seed, so there is no confidence interval. The two arms behave differently in this benchmark (the tool mix above), so the comparison is between two agents, one of them wrapped in the host-side layer. The host was developed on days 0 to 10 of this same seed (v1 to v3, costs in the plan); the run reported here is v3 over the full 60 days. Cached-token pricing and hit rates are the provider's and move the dollar figure: with no cache discount the gap is larger, and with a deeper one it is smaller. Dollars are list prices, not an invoice. The run is not an entry for the benchmark's leaderboard: its model, route and agent differ from the benchmark's own settings. Registered runs cost $4.15 at list prices (B $2.29, A $1.86).

### Files
`docs/results/ecom_cost_pair.json` (the figures), `python/axi/experiments/axi_ecom_arm.py` (the runner), `python/tests/test_ecom_cost_result.py` (recounts the figures and checks that nothing above the line changed). A second Gemini-priced benchmark pair is on [Test 52](VENDING_BENCH_PAIR.md). **Rerun it with your own key:** [`python/colab/axi_ecom_vending_rerun.ipynb`](../python/colab/axi_ecom_vending_rerun.ipynb) ([open in Colab](https://colab.research.google.com/github/gaurshalendra2412/axi-runtime/blob/main/python/colab/axi_ecom_vending_rerun.ipynb)) runs both pairs on a Gemini key from Colab Secrets and prints your figures next to the saved ones (a short check of about $1.50 by default; `python/axi/experiments/rerun_summary.py` builds the tables, checked by `python/tests/test_rerun_summary.py`).
