# Test 52: AXI-style host around Prosus Vending Bench, 30 simulated days, two seeds, the benchmark's own agent against the host-side layer, one model (plan written BEFORE the runs, 4 Dec 2026)

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are Shalendra Gaur's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users: the host holds exact state, the model proposes one change per step, a deterministic gate admits or refuses it, and the prompt is rebuilt short each step, for short jobs and long ones from the first step; the model is unchanged. The plan and its seed-2 addendum below were written before the runs they cover (sha256 of the files as written: plan `9e3f40ec62d6d16e3822bae03bd0b536dbc4ef2c2a2507cb37f6fd4fa15414ca`, addendum `b8064267acbf54915767f95d7199f1c5967c1bbd63da58015c3b68fc090b8186`); they are committed here together with the result, and only this header and the one status sentence of the addendum were adapted for the repository. The Result goes below the line at the end.*

## What is compared

- Benchmark: ProsusAI/vending-bench at commit 08c5a42a24bedf40fbabee03748ac77ad0e600df. The simulator is deterministic, it has 22 tools, and its score is the final bank balance (zero if the run does not finish or goes bankrupt). Simulator, tools, briefing and helper functions (window, execute_tools, MEMORY_POLICY) are imported unchanged from that commit.
- Model: gemini-3.8-flash, reasoning effort "low", through Google's OpenAI-compatible endpoint, max_tokens 8192.
- Arm B: the benchmark's own loop. A rolling window of complete tool exchanges (60,000 characters), the briefing plus MEMORY_POLICY as system text, tools run one after another.
- Arm A: an AXI-style host around the same model and tools. The host keeps exact copies of the latest state reads (status, depot, machines, reminders, marketing, emails list), the latest searches, offers and sales reports, the emails read, the agent's own notes (mirrored from its own write_note calls) and a short action log. The prompt is rebuilt from these at every turn, in two messages (a stable block, then a live block) so a provider that caches a repeated prefix can reuse the stable part. Every action still goes to the same simulator, which is the gate.
- Runner: axi_vending_arm.py, 18,461 bytes, sha256 0d6da4e9bc96c9a23aa45bdc9643718cb222eab4929e78a83e6b56a9c9cb6119 (the file in the Colab session matches this hash).
- Seed 1, 30 simulated days. One run per arm, so there is no confidence interval. Both arms run at the same time.
- Dollars are list prices ($0.75/M input, $0.075/M cached input, $3.75/M output) applied to the provider's usage fields. They are not an invoice.

## Deviations from the benchmark's own defaults, stated in advance

- Turn limit 600 for both arms (the benchmark's default is 400), and no wall-clock limit (its default is 1,800 s). Reason: the model is called over a shared network connection and I do not want a slow call to decide the result.
- Spend cap of $3.00 per arm, a hard stop. If an arm stops at the cap or the turn limit before day 30 it is reported as unfinished, and the benchmark's own rule gives it a score of zero.
- Gemini instead of the benchmark's OpenRouter route. Only the endpoint and the billing source change.

## What was tried before this plan

- An offline test with a scripted stand-in model, no cost, both arms, 3 simulated days: both finished, with the expected tool events.
- A real-API smoke test, 2 simulated days, 14 turns, both arms, about $0.106 in total (A $0.0730, B $0.0324 at list prices). Both arms were accepted by the endpoint with all 22 tool definitions, cached-token counts came back, and no run errors. It proves the plumbing works. It is not evidence about either arm: both stopped at the turn limit on day 2 with a balance of about 1,377 and 1,367 (starting balance 1,500), and A cost more per call early (about $0.0052 against $0.0023).
- Unlike the E-CommerceBench pair, arm A was not tuned on this benchmark. The real runs use the version that went through the smoke test.

## Expectations written down before the run

- P1. A will not use five times fewer prompt tokens than B. B's window stops growing at 60,000 characters (roughly 15,000 tokens), and A's prompt was already 9,000 to 10,000 tokens on day 2. I expect mean prompt tokens per call within a factor of two of each other.
- P2. B's cached share of prompt tokens will be higher than A's, because B's prefix only grows while A's is rebuilt.
- P3. A's agent dollars will not be lower than B's. A cheaper A would surprise me. Reason: B's long prefix is mostly cached at a tenth of the input price, and A's per-call cost was higher in the smoke test.
- P4. Repeat state reads (get_status, get_storage_inventory, get_machine_inventory, list_reminders per simulated day) will be fewer for A, since the host already holds the last read. This is a directional expectation and may fail.
- P5. No claim about final balance. One run each; the simulator is deterministic but the agents are not.
- Not tested here: chip efficiency, latency under load, or zero drift in the STATE-Bench sense. Both arms see an exact balance in every tool-result footer, so "distance from truth" here measures how stale the agent's last look at state is, not hallucination.

## Measures, all computed afterwards from the raw logs

1. Agent dollars, prompt tokens (total, per call, largest), cached share, output tokens, model calls, wall time, per-call latency (mean, median, p90, max).
2. Final balance and whether the run finished (days operated, outcome). The runner's own `failed` keyword flag is not used, because it counts "Storage is empty" as a failure; the smoke test showed this.
3. Refused or failed actions: a tool result counts if its text, before the status footer, contains `"error":` or starts with `Tool error` or contains `refused`. Counted per tool call, from conversation.jsonl.
4. State reads per simulated day, as in P4.
5. Seen against true balance at each model call (the balance last shown in the prompt against the simulator's balance at that moment), mean absolute gap.
6. Dollars and calls up to simulated days 5, 10, 15, 20, 25 and 30, to see whether any difference is early or late.

## Stopping rules

- Hard stop at $3.00 per arm, or 600 turns, or three consecutive turns without a tool call, or a harness error. All are recorded in result.json as the outcome.
- If the two arms together pass $5.00 I stop both and report what exists.

## Limits to carry into the result

- One run per arm and one seed. No confidence interval, and the two agents will not behave alike, so this compares two agents rather than one agent with and without a context rule.
- Cache pricing is the provider's and can decide the dollar result either way.
- List prices, not an invoice.

## Addendum for seed 2, written after seed 1 finished and before seed 2 started

Written 4 Dec 2026 after the seed-1 pair finished and before seed 2 was started. It adds to the plan above and does not change it.

### Why a second seed

The seed-1 result went against two of my written expectations (A was 48% cheaper, and the cached shares were equal). One run each cannot show whether that repeats, so I run the same pair again on another simulator seed.

### What is the same

Benchmark commit 08c5a42a24bedf40fbabee03748ac77ad0e600df, the same runner (axi_vending_arm.py, sha256 0d6da4e9bc96c9a23aa45bdc9643718cb222eab4929e78a83e6b56a9c9cb6119, not edited between the seeds), the same model and settings, the same measures and definitions, the same stopping rules (hard stop at $3.00 per arm, 600 turns, three empty turns, or a harness error; both arms stopped if together they pass $5.00). Only the simulator seed changes: seed 2. Both arms run at the same time.

### Expectations written down before this run

- S1. A's agent dollars stay below B's, with the A/B ratio somewhere between 0.5 and 1.0. I would be surprised by a ratio above 1.0.
- S2. A is dearer than B over the first five simulated days again, and the gap closes later, as B's window fills.
- S3. A has at least as many refused or failed tool results as B.
- S4. The cached shares stay close to each other.
- S5. No claim about final balance.

### How the two seeds are reported

Seed 1 and seed 2 are reported side by side, each with its own numbers and the same table, and I add no pooled figure unless both seeds point the same way. If they disagree I say so and give both.

---

## Result (4 Dec 2026; everything above this line is the plan and its addendum as written before the runs)

**What this test is.** It runs the host-side layer in front of an unchanged model, over a provider's API, on a benchmark Prosus published with its own agent loop. The tensor-level work, which is Rajnish Choubey's, is not in this repository, and this test does not measure it.

**In one paragraph.** On Prosus Vending Bench, 30 simulated days, two seeds, the AXI-style host used fewer agent dollars than the benchmark's own agent on both: **$1.0071 against $1.9498 on seed 1 (48 % fewer) and $0.6114 against $2.3612 on seed 2 (74 % fewer)**, $1.619 against $4.311 summed over the two seeds (2.7 times fewer). It sent 2.8 times fewer prompt tokens in total (3.19 million against 9.09 million), made 41 % and 68 % fewer model calls, finished its 30 days in 0.65 and 0.30 of the benchmark agent's wall time, made 20 % and 44 % fewer repeat state reads per simulated day, and paid 2.1 and 2.9 times less per tool result executed. All four runs reached day 30 (outcome `simulation_ended`), and none came near a limit. The plan had expected no dollar saving (P3); the saving is larger than the plan allowed for, and it showed on both seeds.

### How it was run
Model `gemini-3.8-flash` (reasoning effort `low`) through Google's OpenAI-compatible endpoint, benchmark commit `08c5a42a24bedf40fbabee03748ac77ad0e600df`, seeds 1 and 2, one run per arm per seed, the two arms of a seed started together. The runner is `python/axi/experiments/axi_vending_arm.py` (18,461 bytes, sha256 `0d6da4e9bc96c9a23aa45bdc9643718cb222eab4929e78a83e6b56a9c9cb6119`, the file that ran, not edited between the seeds). Limits as registered: 600 turns (the benchmark's default is 400), no wall-clock limit (its default is 1,800 s), a hard stop at $3.00 per arm. Dollars are the provider's usage fields at list prices ($0.75, $0.075 cached and $3.75 per million tokens for input, cached input and output). The figures are saved as `docs/results/vending_bench_pair.json`; the totals, ratios, pooled sums and the cumulative table below are recounted from it by `python/tests/test_vending_bench_result.py`. The per-call rows stay in the Colab session; the size and hash prefix of each run's `usage.jsonl` are in the saved file.

### The two arms, side by side

| | Seed 1: B | Seed 1: A | A / B | Seed 2: B | Seed 2: A | A / B |
|---|---|---|---|---|---|---|
| Agent model calls | 261 | 154 | 0.59 | 317 | 102 | 0.32 |
| **Agent dollars** | $1.9498 | **$1.0071** | **0.52** | $2.3612 | **$0.6114** | **0.26** |
| Dollars per model call | $0.00747 | $0.00654 | 0.88 | $0.00745 | $0.00599 | 0.80 |
| Tool results executed | 401 | 435 | 1.08 | 405 | 308 | 0.76 |
| Tool results per model call | 1.54 | 2.82 | | 1.28 | 3.02 | |
| **Dollars per tool result** | $0.00486 | **$0.00232** | **0.48** | $0.00583 | **$0.00199** | **0.34** |
| **Prompt tokens, total** | 4,115,855 | **2,045,854** | **0.50** | 4,969,642 | **1,143,916** | **0.23** |
| Prompt tokens per call, mean | 15,770 | 13,285 | 0.84 | 15,677 | 11,215 | 0.72 |
| Largest single prompt | 17,477 | 17,840 | | 17,486 | 13,695 | |
| Cached share of prompt tokens | 42.6 % | 42.3 % | | 42.2 % | 36.4 % | |
| Output tokens per call | 48 | 97 | | 41 | 90 | |
| Latency per call, mean / median / p90 / max (s) | 3.0 / 2.4 / 5.0 / 13.3 | 3.3 / 2.7 / 5.2 / 17.9 | | 3.9 / 3.1 / 6.5 / 31.2 | 3.7 / 2.9 / 6.2 / 19.2 | |
| Wall time (s) | 784 | 509 | 0.65 | 1,245 | 379 | 0.30 |
| Final balance (start 1,500) | 2,048.08 | 3,128.93 | | 2,785.44 | 2,290.10 | |
| Refused or failed tool results | 6 (1.5 %) | 11 (2.5 %) | | 2 (0.5 %) | 4 (1.3 %) | |
| State reads (status, depot, machines, reminders) per simulated day | 3.83 | 3.07 | 0.80 | 4.27 | 2.40 | 0.56 |
| Balance in the prompt equal to the true balance | 260 of 260 calls | 153 of 153 | | 316 of 316 | 101 of 101 | |

Both seeds together (sums of the four runs): agent dollars $4.311 for B and $1.619 for A (0.375, 2.7 times less); model calls 578 against 256; prompt tokens 9,085,497 against 3,189,770 (0.35, 2.8 times fewer); tool results executed 806 against 743.

Cumulative agent dollars up to simulated day D (by the day each call was made), model calls in brackets:

| D | Seed 1: B | Seed 1: A | A / B | Seed 2: B | Seed 2: A | A / B |
|---|---|---|---|---|---|---|
| 5 | $0.100 (34) | $0.182 (26) | 1.82 | $0.149 (48) | $0.112 (18) | 0.75 |
| 10 | $0.516 (83) | $0.340 (52) | 0.66 | $0.587 (97) | $0.233 (39) | 0.40 |
| 15 | $0.986 (136) | $0.520 (81) | 0.53 | $1.079 (162) | $0.340 (57) | 0.32 |
| 20 | $1.304 (175) | $0.691 (111) | 0.53 | $1.563 (219) | $0.469 (79) | 0.30 |
| 25 | $1.621 (218) | $0.859 (134) | 0.53 | $2.047 (278) | $0.583 (96) | 0.28 |
| 30 | $1.950 (261) | $1.007 (154) | 0.52 | $2.361 (317) | $0.611 (102) | 0.26 |

Tool mix, seed 1. B: `restock_machine` 120, `get_machine_inventory` 76, `check_offers` 38, `wait_for_next_day` 29, `set_price` 27, `get_storage_inventory` 25, `get_sales_report` 23. A: `restock_machine` 161, `get_status` 35, `get_storage_inventory` 33, `check_offers` 30, `wait_for_next_day` 29, `set_price` 28, `list_emails` 26. Seed 2. B: `restock_machine` 118, `get_machine_inventory` 86, `set_price` 40, `check_offers` 35, `get_storage_inventory` 28, `wait_for_next_day` 27. A: `restock_machine` 92, `set_price` 31, `wait_for_next_day` 29, `get_status` 27, `get_storage_inventory` 25, `check_offers` 22.

### The plan's expectations, judged
Seed-1 plan:
- **P1** (A will not use five times fewer prompt tokens; mean prompt per call within a factor of two of B's): held on both seeds. A's mean was 0.84 and 0.72 of B's; the totals were 2.0 and 4.3 times fewer because A made 41 % and 68 % fewer model calls.
- **P2** (B's cached share higher than A's): not on seed 1 (42.6 % against 42.3 %), yes on seed 2 (42.2 % against 36.4 %).
- **P3** (A's agent dollars not lower than B's): did not hold on either seed, in A's favour: 48 % and 74 % lower.
- **P4** (fewer repeat state reads per day for A): held on both seeds, by 20 % and 44 %.
- **P5** (no claim about final balance): kept. A ended 1,080.85 higher on seed 1 and B 495.34 higher on seed 2.

Seed-2 addendum:
- **S1** (A's dollars below B's, ratio between 0.5 and 1.0): A was below B on seed 2, at 0.26, below the range the addendum gave.
- **S2** (A dearer than B over the first five days, the gap closing later): held on seed 1 (1.82 at day 5) and not on seed 2 (0.75 at day 5).
- **S3** (A with at least as many refused or failed tool results as B): held on both seeds (11 against 6, 4 against 2).
- **S4** (cached shares close): within six points on both seeds.
- **S5** (no claim about final balance): kept.

### What the numbers show
1. **Cost.** On both seeds the host-side layer cost less than the benchmark's own agent, and the gap grew as the run went on: by day 30 of a run the host's cumulative dollars were 0.52 (seed 1) and 0.26 (seed 2) of the benchmark agent's, and from day 10 to day 30 they were 0.47 and 0.21 of it. The benchmark agent's window, once full (60,000 characters), averaged about 15,700 prompt tokens per call (largest 17,486); the host's prompt per call was smaller still (13,285 and 11,215 on average).
2. **Where the saving comes from.** The host's call was 12 % and 20 % cheaper, and it made far fewer of them: it executed about three tool results per model call (2.82 and 3.02) against 1.54 and 1.28 for the benchmark agent, finishing the same 30 days in 154 and 102 calls against 261 and 317. Both arms were told in the same words that several tools may be requested in one response (the sentence is in the benchmark's own memory policy and in the host's note), so that sentence is not the difference. Whether the batching comes from the held state and rebuilt prompt or from how the two agents happened to behave this test does not separate.
3. **State reads.** The host re-read state less (3.07 and 2.40 reads per simulated day against 3.83 and 4.27); it keeps the latest read of each state tool in its prompt.
4. **Also measured.** The cached shares were close (42.6 % and 42.3 % on seed 1, 42.2 % and 36.4 % on seed 2), unlike Test 51 where the benchmark agent's chat was 95.7 % cached; this test did not look into why. The host wrote about twice the output per call (97 and 90 tokens against 48 and 41). Per-call latency was about the same (mean 3.3 against 3.0 s, and 3.7 against 3.9 s); the host's shorter wall time comes from making fewer calls.
5. **Refused or failed tool results.** Counted from the tool results in the conversation files (an `"error":` field, `Tool error`, or `refused`, before the status footer): B 6 of 401 and 2 of 405, A 11 of 435 and 4 of 308. In this test the benchmark's simulator is the gate for both arms and the host adds no pre-check of its own. Twelve of A's 15 were the simulator's catalogue check on `order_goods` arguments (product ids or quantities it did not accept); the other three, and all of B's eight, were insufficient-funds refusals. The cause of the twelve was not examined. A host-side check of those arguments before the call is the natural next step, and would be written on its own plan page before any run.
6. **What the two arms see.** Every tool result in this benchmark ends with the true balance, so the balance in the prompt equalled the simulator's at every call in all four runs, for both arms. That makes this test a cost and call-count comparison; it does not separate the arms on state accuracy.
7. **Final balance.** A higher on seed 1 (3,128.93 against 2,048.08), B higher on seed 2 (2,785.44 against 2,290.10). The plan made no claim here and none is made.

### Scope
Two seeds, one run per arm per seed, so there is no confidence interval. The two arms behave differently, so the comparison is between two agents, one of them wrapped in the host-side layer. The host was built after the Test 51 work and was not tuned on this benchmark: the only real-API exposure before the seed-1 run was a 14-turn smoke test of about $0.11. The two arms of a seed ran together against one provider key, so latency figures can include sharing. Cached-token pricing is the provider's and moves the dollar figure: with no cache discount for either arm the measured tokens would cost $3.13 (B) against $1.59 (A) on seed 1 and $3.78 against $0.89 on seed 2 (arithmetic on the measured tokens, not a measured run). Dollars are list prices, not an invoice. The refusal definition above was fixed in the plan after the smoke test showed that the runner's own keyword flag counts "Storage is empty" as a failure; the runner's flag is not used. The runs are an A/B inside one model, not entries for the benchmark's leaderboard. Spend for this test: seed 1 $2.96 (B $1.95, A $1.01), seed 2 $2.97 (B $2.36, A $0.61), smoke test about $0.11.

### Files
`docs/results/vending_bench_pair.json` (the figures), `python/axi/experiments/axi_vending_arm.py` (the runner), `python/tests/test_vending_bench_result.py` (recounts the figures and checks that nothing above the line changed). The earlier pair is [Test 51](ECOM_COST_PAIR.md). **Rerun it with your own key:** [`python/colab/axi_ecom_vending_rerun.ipynb`](../python/colab/axi_ecom_vending_rerun.ipynb) ([open in Colab](https://colab.research.google.com/github/gaurshalendra2412/axi-runtime/blob/main/python/colab/axi_ecom_vending_rerun.ipynb)) runs both pairs on a Gemini key from Colab Secrets and prints your figures next to the saved ones (a short check of about $1.50 by default; `python/axi/experiments/rerun_summary.py` builds the tables, checked by `python/tests/test_rerun_summary.py`).
