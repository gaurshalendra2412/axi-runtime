# Test 48: the CPU-tier gauges of vLLM pull request #71179, read on one L4 with 256 AXI sessions and no hints (written BEFORE the run, 2 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. This page is written before these cells are run; the Result goes below it and nothing above the Result line is edited afterwards.*

## Why this test
In vLLM's RFC #52113 (session-aware KV cache hints), the thread asked for a reading of how much of the CPU KV tier is held, and for how much of it is left for traffic that sends no hint. On 2 December 2026 liteboy-bit put two gauges into pull request #71179 (open when this page was written, built on the merged retention-lease change #70151): `vllm:kv_offload_cpu_cache_retained_perc` and `vllm:kv_offload_cpu_cache_hint_free_perc`. Both are taken against the whole pool and add up to the resident share of it; the older `vllm:kv_offload_cpu_cache_usage_perc` counts only chunks pinned by transfers in flight, so it cannot show how full the tier is. On the thread the owner had offered to rerun the L4 cell of Test 38 (256 sessions, no hints) with the gauge once it existed, and the PR's author answered that he would take that number as a datapoint, because he has no way to reproduce that shape on a single node. This test does that. Test 38 ran with no CPU tier, so there was nothing for the gauge to read.

## What is run
The cell of 256 sessions of Test 38, unchanged: the jobs 192 to 447 of the sixth run's jobs (100 steps each, 25,557 steps in all, because job 447 has 57), `Qwen/Qwen2.5-7B-Instruct-AWQ`, one NVIDIA L4, prefix caching on, a GPU cache of 10,000 blocks (160,000 tokens), greedy decoding, no retry, the grammar that names the coordinates (the `PN` cell of `provider_side_big.py`). Three things differ, and only these:
- **The build.** A vLLM main build (a nightly wheel at the commit the notebook installs, recorded in the Result) with the Python change of pull request #71179 applied on top: `docs/results/vllm_pr71179_vllm_only.diff`, sha256 `d1fc592d2372d0fb66a8a089178f138fcdf41a5d7e6d1eb3842e8a80a13b7173`, the PR's change to the four `vllm/` files from the PR's own base. The notebook applies it with a dry run first and records whether it applied.
- **The CPU tier is on.** `kv_offloading_backend="native"` with a pool of **2 GiB** and, in a second process with a clean GPU, **8 GiB**.
- **The engine's metrics are on** and are read after every round: every `vllm:kv_offload*` value the engine reports is kept.

By arithmetic from Test 38's row (94.4 computed prompt tokens a step, 71.46 percent of prompt tokens served from the cache), a request is 94.4 / (1 - 0.7146) = 330.8 tokens; 256 sessions hold 84,676 tokens at once, which at 57,344 bytes a token (Qwen2.5-7B: 2 x 28 layers x 4 KV heads x 128 x 2 bytes) is **4.52 GiB**. The 2 GiB pool is 0.44 of that working set and the 8 GiB pool is 1.77 times it. The GPU cache already holds all 256 working sets, so this test does not assume how the CPU tier is filled; it reads what the gauges say.

## What is measured
Per pool: the steps run, the exact share, the share of replies the strict parser accepts, exact steps per GPU hour, computed prompt tokens a step and the share served from the cache (the figures of Test 38's row); after every round the three gauges (retained, hint-free, usage) and every other `vllm:kv_offload*` value the engine reports; from the three gauge series, the first and last reading, the smallest and largest, and the first round at which the hint-free gauge reaches 0.5 and 0.9; and the names of all offload metrics the engine reported, so the Result can say what the build exposes.

## Predictions (mine, written first)
Each line carries my probability that it reads "yes". A line that comes out "NO" is a finding, not an error.

1. [instrument] both gauge names are among the engine's metrics after the first round, in both pools (80 %)
2. [instrument] both cells ran all their steps (25,557 each) and at least 99.5 percent of replies were accepted by the strict parser (75 %)
3. [claim] the retained gauge reads exactly 0.0 at every reading, in both pools (95 %)
4. [claim] the hint-free gauge reads between 0.0 and 1.0 at every reading, in both pools (95 %)
5. [claim] the hint-free gauge at the last reading is at least 0.9 with the 2 GiB pool (75 %)
6. [claim] the hint-free gauge at the last reading is at least 0.9 with the 8 GiB pool (55 %)
7. [claim] the hint-free gauge reaches 0.5 no later with the 2 GiB pool than with the 8 GiB pool (a pool that never reaches it counts as later) (85 %)
8. [claim] with the 2 GiB pool the existing usage gauge at the last reading is at least 0.5 below the hint-free gauge at the last reading (70 %)
9. [claim] the exact share is at least 99 percent in both pools (70 %)
10. [claim] exact steps per GPU hour are within 10 percent of Test 38's 105,230 in both pools (60 %)

What would count against AXI here: an exact share below 95 percent in either pool. A build that does not install or run on the L4 is reported as it is, with the error, and no number is given for it.

## Honest limits
One card (L4), one 7B quantised model, greedy decoding, 100-step jobs, synthetic service graphs. The build is a vLLM main nightly with a pull request that was open and not yet reviewed when this page was written; it is not a release, and the tier and the PR may change before it merges. No hints are sent, so the retained gauge reads 0.0 by construction: line 3 checks the zero, not retention. The gauge reports how much of the pool is resident; it does not say whether the resident KV is useful, and this test reads it as it is. The run is in a different Colab session from Test 38, so the comparison of steps per hour with Test 38's 105,230 is across sessions. Sessions advance in lock-step rounds. The pool is set in GiB; the number of chunks the engine makes of it is taken from the engine's log where it prints it.
