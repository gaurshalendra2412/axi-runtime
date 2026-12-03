# AXI pilot: one workload in, one side-by-side result out

*AXI is a layer on the host side, for the company that runs the model. The model is unchanged. The architecture is Rajnish Choubey's; the tests and measurements were built and run by Shalendra Gaur, with an AI assistant as a tool. AXI fits any LLM application that holds state, short jobs and long ones, from the first step.*

## What the pilot is
You pick one stateful workload that you run (an agent loop, a workflow, a chat that edits a record, a configuration or plan that changes request by request). The same workload is run twice on the same model and the same hardware:

- **Arm A, the usual way:** the conversation is kept and sent again at every step.
- **Arm B, with AXI:** the host holds the exact state, the model proposes one change per step, a deterministic gate admits or refuses it, and the prompt is rebuilt short from the held state.

What comes back is one written page with both arms side by side.

## What the page reports
- Prompt tokens sent per step, and prompt tokens actually computed per step.
- Steps on which the held state was exactly the reference state (the reference is the one thing the pilot needs from you: a way to check the state at each step).
- Seconds per step and time to first token (median and tail).
- Where the engine is vLLM: prefix-cache share, sessions held at once on one chip, steps per hour, as in [`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md).
- Cost per verified step at the rates you give, so the result is in your own prices.

## What has already been measured (each figure links to its page)
- One 1,500-step job on Gemini 3.8 Flash: **2,824 prompt tokens at every step** against 476,835 on average for the kept chat (**169 times fewer**), state exact on 1,500 of 1,500 steps, median time to first token 2.27 s against 9.13 s. [`GEMINI_LONG_TEST.md`](GEMINI_LONG_TEST.md)
- One NVIDIA L4 with vLLM 0.31.0: **256 sessions at once**, 25,557 steps, every one exact, 94.4 computed prompt tokens a step. [`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md)
- A 7B model over **80,000 steps** in four jobs of 20,000: the held state exact on 80,000 of 80,000. [`ENDURANCE_7B_TEST.md`](ENDURANCE_7B_TEST.md)
- One verified step of a 400-turn job: $0.0014 with AXI, $0.0148 with the chat kept and its cache warm, $0.0870 with the cache cold; Google's bill came within 1.3% of the logged total. [`BILLING_CHECK.md`](BILLING_CHECK.md)

## How it runs
1. **You send:** a description or a trace of one workload and the rules that make a change to its state valid. A public trace works too.
2. **We set up** both arms on your model (or on an open model of the same family) and agree up front which engine, which hardware and which turnaround.
3. **You get the page.** Whose workload it is decides who publishes: a result on a public trace is published whichever way it falls; a result on your private trace is yours to release or not.

## Terms
Everything on this page and in the repository is public. Anything that is not public (private traces, the tensor-level framework) is exchanged only under a written agreement signed first, with the licensors, Rajnish Choubey and Shalendra Gaur.

## Check it first
The saved 4,000-step run replays in about a minute with no key and no GPU (`python3 quickstart_replay.py` in the `python` folder); if you run it, a [reproduction report](https://github.com/gaurshalendra2412/axi-runtime/issues/new?template=reproduction_report.md) is how it gets listed on [`REPRODUCTIONS.md`](REPRODUCTIONS.md).

## Start
Write to gaur.shalendra2412@gmail.com with one sentence on the workload. [`AXI_FOR_COMPANIES.md`](AXI_FOR_COMPANIES.md) has the longer comparison.
