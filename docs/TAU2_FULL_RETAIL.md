# Test 50: AXI around tau2-bench retail, the benchmark's whole `base` split (114 tasks), four trials each, four arms, one model (written BEFORE any run, 3 Dec 2026)

**Status: planned, not run.** It waits for a compute budget of about $180; [Test 49](TAU2_REST_RETAIL.md), the 64 tasks Test 47 did not run (arms B and A, one trial, about $12), runs first.

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are Shalendra Gaur's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users; the model is unchanged. This page is written and committed before any call; the Result goes below the line at its end, in a later update that changes nothing above it.*

## Why this test
[Test 47](TAU2_PILOT.md) ran the host-side layer around Sierra's tau2-bench (retail) on the benchmark's own frozen 50-task subset, one trial each: the held-state agent passed 44 tasks, the benchmark's own agent 43, and no pass-rate difference between any two arms was shown. That test was built to answer one question, whether the gate and the held state cost passes on a benchmark someone else wrote, and it could answer it only at the size of 50 tasks and one trial. This test asks the same question at a size that can settle it:

- **all 114 tasks** of the retail `base` split (the benchmark's frozen census set `retail_114`, not a subset chosen by anyone);
- **four trials of every task and arm**, so the spread that a model-simulated customer adds is measured, not assumed, and the benchmark's own repeat-trial measure (pass^k, the share of tasks passed in all k trials) can be read;
- **every gate refusal read**, which Test 47 left open: its summary rows recorded the rule and the tool of each refusal, not the conversation, so it could not say whether the gate refused a missing "yes" or failed to count a real one.

The result will be published whichever way it falls. A company that runs the model and wants to put a held-state layer in front of tool-using agents needs exactly this number: whether the pass count is the same with the layer as without it.

## What is not changed from Test 47
Everything that defines the arms and the model: the benchmark at commit `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`; domain `retail`; the benchmark's own user simulator and evaluator; the agent, the user simulator and the judge of the written assertions are all `gemini/gemini-3.8-flash` through the benchmark's LLM layer, temperature 0.0, seed 300, at most 200 steps; the four arms `B`, `G`, `A`, `S` exactly as defined on the Test 47 page (the gate in `python/axi/experiments/tau2_retail_core.py`, the held state of arm `A`, the summary baseline of arm `S`); the same list prices (0.75 input, 3.75 output a million tokens, and the same page's cached-token price of 0.075 as a second column). Nothing in the gate, the held state, the prompt note or the summary baseline is edited for this test, so a difference from Test 47 cannot come from the layer having been tuned after seeing its result.

## What changes in the runner (made and committed before the first call, nothing else is touched)
1. A task set `retail_base`: the benchmark's own `base` split of the retail domain, read by the runner from the installed benchmark. The runner checks that it holds 114 tasks and stops if it does not.
2. A `--trials N` option that passes `--num-trials N` to the benchmark (today the runner fixes it at 1), run with N = 4.
3. The `summary` command reads one row per task, arm and trial, and prints the readings below. It also writes, for every gate refusal, the refused call, the rule, and the last customer message and agent message before it, so that the refusals can be read (the Result lists every one).

## What is run
`python tau2_pilot_run.py run --arms B G A S --taskset retail_base --trials 4 --concurrency 4 --tag t49`. That is 114 tasks times 4 arms times 4 trials = **1,824 conversations**. At the per-conversation cost of Test 47 (agent side, list prices, about $0.09 for each of the four arms; user simulator about $0.01) the total is about **$180**, plus the judge's calls on the tasks with written assertions, which the runner does not meter. The Result gives the exact figure from the key's billing page. The key needs billing on (a free-tier key allows 20 requests a day for this model and cannot finish the run; the runner stops at once on that error). A stopped run continues from its saved file (`--auto-resume`).

Arms `B`, `G`, `A` are the primary comparison. Arm `S`, the plain summarising chat, is run so that the page reports AXI next to the compaction that agent frameworks and chat products offer; its readings are listed but carry no prediction.

## What is measured
For every task, arm and trial: the benchmark's reward (1.0 is a pass), agent calls, prompt and completion tokens as the model layer reports them (summed over re-asks), cached prompt tokens where the response carries them, gate refusals (rule, tool), and whether the host's fallback message was sent. Per arm: pass^1 (the mean reward over all 456 task-trials), pass^4 (the share of the 114 tasks passed in all four trials), and the number of tasks passed in 0, 1, 2, 3 and 4 trials. Everything is reported twice: on all 114 tasks, and on the tasks with no written assertion, whose reward is the benchmark's database check alone and needs no judge.

## Reading rules (fixed now)
- **Pairing.** Arms are compared task by task. For each task the number of passed trials (0 to 4) of arm X is compared with that of arm Y; tasks with equal counts are dropped, and the difference is a result only if the exact two-sided sign test on the rest gives p < 0.05. Anything closer is written "no difference shown".
- **Not worse than the benchmark's own agent.** Arm X is read as "not worse than B" if the lower end of the 95 % interval of (X's pass^1 minus B's pass^1) is above minus 0.05. The interval is a paired bootstrap over the 114 tasks (10,000 resamples of tasks, seed 300, each resample taking the tasks' mean rewards over their four trials).
- **Refusals.** Every gate refusal is read in its conversation and put in one of two classes by a rule written here: *correct* if the customer's preceding message holds no explicit yes to the details the agent had listed (the model skipped the confirmation the policy requires), *wrongly counted* if it does (a yes the gate failed to count). The Result lists every refusal with its class; a count of *wrongly counted* above 10 % of all refusals is reported as a finding on the gate, with the cases.
- **Tokens and money.** Read from the token and price columns of the Result, at list price and at the cached price, agent side, with the user simulator reported separately.
- **Task groups.** A task belongs to the "written assertion" group if the benchmark's task file carries natural-language assertions for it; the runner prints the group of each task.

## Predictions (mine, written first)
Each line carries my probability that it reads "yes". A line that comes out "NO" is a finding, not an error.

1. [guard] all 1,824 conversations end with a termination reason that is not an infrastructure error, and every task, arm and trial has a reward on file (70 %)
2. [claim] arm A is not worse than B (the interval rule above) (75 %)
3. [claim] arm G is not worse than B (75 %)
4. [claim] arm A's pass^4 is at least B's pass^4 (50 %)
5. [claim] the mean prompt tokens of one agent call are lower in arm A than in arm B (80 %)
6. [claim] the total agent prompt tokens over all conversations are lower in arm A than in arm B (75 %)
7. [claim] the host's fallback message replaces the model's in at most 15 % of the 912 gated conversations (arms G and A, 4 trials of 114 tasks each) (80 %)
8. [claim] the cost per passed task of arm A at list price is at most that of arm B (50 %)
9. [claim] at least 80 % of the gate's refusals are in the class *correct* (50 %)

## What would count against AXI here
Arm A not read as "not worse than B"; arm A passing fewer tasks than B by a difference the pairing rule calls a result; the host's fallback message in more than 15 % of the gated conversations; more than 10 % of refusals wrongly counted. Each is reported as it comes out, with the tasks.

## Not covered
One domain, one model, one user simulator (a model, so a different run passes a different set of tasks; four trials measure that spread for this model and simulator and no other). Retail's policy has rules the gate does not check (for example refund destinations and the gift-card balance). The benchmark's other domains (airline, telecom) need their own gate and held-state module, which do not exist yet, so they are not part of this test; when they are written, a page like this one is written first for each. The tasks are short (Test 47: about 13 agent calls), so the prompt that arm `A` rebuilds is about the size of the chat that arm `B` keeps; this test reads pass counts, and the tests of the repository that read prompt size over long jobs are [`GEMINI_LONG_TEST.md`](GEMINI_LONG_TEST.md), [`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md) and [`ENDURANCE_7B_TEST.md`](ENDURANCE_7B_TEST.md). A submission of an arm like `A` to the benchmark's leaderboard would be a "custom" one (the host changes the control flow and the prompt), not a standard one, and nothing here is comparable with the leaderboard (the user simulator and the judge are not the benchmark's defaults).
