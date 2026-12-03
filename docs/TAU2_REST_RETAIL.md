# Test 49: AXI around tau2-bench retail, the 64 base tasks that Test 47 did not run, the benchmark's own agent against AXI, one model (written BEFORE any run, 3 Dec 2026)

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are Shalendra Gaur's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users; the model is unchanged. This page is written and committed before any call; the Result goes below the line at its end, in a later update that changes nothing above it.*

## Why this test
[Test 47](TAU2_PILOT.md) ran the host-side layer around Sierra's tau2-bench (retail) on the benchmark's frozen 50-task subset, one trial each: the held-state agent passed 44 of 50 tasks and the benchmark's own agent 43, and no pass-rate difference between any two arms was shown. The benchmark's retail domain has 114 base tasks; the other 64 were not run. This test runs them, so that the comparison covers the whole base set (50 from Test 47 and 64 from here), and it reads every refusal of the gate in its conversation, which Test 47 could not do (its summary rows kept the rule and the tool of each refusal, not the conversation).

Two arms, because that is the comparison a company that runs the model needs: the benchmark's own agent with the chat kept (`B`), and AXI (`A`): the host holds the state, the gate checks every call, and the prompt is rebuilt short at every step. The gated chat (`G`) and the summary baseline (`S`) of Test 47 are not run again.

## What is not changed from Test 47
Everything that defines the arms and the model. The benchmark at commit `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`; domain `retail`; the benchmark's own user simulator and evaluator (reward 1.0 is a pass); the agent, the user simulator and the judge of the written assertions are all `gemini/gemini-3.8-flash` through the benchmark's LLM layer, temperature 0.0, seed 300, at most 200 steps, **one trial each**; arms `B` and `A` exactly as defined on the Test 47 page (the gate in `python/axi/experiments/tau2_retail_core.py`, the held state and the 121-word prompt note of arm `A`); the same list prices (0.75 input, 3.75 output a million tokens, and 0.075 for cached tokens as a second column). Nothing in the gate, the held state or the prompt is edited for this test.

## The tasks
The 64 ids of the benchmark's frozen census set `retail_114` (the 114 retail base tasks) that its frozen subset `retail_50` does not hold; the runner reads both files from the installed benchmark and stops if the difference is not exactly this list: **0, 1, 2, 3, 4, 5, 7, 9, 10, 12, 15, 20, 24, 27, 28, 29, 31, 33, 34, 35, 37, 41, 43, 44, 45, 46, 48, 51, 54, 55, 57, 60, 61, 62, 67, 69, 72, 73, 75, 76, 77, 81, 82, 84, 87, 88, 90, 91, 92, 93, 94, 95, 96, 98, 99, 100, 101, 103, 106, 108, 109, 110, 111, 113**.

24 of the 64 carry written assertions, which the benchmark checks with an LLM judge (here the run's own model, as in Test 47); their ids are **2, 3, 4, 24, 28, 29, 37, 43, 44, 45, 46, 54, 60, 62, 67, 76, 95, 103, 106, 108, 109, 110, 111, 113**. The other 40 are scored by the benchmark's database check alone. Every pass count is reported on all 64 tasks and on those 40.

## What is run
`python tau2_pilot_run.py run --arms B A --taskset retail_rest --tag t49 --concurrency 4 --rpm 0`, then `python tau2_pilot_run.py summary --taskset retail_rest --pair --tag t49`. Both are in the notebook `python/colab/axi_tau2_rest.ipynb`. That is 64 tasks times 2 arms = **128 conversations**. At the per-conversation cost of Test 47 (agent side at list price about $0.087 for `B` and $0.088 for `A`; user simulator about $0.009 for each) the total is about **$12**, plus the judge's calls on the 24 tasks with written assertions, which the runner does not meter. The key needs billing on, and the code has no spending cap. A stopped run continues from its saved file (`--auto-resume`).

## What is measured
For every task and arm: the reward, agent calls, prompt and completion tokens as the model layer reports them (summed over re-asks), cached prompt tokens where the response carries them, gate refusals (rule and tool), and whether the host's fallback message was sent. Then: A against B on these 64 tasks, and on the 40 without a judge; A against B pooled over all 114 base tasks (Test 47's saved rows for the 50, `docs/results/tau2_pilot.json`, plus these 64; the runs of Test 47 are not repeated); and, for every refusal of arm `A`, the rule, the tool, and the agent's last message and the customer's last message before it.

## Reading rules (fixed now)
- **Pairing.** Tasks that exactly one of the two arms passed are counted (A only, B only); a difference is a result only if the exact two-sided sign test on those gives p < 0.05. On 64 tasks, 6 against 0, 8 against 1 and 12 against 3 are results; 9 against 2 is not. Anything closer is written "no difference shown". With one trial per task and a model playing the customer this is a loose bar, and the Result says so beside any p it reports.
- **Refusals.** Every refusal of arm `A` is read in its conversation, as printed by the runner, and put in one class. For a refusal under the rule that a write needs a fresh explicit customer confirmation: *correct* if the customer's last message holds no explicit yes to the details the agent had listed (the model skipped the confirmation the policy requires); *wrongly counted* if it does (a yes the gate failed to count). For a refusal under any other rule: *correct* if the rule's condition held in the conversation, *wrongly counted* if it did not. *Not decidable from the file* if the printed messages do not settle it. The Result lists every refusal with its class.
- **Tokens and money.** Read from the token and price columns of the Result, agent side, at list price and at the cached price; the user simulator is reported separately.
- **Pooled pair.** Line 3 is read from the pooled comparison over the 114 tasks, with the same sign-test rule.

## Predictions (mine, written first)
Each line carries my probability that it reads "yes". They are the lines the runner prints, in the same order, except line 8, which is read by hand. A line that comes out "NO" is a finding, not an error.

1. [guard] all 128 runs have a reward on file and none ends in an infrastructure error (80 %)
2. [claim] arm A passes at least as many of the 64 tasks as arm B (55 %)
3. [claim] over all 114 base tasks (Test 47 plus these 64) there is no result against A (85 %)
4. [claim] the mean prompt tokens of one agent call are lower in arm A than in arm B (80 %)
5. [claim] the total agent prompt tokens over the 64 tasks are lower in arm A than in arm B (70 %)
6. [claim] the host's fallback message replaces the model's in at most 9 of the 64 A runs (15 %) (85 %)
7. [claim] the cost per passed task of arm A at list price is at most that of arm B (50 %)
8. [by reading] at least 80 % of the refusals of arm A are in the class *correct* (50 %)

## What would count against AXI here
A result against A on the 64 tasks or pooled over the 114 by the pairing rule; the host's fallback message in more than 9 of the 64 A runs; more than 10 % of A's refusals *wrongly counted*. Each is reported as it comes out, with the tasks.

## Not covered
One domain, one model, one user simulator (a model, so a second run passes a different set of tasks; this test has one trial per task and does not measure that spread; a four-trial version of all 114 tasks is planned in [`TAU2_FULL_RETAIL.md`](TAU2_FULL_RETAIL.md) and has not been run). Retail's policy has rules the gate does not check (for example refund destinations and the gift-card balance). The tasks are short (Test 47: about 13 agent calls), so the prompt that arm `A` rebuilds is about the size of the chat that arm `B` keeps; this test reads pass counts, and the repository's tests that read prompt size over long jobs are [`GEMINI_LONG_TEST.md`](GEMINI_LONG_TEST.md), [`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md) and [`ENDURANCE_7B_TEST.md`](ENDURANCE_7B_TEST.md). Nothing here is comparable with the benchmark's leaderboard (the user simulator and the judge are not the benchmark's defaults, and an arm like `A` would be a "custom" submission).
