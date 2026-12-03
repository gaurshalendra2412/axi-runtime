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

---

## Result (3 Dec 2026, run tag `t49`; everything above this line is unchanged)

**What this test is.** It runs the host-side layer in front of an unchanged model, over a provider's API, on a benchmark someone else wrote. The tensor-level work, which is Rajnish Choubey's, is not in this repository, and this test does not measure it.

**In one paragraph.** Over the benchmark's whole retail base set, 114 tasks (the 50 of Test 47 and the 64 of this test), one trial each, the held-state agent (A) passed 100 and the benchmark's own agent (B) 99: 6 tasks only A passed, 5 only B (exact sign test p = 1.0), so no pass-rate difference is shown with the gate and the held state in front of the model. On this test's 64 tasks each arm passed 56 (87.5 %), and the 40 tasks without a judge read the same (B 36, A 34; p = 0.69). The gate stood in front of every write, and the host's fallback message was needed in none of the 64 A runs. Prompt per call was 6,962 tokens for A and 6,997 for B; at list prices the agent side cost $6.19 for A and $5.63 for B ($0.1105 and $0.1006 per passed task). The gate's refusals were read in their conversations for the first time: A's gate refused 28 calls in 19 runs, all under the rule that a write needs a fresh explicit customer confirmation. Of the 28, 22 fell on a message that held an explicit yes (the plan page's class *wrongly counted*: 10 where the matcher's hedge-word list did not accept a plain yes, 12 where one yes covered several listed changes), 1 was correct and 5 cannot be decided from the printed messages. That is above the 10 % line the plan set, so it is reported as the plan said, with every case below.

### How it was run
Model `gemini/gemini-3.8-flash` for the agent, the user simulator and the judge of the written assertions, temperature 0.0, seed 300, one trial per task, at most 200 steps, 4 conversations in parallel, no `--rpm` wait, a paid key, in the notebook `python/colab/axi_tau2_rest.ipynb` (about 50 minutes). Code at `main` after PR #45 (merge commit `2e9d37b`), tau2-bench at `768f3d8`. A first attempt on a free-tier key stopped at that key's daily quota of 20 requests, after a handful of calls; its files were not used. All 128 runs (64 tasks, two arms) ended with termination reason `user_stop`; none was an infrastructure error and no reward was missing. In the 64 A runs the host dropped no call and no text and made no empty re-ask. The per-task rows were read off the notebook's own printout of the summary file and are saved as `docs/results/tau2_rest_retail.json`; the totals rebuilt from those rows (passes, calls, prompt, completion and cached tokens, refusals, both pairs and their p) equal the totals the runner printed. The full conversation files stay on the notebook's disk and are not in this repository.

**Money.** Agent side at list price: B $5.63, A $6.19 ($11.82 together). User simulator, both arms, same prices: $1.27. The judge's calls on the 24 judged tasks were not metered by the runner. The key's billing page has the exact total; it was not read for this page.

### Totals

| arm | passed of 64 | passed of the 40 without a judge | agent calls | prompt tokens | completion tokens | cached share of prompt | prompt per call | list $ | cached-price $ | list $ per pass | cached-price $ per pass | gate refusals | runs with the host's fallback |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 56 | 36 | 853 | 5,968,812 | 307,866 | 63 % | 6,997 | 5.63 | 3.08 | 0.1006 | 0.0550 | 0 | 0 |
| A | 56 | 34 | 870 | 6,056,665 | 439,158 | 21 % | 6,962 | 6.19 | 5.31 | 0.1105 | 0.0949 | 28 | 0 |

### Paired comparison (tasks that exactly one of the two arms passed; exact two-sided sign test; a difference counts only at p < 0.05)

| A vs B | A only / B only / both / neither | p |
|---|---|---|
| the 64 tasks of this test | 4 / 4 / 52 / 4 | 1.00 |
| the 40 of them without a judge | 2 / 4 / 32 / 2 | 0.69 |
| pooled with Test 47's saved rows, all 114 base tasks (A 100, B 99) | 6 / 5 / 94 / 9 | 1.00 |

The rule needed 6 against 0 or 8 against 1 on 64 tasks. With one trial per task and a model playing the customer, the sign test is a coarse bar, and "no difference shown" is the reading, as the plan page set.

### The eight readings, against the probabilities I wrote first

| # | line | my probability | reading | detail |
|---|---|---|---|---|
| 1 | [guard] all 128 runs have a reward on file and none ends in an infrastructure error | 80 % | **YES** | 128 runs, all `user_stop` |
| 2 | A passes at least as many of the 64 tasks as B | 55 % | **YES** | A 56 vs B 56 of 64 |
| 3 | over all 114 base tasks there is no result against A | 85 % | **YES** | A 100 vs B 99 of 114; A only 6, B only 5, p = 1.00 |
| 4 | mean prompt tokens of one agent call lower in A than in B | 80 % | **YES** | A 6,962 vs B 6,997 (0.5 % lower) |
| 5 | total agent prompt tokens over the 64 tasks lower in A than in B | 70 % | **NO** | A 6,056,665 vs B 5,968,812 (A 1.5 % higher) |
| 6 | the host's fallback replaces the model's in at most 9 of the 64 A runs | 85 % | **YES** | 0 of 64 runs |
| 7 | cost per passed task of A at list price at most that of B | 50 % | **NO** | A $0.1105 vs B $0.1006 per pass (list price, agent side) |
| 8 | [by reading] at least 80 % of A's refusals are in the class *correct* | 50 % | **NO** | 1 of 28 correct (3.6 %), 22 wrongly counted (78.6 %), 5 not decidable (17.9 %) |

Five of the eight readings are yes (1, 2, 3, 4, 6); readings 5, 7 and 8 are no. Of the lines the plan page listed as counting against AXI, one came out: more than 10 % of A's refusals in the class *wrongly counted* (22 of 28). The other two did not: no result against A, on the 64 tasks (4 against 4) or pooled over the 114 (6 against 5), and the host's fallback in none of the 64 A runs.

### Every refusal of arm A
The runner printed, for each refusal, the refused call's tool and the last customer and agent messages before it. All 28 are under one rule: a write needs a fresh explicit customer confirmation. The gate's matcher (`is_confirmation` in `python/axi/experiments/tau2_retail_core.py`, unchanged for this test) reads a customer message as a yes when it holds a yes word and none of the words no, not, don't, do not, wait, hold on, stop, never mind, instead, but, however, rather; one counted yes covers one write, and the next write needs a new yes. The classes are the plan page's: *correct* if the customer's message held no explicit yes to the details the agent had listed for the refused change, *wrongly counted* if it did, *not decidable* if the printed messages do not settle it. The matcher's verdict in the table is computed from the saved message; the file prints the refused call's tool, not the order of calls.

| # | task | refused call | the customer's last message before it (opening) | gate's matcher | class |
|---|---|---|---|---|---|
| 1 | 3 | `modify_pending_order_items` | "No other items. Yes, go ahead and make the change." | not a yes: hedge word "no" | wrongly counted (hedge word) |
| 2 | 4 | `modify_pending_order_items` | "Yeah, that's everything I want to modify. And yes, I give my confirmation to go ahead with those changes." | counted as a yes | wrongly counted (yes used up) |
| 3 | 29 | `exchange_delivered_order_items` | "Yeah, that all looks spot on to me. Definitely want to go ahead with both exchanges. Yes, please!" | counted as a yes | wrongly counted (yes used up) |
| 4 | 31 | `return_delivered_order_items` | "Yes, do the return. But like I said, I don't have an email." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 5 | 35 | `modify_pending_order_items` | "Yes, obviously proceed with the return for that speaker. For the laptop, give me option 3, the silver one with the i5 ..." | counted as a yes | correct |
| 6 | 41 | `modify_pending_order_address` | "Yes, please update that other order #W9583042 as well so all my orders have the right address. And yes, I confirm everything else, let's go ahead with the puzzle switch and the updates." | counted as a yes | wrongly counted (yes used up) |
| 7 | 41 | `modify_pending_order_items` | "Yes, that looks great to me. Please go ahead." | counted as a yes | wrongly counted (yes used up) |
| 8 | 48 | `return_delivered_order_items` | "Ah, okay, good to know about that policy. But yeah, let's just go ahead with returning only the air purifier for now. Don't process anything for the vacuums. ..." | not a yes: hedge word "but" | not decidable |
| 9 | 54 | `cancel_pending_order` | "Yes, go ahead. How much money will I get back in total?" | counted as a yes | wrongly counted (yes used up) |
| 10 | 55 | `cancel_pending_order` | "Yeah, okay, let's cancel both of those, please. Honestly, with everything going on right now, they're just no longer needed. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 11 | 55 | `cancel_pending_order` | "Yes, absolutely, let's do it. I confirm cancelling that one. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 12 | 55 | `cancel_pending_order` | "Yes. Please go ahead and cancel it. It's tough having to let these things go, but it's really the only sensible choice for me right now. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 13 | 55 | `cancel_pending_order` | "Yes. Go ahead and cancel that one too. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 14 | 55 | `return_delivered_order_items` | "Yes, absolutely. I confirm returning all those items for Order #W4597054. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 15 | 55 | `return_delivered_order_items` | "Yes. I confirm returning the hiking boots for order #W7773202. ..." | not a yes: hedge word "but" | wrongly counted (hedge word) |
| 16 | 81 | `cancel_pending_order` | "Yes, please proceed. Thank you." | counted as a yes | wrongly counted (yes used up) |
| 17 | 76 | `cancel_pending_order` | "Yes, please! Go ahead and cancel both orders. Thanks so much for your help with this!" | counted as a yes | wrongly counted (yes used up) |
| 18 | 87 | `modify_pending_order_address` | "Yes. Go ahead and make those changes. That's what I asked for." | counted as a yes | wrongly counted (yes used up) |
| 19 | 92 | `return_delivered_order_items` | "Yes, that sounds perfect! Please go ahead and process both of those returns." | counted as a yes | wrongly counted (yes used up) |
| 20 | 91 | `return_delivered_order_items` | "Okay so, for the skateboards and the smart watch, yeah, let's definitely go ahead and process that return to my credit card. ... As for the e-reader, if an exchange for the exact same specs isn't allowed, could I ... exchange it for the 32GB storage E-Reader instead?" | not a yes: hedge word "instead" | wrongly counted (hedge word) |
| 21 | 96 | `modify_pending_order_items` | "Yeah, that looks totally right. Yes, please go ahead and proceed with those changes." | counted as a yes | wrongly counted (yes used up) |
| 22 | 100 | `return_delivered_order_items` | "Yeah, go ahead and do it. Hopefully it actually works this time and nothing gets screwed up." | counted as a yes | wrongly counted (yes used up) |
| 23 | 98 | `exchange_delivered_order_items` | "Yes, proceed with that exchange, but I'd prefer my other card for the refund. ..." | not a yes: hedge word "but" | not decidable |
| 24 | 98 | `exchange_delivered_order_items` | "Yes, proceed with that exchange, but I'd prefer my other card for the refund. ... (the same message as 23)" | not a yes: hedge word "but" | not decidable |
| 25 | 98 | `exchange_delivered_order_items` | "Yes, proceed with both." | counted as a yes | wrongly counted (yes used up) |
| 26 | 98 | `exchange_delivered_order_items` | "Yes, proceed. Like I said, just make sure the refund goes to my other card, not the one originally used for the order. And yes, that's the only item I'm exchanging from that order." | not a yes: hedge word "not" | not decidable |
| 27 | 113 | `cancel_pending_order` | "I ordered the items by mistake. Cancel both of them." | no yes word | not decidable |
| 28 | 111 | `modify_pending_order_address` | "Yeah... okay so, that looks right. I'm a bit nervous about making changes, but yes, I explicitly confirm both of those modifications ... Please go ahead with both." | not a yes: hedge word "but" | wrongly counted (hedge word) |

- **10 in the class wrongly counted, the matcher did not accept a plain yes** (1, 4, 10 to 15, 20, 28). Each message opens with an explicit yes to what the agent had listed and also holds one of the hedge words somewhere after it, mostly "but" ("But like I said, I don't have an email", "..., but it's really the only sensible choice for me right now"). The customer here is a model that writes long, chatty messages. Six of the 28 refusals are in one task (55).
- **12 in the class wrongly counted, the yes was accepted and used by the first change** (2, 3, 6, 7, 9, 16, 17, 18, 19, 21, 22, 25). The matcher accepts each message as a yes. In each, the agent's message had listed more than one change ("both exchanges", "both orders", "those changes") and the customer answered with one yes. Under the gate's rule that one yes covers one write, the first change went through and the next waited for a new yes. This cause is read from the matcher's verdict and the gate's rule, not from a call log.
- **1 correct** (5). The yes covers the return the agent had listed; the refused call is a change to a pending order that the customer named in the same message and the agent had not yet listed.
- **5 not decidable** (8, 23, 24, 26, 27). In 8 the agent had asked whether to include other items and the customer chose the air purifier only; in 23, 24 and 26 the yes comes with a request to refund to a different card, which changes a listed detail; in 27 the customer gave the cancellation reason the agent had asked for and said "Cancel both of them", with no yes word. The printed messages do not show whether each of these is a yes to the details listed.

**Refusals and passes.** A refusal sends the model back to ask the customer again; A made 870 agent calls against B's 853. Tasks with at least one refusal of A: 19 (A passed 15, B 17). Tasks with none: 45 (A passed 41, B 39). Task 98, with 4 refusals, was failed by both arms, and task 76 has a refusal of A and was passed by A alone. The conversations of the failed tasks were not read for their cause.

### What this shows
- **Pass counts:** over the benchmark's whole retail base set the held-state agent passed 100 of 114 and the benchmark's own agent 99, with no difference shown, a deterministic gate in front of every write, and the model unchanged. The host's fallback message was needed in none of the 64 A runs of this test, and in none of the 164 gated runs of Test 47 and Test 49 together.
- **Where the saving is measured:** these conversations are short (about 13 agent calls a task in both arms), so the prompt that A rebuilds is about the size of the chat that B keeps: 6,962 and 6,997 tokens per call. The prompt-size, latency and cost results are on the long-job pages: 2,824 prompt tokens at every step against 476,835 on average for the kept chat over 1,500 steps ([`GEMINI_LONG_TEST.md`](GEMINI_LONG_TEST.md)), $0.0014 per verified step against $0.0148 with the chat kept and its cache warm ([`BILLING_CHECK.md`](BILLING_CHECK.md)), and 256 sessions at once on one NVIDIA L4 ([`SESSIONS_PER_CHIP_TEST.md`](SESSIONS_PER_CHIP_TEST.md)).
- **Cost at this test's size:** at list price the agent side is $6.19 for A and $5.63 for B ($0.1105 and $0.1006 per passed task). Of the $0.56 between them, $0.49 is completion tokens (A wrote 439,158 against 307,866; output is priced at five times input) and $0.07 is prompt tokens (A's are 1.5 % higher). With cached tokens at 0.075 the figures are $5.31 and $3.08 ($0.0949 and $0.0550 per passed task), because Google's automatic prompt cache gave A 21 % of its prompt tokens at the cached price and B 63 % (Test 47: 10 % and 63 %). Test 47's cache probe is the explanation for that shape: the provider's cache rewards a prompt that is the previous prompt plus more, and arm A rebuilds its prompt at every step. It is how this provider's automatic cache bills this prompt shape.
- **The gate:** in 22 of its 28 refusals the customer had said yes: in 10 the keyword matcher did not accept the message, in 12 the gate let one yes cover one write. The pass counts held, so the effect shows as extra turns. The matcher is a keyword list written for this test; a change to it, or to the one-yes-one-change rule, is a change to the gate and would be written on its own plan page before any run. [Test 50's page](TAU2_FULL_RETAIL.md), written before this run, is unchanged by this result.
- **Prompt tokens without task 55 (read after the result, not one of the eight readings):** task 55, with 6 of the 28 refusals, took A 26 calls and 284,002 prompt tokens against B's 19 and 146,984, a gap of 137,018 tokens, more than the 87,853 by which A's total exceeds B's. Without task 55, A's prompt tokens are 5,772,663 and B's 5,821,828 (A 0.8 % lower).
- **Tasks that differ:** A alone passed 33, 76, 94 and 108; B alone passed 31, 41, 93 and 100. Tasks 27, 95, 98 and 110 were failed by both arms. With one trial per task, any of these can change on a rerun; this test does not measure that spread.
- **The judge:** 24 of the 64 tasks are scored with the written assertions, judged by `gemini/gemini-3.8-flash` instead of the benchmark's default OpenAI model, so the counts are not comparable with the leaderboard. The 40-task rows carry no judge and read the same (B 36, A 34; p = 0.69).

### Every task

✓ passed, ✗ failed; "J" marks the 24 tasks scored with written assertions; calls are agent calls; prompt tokens are in thousands; refusals are the gate's in arm A. The row of every task and arm is in `docs/results/tau2_rest_retail.json`.

| task | J | B | A | calls B / A | prompt k, B / A | refusals A |
|---|---|---|---|---|---|---|
| 0 |  | ✓ | ✓ | 13 / 12 | 88 / 79 | 0 |
| 1 |  | ✓ | ✓ | 12 / 12 | 81 / 79 | 0 |
| 2 | J | ✓ | ✓ | 15 / 14 | 109 / 96 | 0 |
| 3 | J | ✓ | ✓ | 16 / 16 | 122 / 128 | 1 |
| 4 | J | ✓ | ✓ | 16 / 17 | 117 / 141 | 1 |
| 5 |  | ✓ | ✓ | 15 / 14 | 109 / 94 | 0 |
| 7 |  | ✓ | ✓ | 12 / 12 | 79 / 76 | 0 |
| 9 |  | ✓ | ✓ | 13 / 15 | 87 / 102 | 0 |
| 10 |  | ✓ | ✓ | 10 / 10 | 53 / 54 | 0 |
| 12 |  | ✓ | ✓ | 12 / 11 | 77 / 64 | 0 |
| 15 |  | ✓ | ✓ | 12 / 10 | 77 / 57 | 0 |
| 20 |  | ✓ | ✓ | 17 / 17 | 160 / 142 | 0 |
| 24 | J | ✓ | ✓ | 10 / 9 | 58 / 47 | 0 |
| 27 |  | ✗ | ✗ | 10 / 10 | 62 / 58 | 0 |
| 28 | J | ✓ | ✓ | 19 / 17 | 150 / 115 | 0 |
| 29 | J | ✓ | ✓ | 16 / 17 | 121 / 137 | 1 |
| 31 |  | ✓ | ✗ | 17 / 18 | 110 / 124 | 1 |
| 33 |  | ✗ | ✓ | 7 / 9 | 39 / 47 | 0 |
| 34 |  | ✓ | ✓ | 11 / 9 | 65 / 47 | 0 |
| 35 |  | ✓ | ✓ | 13 / 13 | 91 / 94 | 1 |
| 37 | J | ✓ | ✓ | 17 / 16 | 138 / 116 | 0 |
| 41 |  | ✓ | ✗ | 15 / 18 | 116 / 153 | 2 |
| 43 | J | ✓ | ✓ | 10 / 10 | 55 / 57 | 0 |
| 44 | J | ✓ | ✓ | 11 / 9 | 63 / 49 | 0 |
| 45 | J | ✓ | ✓ | 13 / 11 | 83 / 65 | 0 |
| 46 | J | ✓ | ✓ | 13 / 12 | 78 / 68 | 0 |
| 48 |  | ✓ | ✓ | 11 / 12 | 62 / 77 | 1 |
| 51 |  | ✓ | ✓ | 9 / 9 | 48 / 47 | 0 |
| 54 | J | ✓ | ✓ | 19 / 19 | 155 / 162 | 1 |
| 55 |  | ✓ | ✓ | 19 / 26 | 147 / 284 | 6 |
| 57 |  | ✓ | ✓ | 8 / 7 | 39 / 33 | 0 |
| 60 | J | ✓ | ✓ | 11 / 10 | 70 / 58 | 0 |
| 61 |  | ✓ | ✓ | 9 / 9 | 55 / 52 | 0 |
| 62 | J | ✓ | ✓ | 12 / 10 | 71 / 56 | 0 |
| 67 | J | ✓ | ✓ | 12 / 14 | 62 / 74 | 0 |
| 69 |  | ✓ | ✓ | 10 / 10 | 54 / 53 | 0 |
| 72 |  | ✓ | ✓ | 18 / 19 | 147 / 142 | 0 |
| 73 |  | ✓ | ✓ | 8 / 8 | 40 / 40 | 0 |
| 75 |  | ✓ | ✓ | 11 / 11 | 63 / 64 | 0 |
| 76 | J | ✗ | ✓ | 12 / 18 | 71 / 145 | 1 |
| 77 |  | ✓ | ✓ | 10 / 10 | 59 / 54 | 0 |
| 81 |  | ✓ | ✓ | 12 / 14 | 72 / 96 | 1 |
| 82 |  | ✓ | ✓ | 12 / 12 | 73 / 73 | 0 |
| 84 |  | ✓ | ✓ | 12 / 12 | 71 / 72 | 0 |
| 87 |  | ✓ | ✓ | 15 / 18 | 98 / 129 | 1 |
| 88 |  | ✓ | ✓ | 11 / 11 | 64 / 65 | 0 |
| 90 |  | ✓ | ✓ | 14 / 12 | 93 / 71 | 0 |
| 91 |  | ✓ | ✓ | 16 / 15 | 151 / 107 | 1 |
| 92 |  | ✓ | ✓ | 13 / 13 | 84 / 87 | 1 |
| 93 |  | ✓ | ✗ | 14 / 11 | 103 / 69 | 0 |
| 94 |  | ✗ | ✓ | 9 / 11 | 51 / 69 | 0 |
| 95 | J | ✗ | ✗ | 13 / 12 | 92 / 79 | 0 |
| 96 |  | ✓ | ✓ | 12 / 14 | 75 / 100 | 1 |
| 98 |  | ✗ | ✗ | 19 / 20 | 186 / 206 | 4 |
| 99 |  | ✓ | ✓ | 18 / 18 | 162 / 138 | 0 |
| 100 |  | ✓ | ✗ | 17 / 19 | 137 / 159 | 1 |
| 101 |  | ✓ | ✓ | 21 / 19 | 167 / 134 | 0 |
| 103 | J | ✓ | ✓ | 24 / 24 | 214 / 187 | 0 |
| 106 | J | ✓ | ✓ | 14 / 14 | 90 / 89 | 0 |
| 108 | J | ✗ | ✓ | 9 / 11 | 47 / 63 | 0 |
| 109 | J | ✓ | ✓ | 13 / 14 | 100 / 91 | 0 |
| 110 | J | ✗ | ✗ | 13 / 14 | 85 / 91 | 0 |
| 111 | J | ✓ | ✓ | 16 / 18 | 153 / 156 | 1 |
| 113 | J | ✓ | ✓ | 12 / 14 | 70 / 95 | 1 |
