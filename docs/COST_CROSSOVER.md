# The cost of a step against the length of the job: the kept chat with its cache, and the host-held state

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model: the host holds the state and the model is unchanged. It fits any LLM application that holds state, short jobs and long; this page is about what one step costs. No model was called to make it and nothing was bought: it is arithmetic on token counts saved from earlier runs, at the typed prices of `docs/results/price_check.json`. `python3 python/axi/crossover.py page` prints it, and `python/tests/test_crossover.py` checks that this page is that print.*

**In one paragraph.** A step of the kept chat costs what the prompt it sends again costs, and that prompt is the whole chat so far; a step of the host-held state costs one rebuilt prompt, whatever came before. So the two cross, and where they cross depends on how fast the chat grows against the size of the rebuilt prompt and on how much of the chat the provider's cache serves. On the saved 400-step job (Gemini 3.8 Flash) the kept chat grows by about 500 tokens a step and the rebuilt prompt is about 1,180 tokens: with Google's cache as it behaved, the host-held step cost less than the kept chat's from step 4 on (measured), and the whole job cost $3.85 against $0.57. If the cache were warm from the first step, the model puts the tie at step 23; at the hit ratios a recent study reports for sessions with gaps, at step 6 and 3; cold, at step 3. On short tasks the cache decides, and that is measured too: in the retail runs of tau2-bench (about 13 agent calls a task) the rebuilt prompt is as long as the chat (6,962 and 6,997 tokens a call) and Google's cache served the kept chat 63 % of its prompt against 21 % for the rebuilt one, so the kept chat cost $0.0036 a call at the cached price and the host-held arm $0.0061.

![Cost of one step against the step number: measured for 400 steps, modelled to 1,500](img/cost-crossover.svg)

## 1. Measured: the 400-step job (Test 23, seed 20261122)

The same job, model and stopping rule for both arms; every request logged with its prompt tokens and the cache reads the response reported. Dollars are Google's rates as read from its own billing report on 25 Nov 2026 ($0.75 input, $0.075 cached, $3.75 output per million tokens), the rates of `docs/BILLING_CHECK.md`.

| step | kept chat: prompt tokens | of them cached | kept chat: dollars | host-held: prompt tokens | host-held: dollars | kept chat over host-held |
|---|---|---|---|---|---|---|
| 1 | 849 | 0 | $0.0011 | 862 | $0.0010 | 1.1 |
| 5 | 2,904 | 0 | $0.0023 | 920 | $0.0014 | 1.6 |
| 10 | 5,415 | 0 | $0.0042 | 909 | $0.0013 | 3.3 |
| 20 | 10,377 | 0 | $0.0078 | 959 | $0.0009 | 8.8 |
| 50 | 25,310 | 22,795 | $0.0036 | 988 | $0.0010 | 3.7 |
| 100 | 50,050 | 47,511 | $0.0055 | 1,057 | $0.0011 | 5.1 |
| 200 | 99,679 | 97,155 | $0.0092 | 1,210 | $0.0011 | 8.3 |
| 400 | 198,405 | 195,884 | $0.0166 | 1,363 | $0.0012 | 13.4 |

Over the 400 steps the kept chat cost $3.85 and the host-held arm $0.57 (6.7 times). The kept chat's step cost more than the host-held step on 398 of the 400 steps; the last step on which it cost less was step 3. Its cache served nothing on the early steps (the first 28 requests of the kept chat had no cache read) and 97.0 % of the prompt tokens over the whole job. The host-held arm's responses reported no cache reads in the 400 steps, so its step cost is its prompt at the full input price plus its output (`docs/CACHE_PAIR_TEST.md`).

Counting only the steps after which the state is exact makes the gap larger: the kept chat's held state was right after 260 of 400 turns (first wrong turn 191), the host-held arm's after 400 of 400 (`docs/COST_PRICE_SWEEP.md`).

## 2. Measured: short tasks (tau2-bench retail, 64 of the 114 base tasks, one trial each)

These are the 64 retail base tasks that the first retail run (Test 47, 50 tasks, `docs/TAU2_PILOT.md`) had not covered; the tokens, cache reads and dollars below are those of these 64 (`docs/TAU2_REST_RETAIL.md`). Dollars are at the rates of section 1.

| arm | agent calls | prompt tokens a call | cached share of the prompt | completion tokens a call | dollars a call, list price | dollars a call, cached price |
|---|---|---|---|---|---|---|
| the benchmark's own agent (kept chat) | 853 | 6,997 | 63 % | 361 | $0.0066 | $0.0036 |
| the held-state agent | 870 | 6,962 | 21 % | 505 | $0.0071 | $0.0061 |

On these 64 tasks the benchmark's own agent passed 56 and the held-state agent 56; over all 114 base tasks (these 64 and the 50 of Test 47) the held-state agent passed 100 and the benchmark's own agent 99 (`docs/TAU2_REST_RETAIL.md`). At this length the chat has not grown past the rebuilt prompt: the two prompts are within 0.5 % of each other in size. Google's automatic cache served the arm whose prompt is the last prompt plus more (63 %) and served the rebuilt prompt less (21 %), so at the cached price the kept chat is the cheaper of the two on these tasks, and at list price the two are within 8 % of each other. This is the short end of the same curve, and the cost of a step there is set by the provider's cache, not by the state.

## 3. The model, and where the two tie

Fitted on the 400 measured prompts of the kept chat: its prompt at step n is about **474 + 495 n** tokens (static part and growth per step); the host-held arm's prompt, fitted the same way on its own 400 measured prompts, is about **918 + 1.3 n** (it grew from 862 to 1,363 tokens as the list grew, against 495 tokens a step for the kept chat; `docs/STATE_SIZE_SCALING_TEST.md` measures how its prompt behaves from 20 to 20,000 items). Output is the measured mean of each arm (34 and 145 tokens a step, the second with the model's thinking). A step is then `(prompt - cached) * input + cached * cached price + output * output price`. The kept chat's step cost rises faster with n than the host-held arm's, so there is a first step from which the kept chat costs more, and a job length from which its whole job does.

| cache share of the kept chat's prompt | first step from which the kept chat costs more | job length from which its whole job costs more |
|---|---|---|
| 97.0 % on every step (the share the warm run had over its 400 steps) | 23 | 45 |
| 58 % (15 to 30 minute gaps) | 6 | 10 |
| 18 % (gaps over an hour) | 3 | 5 |
| cold, no cache | 3 | 4 |

The same table at Claude Sonnet 5.5's list prices ($2.00 input, $0.10 cached, $10.00 output a million tokens, read on 26 Nov 2026 from the provider's price page, `docs/PRICE_CHECK.md`), first step from which the kept chat costs more: at 97.0 % cache share: step 39; 58 % (15 to 30 minute gaps): step 6; 18 % (gaps over an hour): step 3; cold, no cache: step 3. This prices the same measured token counts at those rates; Claude Sonnet 5.5 was not run.

## 4. What a job of each length costs a step

Cost per step over a whole job of N steps (steps 1 to N), at Google's rates, with the ratio to the host-held arm's cost per step over the same N steps.

| steps in the job | host-held, per step | kept chat, 97.0 % from step 1 | kept chat, 58 % (15 to 30 minute gaps) | kept chat, 18 % (gaps over an hour) | kept chat, cold, no cache |
|---|---|---|---|---|---|
| 10 | $0.0012 | $0.0004 (0.3x) | $0.0013 (1.0x) | $0.0021 (1.7x) | $0.0025 (2.0x) |
| 50 | $0.0013 | $0.0014 (1.1x) | $0.0048 (3.8x) | $0.0084 (6.6x) | $0.0100 (7.9x) |
| 100 | $0.0013 | $0.0026 (2.0x) | $0.0093 (7.2x) | $0.0161 (12.6x) | $0.0192 (15.0x) |
| 400 | $0.0014 | $0.0096 (6.7x) | $0.0359 (25.1x) | $0.0629 (44.0x) | $0.0750 (52.5x) |
| 1,000 | $0.0017 | $0.0238 (13.8x) | $0.0892 (51.9x) | $0.16 (90.9x) | $0.19 (108.5x) |
| 1,500 | $0.0020 | $0.0356 (18.1x) | $0.13 (68.1x) | $0.23 (119.4x) | $0.28 (142.5x) |

Reading it: the 97.0 % column at 400 steps gives $0.0096 a step, and the measured warm run cost $0.0096 a step, so the straight line and the cache share reproduce the measured job. The cache share is applied from step 1; in the run the first 28 requests had none, so the short-job end of that column is better for the kept chat than the run was. For the host-held arm the model gives $0.0014 a step over the 400 steps and the measured job cost $0.0014. Beyond 400 both prompts are extended along their fitted lines: at 1,500 steps about 744,000 tokens for the kept chat (the measured run's cap was 950,000) and about 2,900 for the host-held arm. The longer runs we have measured are on other pages: the kept chat's prompt averaged 476,835 tokens against AXI's flat 2,824 in the long-session run, a different job (`docs/GEMINI_LONG_TEST.md`, where the kept chat stopped at 457 turns and AXI ran 1,500 steps). The dollar figures of `docs/BILLING_CHECK.md` ($0.0014 a verified step against $0.0148 warm and $0.0870 cold) are those of the 400-step job on this page, not of the 1,500-step run.

## 5. What this does and does not say

* **Measured:** every number in sections 1 and 2, and the cold kept chat of the cache-pair run. **Modelled:** every number in sections 3 and 4 and every dashed line of the chart. The model is a straight line fitted on one job and a chosen cache share; a job whose chat grows more slowly or whose rebuilt prompt is larger or grows faster ties later, one whose chat grows faster ties earlier. The calculator below takes your own numbers.
* **One model, two job types.** Gemini 3.8 Flash, a list-edit job of 400 steps with about 30 sentences of text in every request, and a customer-service benchmark of about 13 calls a task. Other providers cache differently (the retail runs show how much that alone moves a short job).
* **The cache shares of 58 % and 18 %** are the hit ratios reported by Nixon, Tian, Zheng, Gunawi and Yang (arXiv 2612.11778, section 6.1) for sessions with a gap of 15 to 30 minutes and of over an hour before the next request; they are applied here to every step of this job, which is a simplification in the kept chat's favour on the early steps.
* **Exactness is separate.** The tie here is a tie in dollars a step. The kept chat's state was right after 260 of 400 turns in this job and the host-held arm's after 400, so per verified step the kept chat is dearer than its per-step figure.

## 6. The calculator

```
python3 python/axi/crossover.py calc --static 350 --growth 500 --rebuilt 1300 --kept-hit 0.97 --axi-hit 0.0 --kept-out 34 --axi-out 145 --prices 0.75 0.075 3.75
```

`--static` and `--growth` are the kept chat's prompt at step 0 and its growth per step, `--rebuilt` the host-held arm's prompt (and `--rebuilt-growth` how much it grows a step, 0 if it stays level), the hit shares are the cached shares of each arm's prompt, `--kept-out` and `--axi-out` the output tokens a step, and `--prices` the input, cached and output price per million tokens. It prints the first step from which the kept chat costs more, and the job length from which its whole job does. Measure your own growth and prompt sizes with `axi-audit` (`docs/AUDIT_YOUR_TRAFFIC.md`).

