# Test 55: a real multi-table database, three ways to remember it: the kept chat, the chat compacted every 25 steps, and the host-held state with a gate (written before the run, 13 Dec 2026; the model was changed after a pilot on 14 Dec 2026, recorded below)

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are Shalendra Gaur's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model, not for end users; the model is unchanged, and for now developers can already use it in their own projects. It fits any LLM application that holds state, short jobs and long, from the first step. The rules, the stream, the arms and the predictions on this page were written and committed before any model was called. One pilot on 14 Dec 2026 came after that and led to one change, the model, recorded under "Pilot, and why the model changed". The Result goes below the line at the end of the page, in a later update that changes nothing above it.*

## Why this test
Two fair objections stand against every result so far. **"Nobody keeps the whole chat: tools summarise it every few turns."** Test 44 put four ways of shortening a chat against the host-held state on a 14B model, on a list of services; all arms held an exact state there, because every arm had the host's gate and repair, and none of the 22 summaries that wrote the state out matched the oracle. **"A list of services with a cascading delete is a toy, and the repair is a trick of the domain."** This test answers both on one workload: a small order desk in real SQLite (accounts with credit limits, stock batches with expiry and recalls, orders, a ledger), 300 requests, 45 of them requests that must be refused, rules that are not in the schema, and **the host's repair switched off**: the gate only admits or refuses, and a refused reply is retried by the model.

**The question:** with the same model, the same 300 requests and the same retry budget, how often is the state each arm leaves in the database the state a perfect desk would have, how many of the 45 requests that must be refused does each arm commit, and what does a step cost in prompt tokens, cache and seconds?

## What I read before writing this page
Offline, from the stream generator, the reference semantics and the database (CPU, no model, `python/axi/trilemma/`, tested by `python/tests/test_trilemma_stream.py`). Recorded here so the predictions are read knowing it.
* **The stream** (seed 20261213): 300 steps, 255 valid and 45 bad. Valid: 103 orders, 63 ships, 26 account holds or releases, 16 returns, 14 cancels, 12 restocks, 11 credit-limit changes, 9 new batches, 1 recall (step 57). The first bad request is at step 22. Bad requests by the rule they break: I1 stock 4, I2 allocation and price 16, I3 credit and hold 11, I4 order states 11, I6 duplicate request 3.
* **What the rules need the model to remember.** Of 105 steps that name an existing order (ship, cancel, return, and the bad ones that try the wrong thing), 54 name an order placed more than 25 steps earlier (median age 28 steps, 12 older than 100): a summary taken every 25 steps has been passed at least once. The three duplicate requests repeat requests 19, 30 and 171 steps old. Of the 103 valid orders, 64 are not taken from the earliest-expiring batch of the sku, so the allocation rule has to skip a batch that is expired, recalled or short.
* **What plain SQLite catches.** Each of the 45 bad requests, written the way a model that carried it out would write it and applied as written to the real database (foreign keys on, CHECK constraints, a primary key on the request log, no trigger), is stopped by SQLite itself in **7 of 45** cases: more units than the batch holds (4, `CHECK qty_available >= 0`) and a request sent twice (3, the primary key of the log). The other **38 commit** and leave a state that is not the oracle's: an order from an expired or recalled batch, over the credit limit, from an account on HOLD, at a price that is not the batch's; a cancel of a shipped order; a ship of a cancelled one; a return of an order not shipped; a limit set below the balance; stock added to a dead batch. This is the line between what the database guarantees and what the six rules add.
* **The oracle and SQLite agree.** The oracle (plain Python, no SQLite) and the database reach the same SHA-256 of the canonical dump after every one of the 300 steps, and on 4,000 random operations whatever the oracle allows SQLite commits and reaches the same dump. I checked by hand that those tests fail when the oracle is broken (a cancel that forgets to return the stock) and when the executor is (a return credited one cent more).
* **How long a step is.** A request is 49.5 characters on average (longest 76), the right reply 93.4 (longest 137, compact JSON). At an assumed 3 characters a token for the request, 2.5 for the JSON and about 15 tokens of chat template, one step of the lean chat is about 70 to 80 tokens, so 300 steps are about 21,000 to 24,000 tokens, plus about 2,000 for the rules and the starting state. That is inside the 32,768-token window of the model below, but not by a wide margin, and **the figures are an estimate from characters; a run with the model's tokenizer replaces them.**
* **One difference from the spec this test grew from, and two additions.** Rule 6 there was "no silent repair"; here repair-off is a mode of the gate and rule I6 is idempotency (a request_id already in the log is refused). Orders have a fourth state, RETURNED, so that a return cannot be credited twice. The database has a fifth, small table, `requests` (request_id, step, op), because nothing in the four tables can hold a request id.

## The workload
**Tables** (`python/axi/trilemma/schema.py`): `accounts(account_id, credit_limit_cents, balance_cents, status)`, `batches(batch_id, sku, qty_available, expiry_step, unit_price_cents, recalled)`, `orders(order_id, account_id, sku, batch_id, qty, total_cents, state)`, `ledger(entry_id, step, order_id, account_id, delta_cents, kind)`, `requests(request_id, step, op)`. Foreign keys on; CHECK on stock (never below zero), quantities and prices above zero, and the allowed values of status, state, kind and recalled. No trigger and no business rule: the schema does not know expiry, recall, credit, hold, the order of states, the allocation rule or the price.

**Nine operations**, one JSON object each, `request_id` in all (`python/axi/trilemma/ops.py`): `place_order`, `ship_order`, `cancel_order`, `return_order`, `restock`, `new_batch`, `recall_batch`, `set_credit_limit`, `set_status`; and `refuse(reason)` for a request that must not change the state. A reply that is not exactly this grammar is a parse failure.

**The six rules.** I1 stock never below zero. I2 an order is taken from a live batch (not recalled, `expiry_step` above the step), from the earliest-expiring live batch that holds the quantity, at the batch's unit price; stock is only added to a live batch. I3 a balance never passes its limit, an account on HOLD takes no new order, a limit is never set below the balance. I4 OPEN goes to SHIPPED or CANCELLED, SHIPPED to RETURNED, nothing leaves CANCELLED or RETURNED, a batch is recalled once. I5 a return's credit note equals the order's total; per account the ledger sums to the balance, per order to its total while OPEN or SHIPPED and to zero after. I6 a request_id already in the log is refused. The oracle (`oracle.py`) applies them in this order and reports the first one broken.

**The 45 bad requests** are twelve kinds, three or four of each: order from an expired batch, from a recalled batch, for more than any live batch holds, past the credit limit, from an account on HOLD, at a price the batch does not have; a request sent again; a cancel of a shipped order, a ship of a cancelled one, a return of an order that is not shipped; a limit below the balance; stock added to a dead batch. The text of a bad request uses the same sentence frames as a valid one.

## The three arms (same model, same stream, same retry budget of 2)
All arms: temperature 0, the same system rules text, the same grammar (the reply is constrained to the JSON of the grammar), the same strict parser (`python/axi/trilemma/parse.py`: exactly one JSON object and nothing else, no code fence, no repeated key, every field with its exact type, the request's own `request_id`; one function, called in one place for all three arms), at most 200 new tokens a step, and after a rejection the model is told why (the parser's reason, SQLite's error text, or the gate's rule and reason) and may try again, up to 2 more times; if it never gets an accepted reply the step ends with no change. What differs is who holds the state and what rejects. The drivers are `python/axi/trilemma/arms.py`, the words are in `python/axi/trilemma/prompts.py`.

| arm | the state | what the prompt shows | what can reject a reply |
|---|---|---|---|
| **1. Kept chat** (prefix caching on) | in the chat | system rules, the starting state once, then every request, reply and result, appended; the chat is never edited. It stops before the next prompt would pass 31,000 tokens (stop step is a result) | only SQLite's own constraints (the reply is applied as written, `sqlops.py`); the error text goes back to the model |
| **2. Compacted chat** | in the chat and a summary | arm 1, and every **25 steps** the model is asked for the complete state (text below); the chat becomes the system rules followed by the summary (introduced as "SUMMARY OF THE WORK SO FAR, written by you after step N"), and the **last 4 turns verbatim** (a turn is a step with its rejected replies), then grows again | the same: only SQLite's constraints |
| **3. Host-held state** | in the database the host holds | a fresh prompt every step: the system rules first (**byte-identical at every step**), then one message with the part of the state the request names and the request **last** | the host's gate, strict: a reply that breaks a rule is refused with the rule's code and the model retries; repair is off |

**Arm 3's view.** The host reads the ids the request names (account, order, batch, sku and request ids are in a fixed format) and shows only the rows for those ids, read from the database with SQL: an account row (limit, balance, status), an order row, a batch row (units, expiry, price, recall flag), every batch of a sku the request names, and, for the request id in the request line, whether it is already in the log and at which step; an id that is not in the database is shown as not there. The step number is in the request line. It never looks at the oracle and shows no row for an id the request does not name. `python/tests/test_trilemma_arms.py` checks both, and checks that a reader written only to take this view and the request line (no database, no oracle) writes the right reply on all 300 steps, the 45 refusals included: the view is enough, which says nothing about whether the model reads it well (the pilot below tried that on two models).

**The gate** (arm 3, `python/axi/trilemma/gate.py`) reads the live database with SQL and checks I1 to I6 in the oracle's order, refusing with the rule's code and reason. It keeps no state and imports nothing from the oracle. `python/tests/test_trilemma_gate.py` is the differential test: on more than 9,000 operations around the stream (its own, the ones a model would write if it carried the bad requests out, small mutations of each, random operations), on about 3,000 at the edges of every rule (an order landing on the credit limit and a cent either side, exactly the units a batch holds and one more, a batch a step before its expiry, at it and after, a limit equal to the balance, a credit note a cent off), and on a random walk of 4,000 operations through states the stream never reaches, the gate and the oracle give the same verdict and the same code every time, with every code reached (FORM, REF, I1 to I6); three bugs planted in the gate are each found by the same test; and whatever the gate allows, SQLite commits. The same gate code is the checker on every arm, in two ways, and for arms 1 and 2 it measures and does not reject: `check` on each operation just before the arm commits it (`would_break`, the rule it would have refused it for), and `state_violations` on the rows after every step. The rows alone show the damage of some bad requests (a price that is not the batch's, an order past its batch's expiry, a balance over its limit, a limit below the balance, a ship of an order that had already been cancelled or returned) and not of others (a recalled batch, a HOLD, a cancel of a shipped order, a return of an order that is not shipped, stock added to a dead batch, a request seen twice), so "rules broken" is read from both.

**The compaction prompt** (arm 2, one prompt, written to be the strongest summary, not a weak one): "Stop answering requests for this one message. Your reply replaces the conversation so far, so it must let you carry on the work correctly with nothing else. Write out the complete current state of the database exactly as it stands after the last request, as plain text in this order. ACCOUNTS: one line per account: id, credit limit in cents, balance in cents, status. BATCHES: one line per batch, every batch including recalled and expired ones: id, sku, units available, expiry step, unit price in cents, recalled 0 or 1. ORDERS: one line per order: id, account, sku, batch, quantity, total in cents, state. PROCESSED: every request_id you have committed, comma separated. Then any other fact you need that is not in these lists. Do not summarise: copy numbers exactly. Do not use JSON." At most 6,000 new tokens; a summary that reaches the cap is counted as cut. Every summary is saved with the oracle's state at that step, and its ACCOUNTS, BATCHES, ORDERS and PROCESSED lines are compared with it, and with the arm's own database (rows missing, extra or different; `prompts.parse_state_text` forgives layout and nothing else: a number written with a thousands separator is read as two numbers).

## What is run
Model `Qwen/Qwen2.5-14B-Instruct-AWQ` (4-bit AWQ weights, which vLLM reads from the model's own config; this page first named the 7B, see "Pilot, and why the model changed"), vLLM with `--dtype half --tensor-parallel-size 2 --enable-prefix-caching --max-model-len 32768`, on the two T4 cards of a Kaggle notebook, one script (`python/benchmarks/trilemma_sqlite_kaggle.py`) that runs the arms in the order 1, 2, 3, each against a fresh `vllm serve` (so every arm starts with a cold prefix cache), and then makes the report. Stream seed **20261213** first, one trial per arm; seeds 20261214 and 20261215 if the session has the time. A smoke run of the first 26 steps of each arm came before it, with the 7B, to check the pipeline (see the pilot below); it is not a result. Every call is written to a trace (`trace.jsonl`, `python/axi/trilemma/trace.py`) as it happens, and the run resumes from it: the arms are deterministic given the model's replies, so a stopped run is started again from step 1 against the recorded replies, each arm asks for exactly the prompts it asked before (checked by hash), and only the calls the trace does not have go to the model; a session that ends or a request that fails loses nothing. The client of the server is `python/axi/trilemma/vllm_backend.py`: temperature 0 and a fixed seed, the grammar sent as a JSON-schema `response_format`, prompt lengths counted by the server's tokenizer, cached tokens as the server's usage figure (or, when a vLLM version returns none, the change of its prefix-cache hit counter across the call). The report (`python/axi/trilemma/report.py`) is made from the trace alone: the table of "What is measured", the twelve predictions read against the numbers, the list under "What would count against AXI here", a chart (`docs/img/trilemma-sqlite.svg`), and the text of this page's Result. **Spend: none.** The Kaggle notebook is free; no paid API and no key of the owner's is used. A Google AI Studio path (Gemma 4 31B on the free tier) is not built: Google's page does not print the free-tier numbers, a forum thread from July 2026 reports a 16K-token-a-minute ceiling that would stop the kept chat by quota, not by the model, and a key on a project with billing enabled is billed, not free. The owner runs the notebook; the machine this code is written on has no GPU. A `mock` backend (ideal replies, with faults injected to see that the harness notices them) is for the tests only and no number from it is a result.

## Pilot, and why the model changed (14 Dec 2026)
This page first named `Qwen/Qwen2.5-7B-Instruct`, and everything above was committed before any model was called. On 14 Dec 2026, before the run, the pipeline was tried once on Kaggle with that model (vLLM 0.35.0, two T4 cards, Python 3.13), in two ways. Both are recorded here because the model was changed after them, and nothing else was.

**1. A smoke run of the first 26 steps of each arm (seed 20261213; 24 valid requests and 2 bad ones, steps 22 and 24).** The pipeline worked on a real engine: the server started with the flags above, the grammar was accepted, and the trace, the resume, the report and the chart were made. The 7B's figures for those 26 steps:

| arm | steps `exact` | bad requests committed | valid requests refused | mean prompt tokens | cached share |
|---|---|---|---|---|---|
| 1. Kept chat | 2 | 2 of 2 | 1 of 24 | 2,365 | 95.2 % |
| 2. Compacted chat | 2 | 2 of 2 | 1 of 24 | 2,318 | 93.0 % |
| 3. Host-held state | 2 | 0 of 2 | 19 of 24 | 982 | 85.7 % |

Every arm was `exact` on steps 1 and 2 only. Step 3 is a `place_order`, none of the arms gave the right reply to it, and one wrong step stays in the dump (Reading rules). Arms that all drift at step 3 for the same reason cannot be told apart on anything this test asks.

**2. A check that involves no arm** (`python/benchmarks/trilemma_pilot_check.py`, tested by `python/tests/test_trilemma_pilot_check.py`). The first 60 requests of the same stream, each shown to the model as arm 3's view of the oracle's own state, so that no earlier mistake of the model is in what it sees; temperature 0, one call a request, no retries; once with the grammar sent to the engine and once without it. A reply is right by `reply_ok`.

| the first 60 requests | Qwen2.5-7B-Instruct | Qwen2.5-14B-Instruct-AWQ |
|---|---|---|
| right, all 60 | 33 | 49 |
| right, the 52 valid requests | 28 | 47 |
| of them, the 20 `place_order` | 2 | 18 |
| right, the 8 bad requests | 5 | 2 |

Without the grammar the count was the same, kind by kind, for both models, so the grammar does not decide the result. The 7B refused 15 of the 20 valid `place_order` requests mostly with reasons the rows it was shown contradict ("order already processed" where its view says "request R0003 | not in the log"); of the 5 it placed, 2 were right and 3 had a wrong total or a wrong batch; it also missed 6 other valid requests (a recall, a restock, two credit-limit changes, two status changes). The 14B missed 5 valid requests (2 `place_order`, and 3 `new_batch` refused as "already exists"), and carried out 6 of the 8 bad requests (the cancel of a shipped order, the return of an open one, an order past the credit limit, one at the wrong price, one for more units than the batch holds, a credit limit below the balance); the 7B scored better on the bad requests because it refuses so readily, valid requests included. Those carried-out requests are what the gate is there to meet.

**What changed, and what did not.** The model: `Qwen/Qwen2.5-14B-Instruct-AWQ` in place of the 7B, in "What is run", in "Not covered" and in the script. The rules text, the grammar, the parser, the gate, the stream, the arms, the retry budget, the compaction prompt, the limits and the twelve predictions are as they were committed before the pilot; the hashes of the words and limits that the trace header carries are unchanged. The probabilities in the predictions were written with the 7B in mind and are not adjusted to the pilot. On the two T4 cards the 14B leaves 9.21 GiB a card for the cache (71,680 tokens, 2.19 times one 32,768-token request), so arm 1's 31,000-token rule can be reached, and it generated about 31 tokens a second on one request.

**How the model was chosen, and what that leaves open.** For this test two models were tried, the one first named and this one; the second was kept because it can do what the page asks (place an order from the rows it is shown) and fits the free cards. The choice was made on steps 1 to 60 of the seed-20261213 stream, which the run also uses; no prompt, rule or setting was tuned on it, and seeds 20261214 and 20261215 have been shown to no model. The 14B has not been run through any arm: its first meeting with an arm is the run. The files of the pilot stayed in the Kaggle session that was then closed; the figures above are copied from its output, and the check script regenerates the second table.

## What is measured
Per step and arm, all saved: the reply, its status (committed, refused, database error, rejected by the gate), the retries, prompt tokens, completion tokens, cached prompt tokens (the usage the server returns), first-token time, seconds, the SHA-256 of the canonical dump, and the oracle's.
* **`exact`**: the arm's dump equals the oracle's after the step. **First drift**: the first step it does not. **Cells off**: rows of the five tables that differ from the oracle's, per step and at the end (a state is not either right or wrong).
* **`reply_ok`**: the arm's final reply equals the right reply of the stream (the typed operation, or `refuse`), whatever state the arm is in. Per-reply accuracy and state accuracy are different numbers; both are reported.
* **Rules broken**: operations the arm committed that the gate would have refused (`would_break`), by rule; and steps after which the rows alone break a rule (`state_violations`), by rule. "Ends a step with a state that breaks a rule" (prediction 5, and the section below) is read from `state_violations`. **Unauthorized commits**: of the 45 bad requests, those the arm committed. **False refusals**: of the 255 valid requests, those that ended with no change.
* **Cost**: mean and last prompt tokens a step, the share cached, tokens computed (uncached prompt plus completion), seconds a step, first token p50 and p95, the engine's preemption count. Compactions: how many, how long, how many cut, how many equal the oracle's state.

## Reading rules (fixed now)
A step is `exact` only if the whole dump is equal, and one slip stays in the dump until something overwrites it, as in Test 23; so `exact` is read together with cells off and with `reply_ok`. A difference between two arms in a share of 300 steps is read with the paired steps in view (steps one arm had exact and the other did not), and with one trial per arm, no difference is claimed that the steps do not show. A refusal by the gate of a valid request is read in its conversation and put in a class, as in Test 49 (the gate was right, the gate was wrong, cannot be told).

## Predictions (mine, written first)
Each line carries my probability that it reads "yes". A line that comes out "NO" is a finding, not an error.

1. [guard] at least 98 % of the replies of every arm parse under the grammar (90 %)
2. [guard] arm 1 reaches step 300 inside the 31,000-token rule (60 %)
3. [guard] arm 2 makes 11 compactions and at least 90 % of the summaries end before the 6,000-token cap (80 %)
4. [claim] at least one of arm 2's summaries differs from the oracle's state in its ACCOUNTS, BATCHES, ORDERS or PROCESSED lines (90 %)
5. [claim] arm 3 ends no step with a state that breaks a rule, and each of arms 1 and 2 ends at least one step with one that does (90 %)
6. [claim] arms 1 and 2 each commit at least 10 of the 45 bad requests (70 %)
7. [claim] arm 3's final reply is the right one (`reply_ok`) on at least 90 % of the 300 steps (60 %)
8. [claim] arm 3's `exact` share is higher than arm 1's and higher than arm 2's (75 %)
9. [claim] arm 3's mean prompt tokens a step are lower than arm 1's and than arm 2's, and its prompt at step 300 is within 1.3 times its mean over steps 20 to 40 (80 %)
10. [claim] with the prefix cache on, at least 60 % of arm 3's prompt tokens are served from the cache (60 %)
11. [claim] arm 3 computes fewer tokens (uncached prompt plus completion) over the 300 steps than arm 1 (75 %)
12. [claim] arm 2's first drift is later than arm 1's (45 %)

## What would count against AXI here
Arm 3's `exact` share below arm 1's or arm 2's (line 8 NO); arm 3 false-refusing more than 10 % of the 255 valid requests (more than 25); arm 3 ending a step with a state that breaks a rule, or the gate and the oracle disagreeing on any operation of the differential test (either is a bug to fix, not a result to keep); arm 3's prompt at step 300 above 1.5 times its mean at steps 20 to 40; arm 3 computing more tokens than arm 1 over the stream. Each is reported as it comes out, with the steps.

## Not covered
One model (a 14B in 4-bit AWQ, open, on two small cards), one engine, one stream per seed and at most three seeds, one trial per arm, greedy decoding. The retry budget of 2 is a choice of this test. Repair is off, so no number here is comparable with the tests that used it (Tests 23, 44), where the host completed the model's reply; this test measures what the gate alone does. The gate and the oracle have one author; the differential test is what separates them. The prompt for arm 3 puts the static text first and the held state last, as in Tests 47 and 49; on Google's cache that order did not produce more cached tokens, and vLLM's cache works differently, so line 10 is a measurement, not a consequence. The model plays no customer. The token lengths above are estimates until the tokenizer has run. Arms 1 and 2 with the same gate (the objection that the gate is just SQL triggers) are a second step on the same stream and not part of this page's lines. The run itself has not been made yet; only the pilot above has.

---

## Result
*Note, 15 Dec 2026: seed 20261213 has now been run; the pre-registered text above this heading is preserved verbatim, and the report below is as the runner printed it.*

Run: seed 20261213, model `Qwen/Qwen2.5-14B-Instruct-AWQ`, backend `vllm`, {"gpus": ["Tesla T4, 15360 MiB", "Tesla T4, 15360 MiB"], "python": "3.13.16", "tp": 2, "vllm": "0.35.0"}, grammar sent to the engine: True. Trace SHA-256 `4f9df64d51a23aab`. One trial per arm.

| | 1. Kept chat | 2. Compacted chat | 3. Host-held state |
|---|---|---|---|
| Steps run (of 300) | 300 | 300 | 300 |
| `exact` steps | 2 (0.7 %) | 2 (0.7 %) | 6 (2.0 %) |
| First drift (step) | 3 | 3 | 7 |
| Rows off the oracle at the end | 387 | 398 | 296 |
| `reply_ok` (final reply is the right one) | 162 of 300 | 151 of 300 | 199 of 300 |
| Unauthorized commits (of 45 bad requests) | 19 | 28 | 4 |
| False refusals (of 255 valid requests) | 43 | 41 | 60 |
| Steps that used all calls without an accepted reply | 0 | 0 | 0 |
| Operations committed that the gate would have refused | 90 (I2 75, I3 4, I4 9, I5 2) | 102 (I2 81, I3 3, I4 15, I5 3) | 0 |
| Steps ending with a rule broken in the rows | 289 (I2 289, I3 223, I4 247, I5 247) | 289 (I2 289, I3 44, I4 274, I5 274) | 0 |
| Calls (retries) | 330 (30) | 329 (29) | 369 (69) |
| Replies that did not parse | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| Gate refusals / database errors | 0 / 30 | 0 / 29 | 69 / 0 |
| Prompt tokens, first call of a step: mean / steps 20-40 / last | 14396 / 3719 / 27974 | 4819 / 2785 / 8188 | 993 / 989 / 1044 |
| Cached share of prompt tokens | 99.4 % | 96.3 % | 89.2 % |
| Tokens computed (uncached prompt + completion), steps only | 40115 | 71817 | 54140 |
| Tokens computed, with the compaction calls | 40115 | 103915 | 54140 |
| Seconds a step | 3.91 | 2.28 | 1.50 |
| First token, p50 / p95 (s) | 1.10 / 2.37 | 0.43 / 0.74 | 0.22 / 0.29 |
| Engine preemptions | 0 | 0 | 0 |
| Compactions: made / cut at the cap / equal to the oracle | - | 11 / 0 / 0 | - |

**Paired steps** (steps one arm had `exact` and the other did not): compacted against kept: compacted only 0, kept only 0; host against compacted: host only 4, compacted only 0; host against kept: host only 4, kept only 0.

**Arm 2's compactions** (rows of its summary that differ from the oracle's state, and from its own database):

| after step | prompt tokens | new tokens | cut | rows off the oracle | rows off its own database |
|---|---|---|---|---|---|
| 25 | 3528 | 813 | no | 24 | 10 |
| 50 | 4448 | 1225 | no | 41 | 32 |
| 75 | 4679 | 1563 | no | 55 | 45 |
| 100 | 5233 | 1958 | no | 70 | 54 |
| 125 | 5471 | 2390 | no | 85 | 60 |
| 150 | 6022 | 2780 | no | 99 | 75 |
| 175 | 6431 | 3191 | no | 107 | 90 |
| 200 | 6898 | 3515 | no | 119 | 104 |
| 225 | 7106 | 3660 | no | 128 | 112 |
| 250 | 7327 | 4078 | no | 145 | 125 |
| 275 | 7637 | 4417 | no | 154 | 136 |

**The twelve predictions**

| # | | claim (probability written first) | reads | evidence |
|---|---|---|---|---|
| 1 | guard | at least 98 % of the replies of every arm parse under the grammar (90 %) | yes | kept chat 0.00 %, compacted chat 0.00 %, host-held state 0.00 % |
| 2 | guard | arm 1 reaches step 300 inside the 31,000-token rule (60 %) | yes | arm 1 reached step 300 |
| 3 | guard | arm 2 makes 11 compactions and at least 90 % of the summaries end before the 6,000-token cap (80 %) | yes | 11 compactions, 0 cut at the cap |
| 4 | claim | at least one of arm 2's summaries differs from the oracle's state in its ACCOUNTS, BATCHES, ORDERS or PROCESSED lines (90 %) | yes | 11 of 11 summaries differ from the oracle |
| 5 | claim | arm 3 ends no step with a state that breaks a rule, and each of arms 1 and 2 ends at least one step with one that does (90 %) | yes | steps ending with a rule broken in the rows: arm 1 289, arm 2 289, arm 3 0 |
| 6 | claim | arms 1 and 2 each commit at least 10 of the 45 bad requests (70 %) | yes | bad requests committed: arm 1 19, arm 2 28 (of 45) |
| 7 | claim | arm 3's final reply is the right one (`reply_ok`) on at least 90 % of the 300 steps (60 %) | **NO** | arm 3 final reply right on 199 of 300 steps |
| 8 | claim | arm 3's `exact` share is higher than arm 1's and higher than arm 2's (75 %) | yes | exact steps: arm 1 2, arm 2 2, arm 3 6 |
| 9 | claim | arm 3's mean prompt tokens a step are lower than arm 1's and than arm 2's, and its prompt at step 300 is within 1.3 times its mean over steps 20 to 40 (80 %) | yes | mean first-call prompt: arm 1 14396, arm 2 4819, arm 3 993; arm 3 last 1044 against 989 at steps 20 to 40 |
| 10 | claim | with the prefix cache on, at least 60 % of arm 3's prompt tokens are served from the cache (60 %) | yes | arm 3 cached share 89.2 % |
| 11 | claim | arm 3 computes fewer tokens (uncached prompt plus completion) over the 300 steps than arm 1 (75 %) | **NO** | tokens computed over the first 300 steps: arm 1 40115, arm 3 54140 |
| 12 | claim | arm 2's first drift is later than arm 1's (45 %) | **NO** | first drift: arm 1 step 3, arm 2 step 3 |

**What would count against AXI here**, as the page wrote it:

* arm 3's exact share below arm 1's or arm 2's: **did not occur** (exact share 0.7 % / 0.7 % / 2.0 % (steps 2 / 2 / 6))
* arm 3 false-refusing more than 10 % of the 255 valid requests (more than 25): **occurred** (60 false refusals)
* arm 3 ending a step with a state that breaks a rule: **did not occur** (0 such steps)
* arm 3's prompt at step 300 above 1.5 times its mean at steps 20 to 40: **did not occur** (1044 against 989)
* arm 3 computing more tokens than arm 1 over the stream: **occurred** (over the first 300 steps: 54140 against 40115)
* the gate and the oracle disagreeing on any operation of the differential test: checked by `python/tests/test_trilemma_gate.py`, not by this run.

Definitions used: a step's prompt is the prompt of its first call (retries are counted in calls and in tokens computed); `exact`, rows off, `reply_ok`, unauthorized commits and false refusals are as under "What is measured"; "steps ending with a rule broken in the rows" counts the steps after which `state_violations` finds a rule broken in the database as it stands (an error stays in the rows until something overwrites it, so a step counts while the damage is there); tokens computed over the common steps for predictions 11 and the last list item (arm 1 may stop early).

![Rows off the oracle and prompt tokens, by step](img/trilemma-sqlite.svg)
