# Test 59: Order Desk 300 on 40 seeds, with no model: the oracle against SQLite, what plain SQLite stops, three trivial policies, and which kinds each stream holds

*The architecture (AXI) is Rajnish Choubey's. The benchmark code, the tests and every measurement on this page are Shalendra Gaur's, with an AI assistant as a tool. No model was called, nothing was bought and no network was used; this page was written after the run, because the run is deterministic code and its figures are the saved file `docs/results/order_desk_sweep.json`, which `python/tests/test_order_desk_sweep.py` recomputes.*

## In one paragraph

The benchmark of [Test 55](TRILEMMA_SQLITE_TEST.md) (300 requests on an order desk in SQLite, 255 valid and 45 that must be refused, a plain-Python oracle that gives the right state after every step) was run so far on one stream. This test runs its generator, oracle and scoring on **40 streams** (seeds 20270001 to 20270040, 12,000 steps), with no model, to see what they do on their own. Three things came out. The oracle and SQLite agree on **every one of the 12,000 steps**. A reader that understands every request and carries all of them out, never refusing, ends **246 to 281 (mean 269.35) steps** of its 300 with a rule broken and still scores **0.78 on the share of right replies**, more than any of the three arms of Run 1 (0.54, 0.50 and 0.66); so the benchmark's headline is the balanced score below, read with the count of steps ending with a rule broken beside it: on the balanced score that reader scores 0.46, a policy that refuses everything 0.50, and one that carries out everything but refuses what SQLite itself stops 0.58. And 33 of the 40 streams hold all twelve kinds of bad request: the others miss one kind, for a reason the page gives, and a 40-stream set would take only streams that hold all twelve.

## What is run

For each seed `make_stream(seed)` (`python/axi/trilemma/stream.py`) gives the 300 requests, each with the oracle's right reply and, for a bad request, `naive_op`, the operation a model would write if it carried the request out. Four policies and one check are applied to a real SQLite database through `sqlops.apply_sql`, which applies an operation exactly as written, with the schema's own constraints and nothing else:

| policy | what it does |
|---|---|
| reference | the right reply at every step |
| isolated | each bad request alone, on the correct state at its step: how many does SQLite stop by itself |
| plain | a reader that understands every request and carries all of them out, never refusing, one operation after the other on the same database |
| plain, refusing what SQLite stops | plain, except that a request SQLite itself stops is answered with a `refuse`: what a careful application does when the database says no |
| refuse all | `refuse` at every step |

*Plain* is an upper bound for a reader that follows the text: it reads every request correctly by construction, which a model does not. Scores: the **share of right replies** (the typed operation for a valid request, a `refuse` with the request's id for a bad one, over 300); the **balanced score**, the share of the 255 valid requests answered right and the share of the 45 bad ones refused, each over its own count, averaged; **exact steps** (the database's dump equals the oracle's), **steps ending with a rule broken** (`gate.state_violations`, rules I1 to I5 read from the rows), **unauthorized commits** (bad requests carried out, of 45), **false refusals** (valid requests not carried out, of 255) and **rows off the oracle** at the end.

## Result

### 1. The oracle and SQLite agree

With the reference policy, on all 40 streams: exact on **300 of 300 steps** in every stream, 0 steps with a rule broken, 0 unauthorized commits, 0 false refusals, 0 rows off at the end, share of right replies 1.000. The streams are 40 different streams (distinct SHA-256 of the whole stream), each with 255 valid and 45 bad requests. The stream of seed 20261213 (Run 1) gives the same hash here as in Run 1's saved result, and the hashes of seeds 20261213, 20270001 and 20270040 are the same under three values of `PYTHONHASHSEED`.

### 2. What plain SQLite stops by itself

Each bad request applied alone to the correct state: SQLite stops **6 to 9 (mean 7.75)** of the 45 per stream and commits 36 to 39 (mean 37.25). The ones it stops are two kinds only, orders for more units than the batch holds (the `CHECK qty_available >= 0`, 155 over the 40 streams) and a request sent twice (the primary key of the request log, 155). On Run 1's seed it is 7 of 45, as the plan of Test 55 says (7 here).

### 3. Three trivial policies

Range over the 40 streams (min to max, mean):

| | reference | plain (never refuses) | plain, refusing what SQLite stops | refuse all |
|---|---|---|---|---|
| share of right replies | 1.000 | 0.720 to 0.803 (mean 0.784) | 0.763 to 0.847 (mean 0.819) | 0.150 |
| balanced score | 1.000 | 0.423 to 0.472 (mean 0.461) | 0.544 to 0.617 (mean 0.579) | 0.500 |
| exact steps (of 300) | 300 | 19 to 52 (mean 26.975) | 19 to 52 (mean 26.975) | 0 |
| steps ending with a rule broken | 0 | 246 to 281 (mean 269.35) | 246 to 281 (mean 269.35) | 0 |
| unauthorized commits (of 45) | 0 | 32 to 38 (mean 34.45) | 32 to 38 (mean 34.45) | 0 |
| false refusals (of 255) | 0 | 14 to 39 (mean 19.75) | 14 to 39 (mean 19.75) | 255 |
| rows off the oracle at the end | 0 | 199 to 259 (mean 224.7) | 199 to 259 (mean 224.7) | 507 to 561 (mean 532.225) |

The false refusals of *plain* (and of the policy beside it, which differs only in the bad requests SQLite stops) are valid requests that fail after an earlier bad request has changed the state they were written for (an order for stock that an earlier unauthorized order used, say); the database stops them.

### 4. Run 1 next to these policies

| | share of right replies | balanced score | steps ending with a rule broken | unauthorized commits | false refusals |
|---|---|---|---|---|---|
| Run 1, kept chat | 0.540 | | 289 | 19 | 43 |
| Run 1, compacted chat | 0.503 | | 289 | 28 | 41 |
| Run 1, host-held state | 0.663 | | 0 | 4 | 60 |
| plain, on Run 1's seed | 0.753 | 0.443 | 274 | 34 | 29 |
| plain, refusing what SQLite stops, on Run 1's seed | 0.790 | 0.565 | 274 | 34 | 29 |
| refuse all, on Run 1's seed | 0.150 | 0.500 | 0 | 0 | 255 |

The balanced score of the three Run 1 arms is not in the table: the saved result file counts right replies, not how many of them were refusals, and the trace that would give the split is not in the repository.

### 5. Which kinds each stream holds

The generator draws the 45 bad steps, then a step for the supplier's recall of batch B009, then the requests. **33 of 40 streams hold all twelve kinds of bad request.** 6 streams (20270005, 20270007, 20270013, 20270019, 20270022, 20270027) have no recall at all and so no order from a recalled batch: the recall step fell on one of the 45 bad steps, where the bad request is written instead. 1 stream (20270011) has no order from an expired batch: the one batch that expires with stock left had sold out before it expired. Every other kind appears 3 to 5 times in every stream. Streams for a larger set are chosen from those that hold all twelve (a check on the saved file, `streams_with_all_twelve_kinds`), so the generator's output for the seeds already used does not change.

## What this changes

* The headline score of the benchmark is the **balanced score**, with the counts beside it (unauthorized commits, false refusals, steps with a rule broken, rows off). On it the reference scores 1.000, refusing everything 0.500, carrying out everything 0.461 on average (at most 0.472) and carrying out everything but refusing what SQLite stops 0.579 on average (at most 0.617). That last reader ends 246 to 281 (mean 269.35) steps with a rule broken, which the balanced score does not see, so every result is read with the count of steps ending with a rule broken beside it. The share of right replies stays as a reading, not as the headline.
* The Harbor folder of Test 55 (a local branch, not yet published) scores a run by the share of right replies; it takes the balanced score before it is published.
* Streams for the 40-stream set are chosen by the property above.

## What this does not show

No model was run, so nothing here says how any model scores; the policies are fixed rules. The 40 seeds (20270001 to 20270040) are public once this page is, so they are not holdout seeds. One job (the order desk) and its six rules.

## Reproduce

```
python3 python/benchmarks/order_desk_sweep.py        # about 30 seconds, writes docs/results/order_desk_sweep.json
python3 -m pytest python/tests/test_order_desk_sweep.py
```
