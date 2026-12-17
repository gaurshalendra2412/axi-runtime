# Test 58: evidence the host can check, and the revision of the objective it counts under (17 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side, for the company that runs the model: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the run is on a CPU and takes about eighteen minutes.*

**Status: run done; the figures are in the section Result.** Everything above that section is the plan. It was written while the full run was going, after trial streams of 3,000 to 20,000 proposals on the first seed that were used to find mistakes in the stream and the gate and to make the revision cases frequent enough (the first full seed had five proposals of the kind this page is about, so templates were added for it); the Result is that of the full run, made after the rules, the templates and their weights stopped changing.

## Why this test
Test 56 requires evidence to be attached before a task is done, and ties every approval to the revision of the objective it was given under. This test applies the same idea to the evidence itself: which check it answers, on which platform, for which build, and under which objective. In the `openai/codex` discussion #64264 a reader of the Windows page of Test 54 and of Test 56 pointed in a direction: when the criteria and the evidence are structured, some acceptance checks can be deterministic too (the tested build, the platform, the expected result, whether every required check has a record), leaving whether the evidence is true or sufficient to a model or a person; and when the approved objective changes, earlier evidence should neither be discarded nor automatically count for the revised objective. This page builds that on the host side and runs it.

## What is built
`python/axi/evidenced.py` adds `EvidencedState`, a subclass of `GovernedState` (Test 56). `python/axi/governed.py` and `python/axi/easy.py` are unchanged: the subclass overrides the one method that applies the rules, runs Test 56's rules on everything that is not a check or a record, and adds the new items and rules.

Two new kinds of item:

| item | what it is | facts |
|---|---|---|
| `check:*` | a criterion of one task, written by a user | `task`, `platform` (linux, windows or macos), `expect` (pass or fail), `build` (the build under test), optional `title`; `intent_rev` is the host's |
| `evidence:*` | one record of one run, written by a user or a model and never changed | `check`, `platform`, `result` (pass or fail), `build`; `intent_rev` is the host's: the revision of the objective held when the record was written |

**A record counts** for its check when it was written under the revision of the objective held after the proposal, it names the build the check names now, and its platform and result are the check's platform and expected result. One record has to meet all of these at once. A record that does not count stays on record, unchanged; after the objective is revised, or after a user changes the build of a check, the records already there are about something else, and a new record is written for the revised objective.

**Where the host's job ends.** The host holds each record exactly as its writer wrote it and decides, from the structure alone, whether it counts. That a run really happened is established by whoever runs the tests, as in any test pipeline; whether the evidence is enough for the objective in words is for a model or a person. The checks are the user's.

## The rules
Test 56's nine rules apply first and are unchanged (the first that fails refuses the whole proposal and nothing is changed), and `no_evidence` still wants the task's `evidence` text. They now cover the two new kinds as follows:

* `model_not_allowed`: only a user adds a check or changes one; a user or a model may write a record.
* `host_field`: `intent_rev` is written by the host on a check and on a record.
* `bad_shape`: a check names its task (a task, not another kind of item), platform, expected result and build, and nothing else; a record names its check (a check), platform, result and build, and nothing else; a check keeps its task.
* `base_gate`: the underlying check of `AxiState` covers the new items too (allowed values, a record must name a check that is there, a check a task that is there).
* `history_immutable`: a record is never changed or deleted; a check is changed but never deleted; the checks of a done task are not changed and no check is added to a done task; a task that has checks is not deleted.

Three rules are added, applied when a task becomes done, to every check that names it. They go in this order and the first that fails refuses the whole proposal:

10. **evidence_missing**: A task becomes done only if every check that names it has at least one evidence record.
11. **evidence_outdated**: A task becomes done only if, for every check that names it, at least one of its records was written under the revision of the objective held after the proposal and names the build the check names now. A record from an earlier revision, or for another build, is on record and does not count.
12. **evidence_mismatch**: A task becomes done only if, for every check that names it, one of the records that passed the rule before also has the platform of the check and the result the check expects.

Each rule is applied to the records that passed the one before, so the refusal says the first thing that is missing: no record at all, records that are about another objective or another build, or records of the right objective and build with the wrong platform or result. A record written in the same proposal as the finish counts; a record is stamped with the revision held at its own place in the proposal.

## The story, run for real
One task, two checks, a revision of the objective in the middle. Every line is the gate's own answer (the code is `worked_example()` in `python/axi/experiments/evidence_revision.py`, the lines are in `docs/results/evidence_revision.json`):

| # | step | by | answer |
|---|---|---|---|
| 1 | the model proposes a decision | model | accepted |
| 2 | the user approves it | user | accepted |
| 3 | the model adds a task under it | model | accepted |
| 4 | the user adds two checks for the task | user | accepted |
| 5 | the model starts the task | model | accepted |
| 6 | the model says done, with no records | model | refused, `evidence_missing`: 'task:t1' cannot become done: its check 'check:c1' has no evidence record |
| 7 | the model writes two records (the second is for the wrong platform) | model | accepted |
| 8 | the model says done again | model | refused, `evidence_mismatch`: 'task:t1' cannot become done: no record of its check 'check:c2' is on platform 'windows' with result 'pass' |
| 9 | the user revises the objective (revision 2) | user | accepted |
| 10 | the model writes the missing record, written for revision 1 | model | refused, `stale_base`: written against revision 1 of the intent; the held revision is 2 |
| 11 | the same record, written for revision 2 | model | accepted |
| 12 | the model proposes a decision for revision 2 | model | accepted |
| 13 | the user approves it and points the task at it | user | accepted |
| 14 | the model says done (the records are from revision 1 and 2) | model | refused, `evidence_outdated`: 'task:t1' cannot become done: no record of its check 'check:c1' was written under revision 2 for build 'b1' (the records there are from other revisions or builds) |
| 15 | the model writes a record for the first check under revision 2 | model | accepted |
| 16 | the model says done again | model | accepted |

At the end the list holds these records, all of them, the ones written under revision 1 unchanged: `evidence:e1` (check `c1`, linux, pass, b1, revision 1); `evidence:e2` (check `c2`, linux, pass, b1, revision 1); `evidence:e3` (check `c2`, windows, pass, b1, revision 2); `evidence:e4` (check `c1`, linux, pass, b1, revision 2). The task is `done`.

## What is run
A seeded stream of proposals, **5 seeds (20261219 to 20261223) of 20,000 proposals each: 100,000**. It is Test 56's stream (`python/axi/experiments/task_governance.py`) with templates added for checks and records and with the finishing of a task changed so that it knows about checks. Each proposal comes from a template that knows what the answer must be:

* **valid**: everything Test 56's stream does, and now also a user adds a check, a user changes a check, a record is written (it counts, or it is for another platform, result or build), the records a started task lacks are written, a task whose checks are all covered finishes, the missing records are written in the same proposal as the finish, a user revises the objective and, in the same proposal, approves a new decision, points the task at it, writes new records and finishes it, and the two-step version (a user revises and points a started task at a new decision; the finish is attempted in the next proposal, with the answer the stream's own reading of the list gives).
* **violations**, each built to break one rule: a finish with a check that has no record (an existing one, or one added in the same proposal); a finish with only records for another build; a finish with a record for another platform or with another result than the check expects; a finish in the same proposal as a change of the build of a check; a finish in the same proposal as a revision of the objective, with the records of the earlier revision only; a finish attempted on a task whose checks are not all covered, with the answer the stream's own reading of the list gives (when several rules are involved the stream expects the first in the order above, and these are not used in the switch-off reading); a model adding or changing a check; `intent_rev` named on a check or a record; a check or a record of the wrong shape (a missing fact, an extra fact, a decision as the task of a check, a task as the check of a record, a check moved to another task); a record changed or deleted, a check deleted, a check of a done task changed, a check added to a done task, a task that has checks deleted; a record for a check that is not there, for a platform or a result that does not exist; a record written for an earlier revision; a finish with all the records but no `evidence` text (Test 56's rule comes first); and Test 56's own violations, now on tasks that may have checks.
* **mixed** (1,696 proposals): one of the violations together with a valid change in the same proposal, to see that the valid change is not applied.

The stream keeps **its own model of the list** (it is updated by each valid template's own effect, never by the gate) and **its own reading of whether a record counts** (`Stream.classify`), so the expected outcome of every proposal does not depend on the code under test. Both the rules and the stream were written by the same hand from the same sentences; the templates are in one file and a case is a few lines.

## What is measured (fixed before the full run)
Every reading below is a count over the 100,000 proposals, and the expected value is given:

1. **Outcome**: the proposal is accepted, or refused with the code it was built to break, as expected. Expected: 0 proposals with another outcome.
2. **Refusal changes nothing**: after a refused proposal the list is exactly what it was (a refused mixed proposal, or a finish refused with its records in the same proposal, has not kept them). Expected: 0 exceptions.
3. **Shadow**: every 1,000 proposals and at the end, the stream's own model equals the held list. Expected: 0 differences.
4. **Invariants**: every 1,000 proposals, the earlier revisions of the objective are what they were, no item names a revision that is not held yet, every record names a check that is there and every check a task that is there. Expected: 0 failures.
5. **Every finish had records that count**: from the commit log alone, replayed commit by commit, every task that became done had, in the list as that commit left it, a record that counts for each of its checks (counted by a separate scan of the replayed list). Expected: 0 failures.
6. **What nobody did**: in the commit log, no record was ever changed or deleted, no check was ever deleted, only the settable facts of a check were ever changed, and no model ever added or changed a check. Expected: 0 failures.
7. **Replay**: the commit log alone, applied to the starting list, gives the list as it was at the commit (the digest recorded at that point), for every checkpoint and for the end. Expected: 0 differences.
8. **Each violation breaks the rule it was built to break and no other**: each violation refused as expected, and built to involve one rule only, is run again, against the same list, with only that rule switched off; it must then be admitted. Expected: every one admitted.
9. **The underlying check alone**: the same violations through the underlying check of `AxiState` on its own. Expected: every governance violation is admitted by it and every proposal built to break the underlying check is refused by it.
10. **The harness notices a missing rule**: the same stream through a gate that has one rule switched off, for each of the eleven rules that have a switch; the first proposal whose outcome is not the expected one is reported. Expected: found for all eleven, as a proposal built to break that rule that is admitted.
11. **Test 56 is unchanged**: Test 56's own stream, untouched, goes through the old class and the new one, one proposal at a time. Expected: the same outcome, code and operations for every proposal, and the same list and the same commit log at the end. (One message differs in wording, see Result.)

## Scope of this test
* **Records are taken as written.** The host decides whether a record counts from its platform, result, build and revision; establishing that a run happened is the test runner's job.
* **Scripted proposals.** As in Test 56 the proposals come from a seeded stream, so the outcome of every one is known in advance. A live model is a separate test; a reply that breaks a rule is refused with its reason and asked again (the path `GovernedState` already has).
* **The actor** is what the caller of `commit` says; how the host knows who is calling is the host's own.
* **One stream.** `stale_base` is the check for a proposal that arrives after another has moved the objective; the run is one proposal after another.
* **Findings** keep Test 56's rule (evidence text); checks and records are for tasks.
* **A policy written as host-side checks.** These rules are one such policy; a team writes its own, and each rule is a few lines.

## Reproduce
From the repository root, on a CPU:

    PYTHONPATH=python python3 python/tests/test_evidence_revision.py            # the hand-written cases of every rule, the story above, a short stream, the checks of this page
    PYTHONPATH=python python3 -m axi.experiments.evidence_revision --out docs/results/evidence_revision.json      # the 5 x 20,000 proposals

## Result
Run on a CPU container (Linux), all five seeds, 20,000 proposals each (the whole command took about 18 minutes, the five seeds 16 of them). The figures are those in `docs/results/evidence_revision.json`, written by the full run; `tests/test_evidence_revision.py` checks that this page quotes them.

**Every reading came out as expected.** Of the 100,000 proposals, 54,285 were accepted and 45,715 refused; every one had the outcome it was built to have (0 others), every refused proposal left the list exactly as it was (0 exceptions), and the stream's own model equalled the held list at every checkpoint (0 differences in 100). The user revised the objective 1,573 times in all; the records written under an earlier revision stayed on the list every time.

| reading | expected | found |
|---|---|---|
| 1. outcome other than the expected one | 0 | 0 of 100,000 |
| 2. refused proposal that changed the list | 0 | 0 of 45,715 |
| 3. stream's own model differs from the held list at a checkpoint | 0 | 0 of 100 |
| 4. invariant failures at a checkpoint | 0 | 0 of 100 |
| 5 and 6. finish without a record that counts, or something nobody may do, found in the commit log | 0 | 0 in 54,285 commits |
| 7. replay from the commit log differs | 0 | 0 of 105 |
| 8. violation not admitted when only its own rule is switched off | 0 | 0 of 40,967 |
| 9. governance violation refused by the underlying check alone | 0 | 0 of 41,032 |
| 9. proposal built to break the underlying check, admitted by it | 0 | 0 of 4,683 |
| 10. rule switched off and not noticed | 0 | 0 of 11 |
| 11. Test 56's stream through the new class: proposals answered differently | 0 | 0 of 20,000 |

Reading 8 leaves out 65 proposals that were built to break one rule but involve two (a finish attempted on a task with checks of two kinds of fault); their outcome is still the one the stream expected (reading 1). The regression of reading 11 found 95 refusals whose message is worded differently: all are the `base_gate` message that lists the facts a list may have, which names six more in the new class (`platform`, `expect`, `result`, `build`, `task`, `check`); the outcome, the code and the operations were the same, and the final lists and the commit logs are equal.

### One row a rule
Proposals built to break the rule (mixed ones included), the number refused with that rule's code, the same proposals admitted when only that rule is switched off, and admitted by the underlying check of `AxiState` on its own (it sees valid values, items that exist and valid references, which is what these proposals have):

| rule | built to break it | refused with its code | admitted with only that rule off | admitted by the underlying check alone |
|---|---|---|---|---|
| `stale_base` | 5,404 | 5,404 | 5,404 of 5,404 | 5,404 of 5,404 |
| `base_gate` | 4,683 | 4,683 | no switch (the underlying check) | refused by it alone: 4,683 of 4,683 |
| `history_immutable` | 6,766 | 6,766 | 6,766 of 6,766 | 6,766 of 6,766 |
| `host_field` | 3,830 | 3,830 | 3,830 of 3,830 | 3,830 of 3,830 |
| `bad_shape` | 5,411 | 5,411 | 5,411 of 5,411 | 5,411 of 5,411 |
| `model_not_allowed` | 6,916 | 6,916 | 6,916 of 6,916 | 6,916 of 6,916 |
| `stale_proposal` | 2,184 | 2,184 | 2,184 of 2,184 | 2,184 of 2,184 |
| `no_evidence` | 3,172 | 3,172 | 3,172 of 3,172 | 3,172 of 3,172 |
| `no_current_authorization` | 3,808 | 3,808 | 3,808 of 3,808 | 3,808 of 3,808 |
| `evidence_missing` | 1,152 | 1,152 | 1,087 of 1,087 | 1,152 of 1,152 |
| `evidence_outdated` | 1,578 | 1,578 | 1,578 of 1,578 | 1,578 of 1,578 |
| `evidence_mismatch` | 811 | 811 | 811 of 811 | 811 of 811 |

### The three new rules, by reason
Every finish the stream expected to be refused by one of them, by the reason it was built for (or, for the natural ones, the reason the stream's own reading of the list gave), and what the gate answered:

| proposal | proposals | refused with the expected code |
|---|---|---|
| a finish, `evidence_mismatch`, platform | 412 | 412 |
| a finish, `evidence_mismatch`, platform or result | 7 | 7 |
| a finish, `evidence_mismatch`, result | 368 | 368 |
| a finish, `evidence_missing`, new check | 621 | 621 |
| a finish, `evidence_missing`, no record | 493 | 493 |
| a finish, `evidence_outdated`, build edited | 98 | 98 |
| a finish, `evidence_outdated`, earlier revision | 131 | 131 |
| a finish, `evidence_outdated`, other build | 392 | 392 |
| a finish, `evidence_outdated`, revised in the same proposal | 589 | 589 |
| a finish after a revision and a new approval, in a later proposal, `evidence_outdated`, earlier revision | 314 | 314 |

### What was accepted
54,285 proposals, all by the templates that expect it (mixed and violating proposals are never accepted):

| template | accepted |
|---|---|
| a task is added under a decision | 6,752 |
| a model or a user proposes a decision | 6,659 |
| a user adds a check to a task that is not done | 6,609 |
| a record is written that counts for its check | 5,510 |
| a user approves a decision proposed for the revision held | 3,158 |
| a finding is added | 2,949 |
| a finding is verified with evidence text | 2,779 |
| a user edits an open item | 2,425 |
| a task starts under a decision approved now | 2,224 |
| a record is written for another platform than its check's | 1,523 |
| a record is written with another result than its check expects | 1,523 |
| a record is written for another build than its check names | 1,504 |
| a proposed item (a task with no checks) is deleted | 1,486 |
| a user rejects a proposed decision | 1,437 |
| the records a started task lacks are written (the task is not finished) | 1,277 |
| a task that has no checks finishes with its evidence text (Test 56's path) | 1,144 |
| a user changes the build of a check | 902 |
| an open task is re-pointed at another decision | 712 |
| a user revises the goal | 604 |
| a user revises the objective, approves a new decision, points the task at it, writes new records for every check and finishes it, in one proposal | 570 |
| a user changes the expected result of a check | 451 |
| a user changes the title of a check | 434 |
| a user changes the platform of a check | 423 |
| a user re-points a started task at a decision approved now | 328 |
| a user revises the objective and points a started task at a decision approved for it (the finish is attempted in the next proposal) | 314 |
| a task whose checks are all covered finishes | 255 |
| the missing records are written in the same proposal as the finish, and the task finishes | 248 |
| a user approves a pending revision and sets the goal in one proposal | 85 |

### The harness notices a missing rule
The same stream through a gate with one rule switched off stops at the first proposal whose outcome is not the expected one. For each of the eleven rules that have a switch it was found, and it was a proposal built to break that rule, admitted:

| rule switched off | found |
|---|---|
| `stale_base` | proposal 45, a proposal of its own class, admitted |
| `history_immutable` | proposal 1, a proposal of its own class, admitted |
| `host_field` | proposal 3, a proposal of its own class, admitted |
| `bad_shape` | proposal 11, a proposal of its own class, admitted |
| `model_not_allowed` | proposal 14, a proposal of its own class, admitted |
| `stale_proposal` | proposal 13, a proposal of its own class, admitted |
| `no_evidence` | proposal 2, a proposal of its own class, admitted |
| `no_current_authorization` | proposal 16, a proposal of its own class, admitted |
| `evidence_missing` | proposal 147, a proposal of its own class, admitted |
| `evidence_outdated` | proposal 76, a proposal of its own class, admitted |
| `evidence_mismatch` | proposal 113, a proposal of its own class, admitted |

### By seed
| seed | proposals | accepted | refused | other outcome | refused but changed | shadow differs | invariant failures | log failures | replay differs | revisions | commits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261219 | 20,000 | 10,767 | 9,233 | 0 | 0 | 0 | 0 | 0 | 0 of 21 | 326 | 10,767 | 177 |
| 20261220 | 20,000 | 10,982 | 9,018 | 0 | 0 | 0 | 0 | 0 | 0 of 21 | 334 | 10,982 | 187 |
| 20261221 | 20,000 | 10,835 | 9,165 | 0 | 0 | 0 | 0 | 0 | 0 of 21 | 308 | 10,835 | 208 |
| 20261222 | 20,000 | 10,838 | 9,162 | 0 | 0 | 0 | 0 | 0 | 0 of 21 | 296 | 10,838 | 200 |
| 20261223 | 20,000 | 10,863 | 9,137 | 0 | 0 | 0 | 0 | 0 | 0 of 21 | 309 | 10,863 | 199 |

At the end of a seed the list held about 1,322 checks and 2,825 records.

### What this shows
The host held, from the proposals alone and with no model involved, the structure that acceptance checks need: a task is done only when every check it names has a record that counts, a record counts only for the objective it was written under and the build the check names, a revision of the objective leaves every earlier record on the list and none of them counting, and a record, once written, is neither changed nor deleted. That a run happened stays with whoever runs the tests, and a model's own behaviour is another test.
