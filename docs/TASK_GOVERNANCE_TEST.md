# Test 56: who proposed a change, which revision of the intent it was written for, and what evidence backs it (14 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the run is on a CPU and takes about eight minutes.*

**Status: run done; the figures are in the section Result.** Everything above that section is the plan, which was committed before the full run; since then only this line, the word "plan" in the title and the run-time estimate in the first paragraph (the plan said about two minutes, the run took about eight) have changed.

## Why this test
In the `openai/codex` discussion #64264 a reader who had read this repository asked whether the host's check can tell apart verified and unverified, proposed and user-approved, historical and current authorization, progress and evidence, and a proposal written against an outdated version of the intent; and whether user edits and model proposals can share one transactional mechanism while keeping different authorization. This page answers with code that can be run and rerun: a small task list under a stated objective, with those distinctions held by the host as checks, the same commit for a user and for a model.

## What is built
`python/axi/governed.py` adds `GovernedState`, a subclass of `AxiState`. `python/axi/easy.py` is unchanged: the subclass overrides two of its internal hooks (the check and the apply) and keeps everything else (the loop, the strict reply, the re-ask with the reason, save and load).

Every change is a **proposal**: who made it (`user` or `model`), the revision of the intent it was written against, and the operations. A user's edit and a model's proposal go through the same call, `commit(actor, ops, intent_rev)`; a model reached through `step()` is the actor `model`. The host takes the actor from whoever calls `commit`; identifying the user is the host's own business.

The list holds:

| item | what it is | facts |
|---|---|---|
| `intent` | the current objective | `goal`; `revision` and `status` are the host's |
| `intent@1`, `intent@2`, ... | the earlier revisions, written by the host when a user revises the goal | the old goal, its revision, `status=superseded`, `superseded_by` |
| `task:*` | work | `title`, `decision` (the decision it rests on), `evidence`; status open, in_progress, done |
| `decision:*` | a proposed course | `text`, `kind` (`work` or `intent_revision`); status proposed, approved, rejected |
| `finding:*` | something observed | `text`, `evidence`; status unverified, verified |

The host stamps `intent_rev` on every item (the revision it was proposed against) and `approved_rev` on a decision when it is approved. A decision of kind `intent_revision` is a **pending revision**: a model may propose it, and it changes nothing until a user approves it and sets the goal (one proposal can do both).

## The rules
The first rule that fails refuses the whole proposal, and nothing is changed. In this order:

1. **stale_base**: the proposal says which revision of the intent it was written for; if the held revision has moved on, it is refused.
2. **base_gate**: the underlying check of `AxiState` (allowed values, the item must be there to be changed and must not be there to be added, a reference must name an item that is there).
3. **history_immutable**: the earlier revisions of the intent are written by the host and nobody changes or deletes them; nobody deletes the intent. A done task, a verified finding and an approved or rejected decision are records: nobody changes or deletes them (a user may revoke an approval by setting it to rejected).
4. **host_field**: `revision`, `intent_rev`, `approved_rev` and `superseded_by` are written by the host; a proposal that names one is refused.
5. **bad_shape**: each kind of item has its own facts and its own statuses.
6. **model_not_allowed**: only a user may change the goal of the intent, set a decision to approved or rejected, add a decision that is not proposed, or change the decision a task rests on once the task has started.
7. **stale_proposal**: a decision is approved only if it was proposed against the revision of the intent that is held now.
8. **no_evidence**: a task becomes done and a finding becomes verified only with evidence attached.
9. **no_current_authorization**: a task moves to in_progress or done only if the decision it rests on is approved and was approved at the revision held after the proposal. An approval given under an earlier revision stays on record and no longer authorizes.

(Rules 3 to 7 are applied operation by operation, 8 and 9 on what the proposal leaves behind. The code is `python/axi/governed.py`; the nine sentences are `RULES` in it.)

## What is run
A seeded stream of proposals, **5 seeds (20261214 to 20261218) of 20,000 proposals each: 100,000**. Each proposal comes from a template that knows what the answer must be:

* **valid** (about 60 percent): a model or a user proposes a decision or a task or a finding; a user approves or rejects a decision; a task starts under a decision that is approved now and finishes with evidence (in either order of the two operations); a finding is verified with evidence; a user edits an open task; a user revises the intent (about one proposal in 80) or approves a pending revision and sets the goal in one proposal; a user re-points a started task at a decision that is approved now; a proposed item is deleted (a deleted decision takes the references to it with it).
* **violations** (about 40 percent), each built to break one rule: a proposal written for an earlier (or a later) revision; the approval of a decision proposed under an earlier revision; a model approving or rejecting a decision, changing the goal, adding a decision that is already approved, or re-pointing a started task; a host-written fact named in a proposal; a status or a fact the kind of item does not have; a task done or a finding verified with no evidence; a change to an earlier revision of the intent, to a done task, a verified finding or an approved decision, or a deletion of one; a task started, or finished with its evidence in hand, under a decision that is proposed, rejected, or approved under an earlier revision; and things only the underlying check refuses (a status that does not exist, an item that is not there, an item added twice, a reference to an item that is not there, blank evidence, an unknown fact, an unknown operation).
* **mixed** (about 3 percent): one of the violations together with a valid change in the same proposal, to see that the valid change is not applied.

The stream keeps **its own model of the list** (it is updated by each valid template's own effect, never by the gate), so the expected outcome of every proposal does not depend on the code under test. Both the rules and the stream were written by the same hand from the same nine sentences; the templates are in one file (`python/axi/experiments/task_governance.py`) and a case is a few lines.

## What is measured (fixed before the run)
Every reading below is a count over the 100,000 proposals, and the expected value is given:

1. **Outcome**: the proposal is accepted, or refused with the code it was built to break, as expected. Expected: 0 proposals with another outcome.
2. **Refusal changes nothing**: after a refused proposal the list is exactly what it was (a refused mixed proposal has not applied its valid part). Expected: 0 exceptions.
3. **Shadow**: every 1,000 proposals and at the end, the stream's own model equals the held list. Expected: 0 differences.
4. **Earlier revisions**: `intent@1` to `intent@(r-1)` are present and equal to what was written when the revision was made, and the goals are in the order the user set them. Expected: 0 failures.
5. **Evidence and revisions**: every done task and verified finding has evidence; no item names a revision that is not held yet; every approved decision has the revision it was approved at; every task's decision exists. Expected: 0 failures.
6. **Replay**: the commit log alone, applied to the starting list, gives the list as it was at the commit (the digest recorded at that point), for every checkpoint and for the end. Expected: 0 differences.
7. **Each violation breaks the rule it was built to break and no other**: each violation refused as expected is run again, against the same list, with only that rule switched off; it must then be admitted. Expected: every one admitted (the rule of the underlying check has no switch; its proposals are the ones in reading 8).
8. **The underlying check alone**: the same violations through the underlying check of `AxiState` on its own (values, items, references). Expected: every governance violation is admitted by it (its values are all valid, which is what the new rules are for) and every proposal built to break the underlying check is refused by it.
9. **The harness notices a missing rule**: the same stream through a gate that has one rule switched off, for each of the eight rules that have a switch; the first proposal whose outcome is not the expected one is reported. Expected: found for all eight, as a proposal built to break that rule that is admitted.

The harness was run on the first 5,000 proposals of the first seed while it was being written, to find mistakes in the stream and the gate; the figures of the section "Result" are those of the full run, made after the rules, the templates and their weights stopped changing.

## What this will not show
* **A live model.** The proposals are scripted. Whether a given model proposes within these rules is another test; a reply that breaks one is refused with its reason and asked again, which `tests/test_governance.py` checks with a stand-in model.
* **Who the user is.** The `actor` is what the caller of `commit` says; the host decides how it knows.
* **Several writers at once.** `stale_base` is the check for a proposal that arrives after another has moved the intent; the run is one stream, one proposal after another.
* **Other policies.** These nine rules are one example of a policy written as host-side checks; a team's own would differ, and each is a few lines.

## Reproduce
From the repository root, on a CPU:

    PYTHONPATH=python python3 python/tests/test_governance.py                  # the hand-written cases of every rule, a short stream, the checks of this page
    PYTHONPATH=python python3 -m axi.experiments.task_governance --out docs/results/task_governance.json      # the 5 x 20,000 proposals

## Result
Run on a CPU container (Linux), all five seeds, 20,000 proposals each. The figures are those in `docs/results/task_governance.json`, written by the full run; `tests/test_governance.py` checks that this page quotes them.

**Every reading came out as expected.** Of the 100,000 proposals, 54,707 were accepted and 45,293 refused; every one had the outcome it was built to have (0 others), every refused proposal left the list exactly as it was (0 exceptions, among them 3,487 mixed proposals whose valid part was not applied), and the stream's own model equalled the held list at every checkpoint (0 differences in 100). The user revised the intent 1,094 times; at every checkpoint the earlier revisions were what had been written, in the order they were set, with no gaps. Every done task and verified finding had evidence, no item named a revision that was not held, and the commit log alone rebuilt the list at every checkpoint and at the end (0 differences in 105 replays).

| reading | expected | found |
|---|---|---|
| 1. outcome other than the expected one | 0 | 0 of 100,000 |
| 2. refused proposal that changed the list | 0 | 0 of 45,293 |
| 3. stream's own model differs from the held list at a checkpoint | 0 | 0 of 100 |
| 4 and 5. earlier revisions, evidence, revisions, references: failures at a checkpoint | 0 | 0 of 100 |
| 6. replay from the commit log differs | 0 | 0 of 105 |
| 7. violation not admitted when only its own rule is switched off | 0 | 0 of 41,606 |
| 8. governance violation refused by the underlying check alone | 0 | 0 of 41,606 |
| 8. proposal built to break the underlying check, admitted by it | 0 | 0 of 3,687 |
| 9. rule switched off and not noticed | 0 | 0 of 8 |

### One row a rule
Proposals built to break the rule (mixed ones included), the number refused with that rule's code, the same proposals admitted when only that rule is switched off, and admitted by the underlying check of `AxiState` on its own (it sees valid values, items that exist and valid references, which is what these proposals have):

| rule | built to break it | refused with its code | admitted with only that rule off | admitted by the underlying check alone |
|---|---|---|---|---|
| `stale_base` | 6,047 | 6,047 | 6,047 of 6,047 | 6,047 of 6,047 |
| `base_gate` | 3,687 | 3,687 | no switch (the underlying check) | refused by it alone: 3,687 of 3,687 |
| `history_immutable` | 6,173 | 6,173 | 6,173 of 6,173 | 6,173 of 6,173 |
| `host_field` | 3,679 | 3,679 | 3,679 of 3,679 | 3,679 of 3,679 |
| `bad_shape` | 3,610 | 3,610 | 3,610 of 3,610 | 3,610 of 3,610 |
| `model_not_allowed` | 7,319 | 7,319 | 7,319 of 7,319 | 7,319 of 7,319 |
| `stale_proposal` | 3,714 | 3,714 | 3,714 of 3,714 | 3,714 of 3,714 |
| `no_evidence` | 4,941 | 4,941 | 4,941 of 4,941 | 4,941 of 4,941 |
| `no_current_authorization` | 6,123 | 6,123 | 6,123 of 6,123 | 6,123 of 6,123 |

### What was accepted
54,707 proposals, all by the templates that expect it:

| template | accepted |
|---|---|
| a model or a user proposes a decision | 10,152 |
| a task is added under a decision | 10,057 |
| a user approves a decision proposed for the revision held | 5,721 |
| a user rejects a proposed decision | 2,297 |
| a task starts under a decision approved now | 3,839 |
| a task finishes with its evidence | 3,777 |
| a finding is added | 4,521 |
| a finding is verified with evidence | 4,311 |
| a user revises the goal | 918 |
| a user approves a pending revision and sets the goal in one proposal | 176 |
| a user edits an open item | 4,129 |
| a user re-points a started task at a decision approved now | 1,443 |
| a proposed item is deleted | 2,248 |
| an open task is re-pointed at another decision | 1,118 |

### The harness notices a missing rule
The same stream through a gate with one rule switched off stops at the first proposal whose outcome is not the expected one. For each of the eight rules that have a switch it was found, and it was a proposal built to break that rule, admitted:

| rule switched off | found |
|---|---|
| `stale_base` | proposal 149, a proposal of its own class, admitted |
| `history_immutable` | proposal 1, a proposal of its own class, admitted |
| `host_field` | proposal 7, a proposal of its own class, admitted |
| `bad_shape` | proposal 3, a proposal of its own class, admitted |
| `model_not_allowed` | proposal 12, a proposal of its own class, admitted |
| `stale_proposal` | proposal 144, a proposal of its own class, admitted |
| `no_evidence` | proposal 28, a proposal of its own class, admitted |
| `no_current_authorization` | proposal 146, a proposal of its own class, admitted |

### By seed
| seed | proposals | accepted | refused | other outcome | refused but changed | shadow differs | invariant failures | replay differs | revisions | commits | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261214 | 20,000 | 11,041 | 8,959 | 0 | 0 | 0 | 0 | 0 of 21 | 246 | 11,041 | 99 |
| 20261215 | 20,000 | 10,996 | 9,004 | 0 | 0 | 0 | 0 | 0 of 21 | 211 | 10,996 | 103 |
| 20261216 | 20,000 | 10,955 | 9,045 | 0 | 0 | 0 | 0 | 0 of 21 | 225 | 10,955 | 104 |
| 20261217 | 20,000 | 10,798 | 9,202 | 0 | 0 | 0 | 0 | 0 of 21 | 197 | 10,798 | 98 |
| 20261218 | 20,000 | 10,917 | 9,083 | 0 | 0 | 0 | 0 | 0 of 21 | 215 | 10,917 | 91 |

## Reading
The reader's questions, and where the answer is held:

| question | held as |
|---|---|
| user edits and model proposals through one mechanism, with different authority | one `commit(actor, ops, intent_rev)`; `model_not_allowed` and the host's stamps tell the two apart |
| verified or unverified | a finding's status; `no_evidence` |
| proposed or user-approved | a decision's status; only a user sets approved or rejected; `stale_proposal` |
| historical or current authorization | `approved_rev` on the decision, compared with the revision held; `no_current_authorization` (the old approval stays on record) |
| progress or evidence | a task is done only with evidence; `no_evidence` |
| a proposal against an outdated intent | `stale_base` for the proposal; `stale_proposal` for a decision already waiting; the earlier revisions kept as `intent@N` |
| what was held at an earlier commit | the commit log: replaying the first k commits gives the list at commit k |

All of it is held by the host, as checks of the same kind as the gate's existing ones; the model is unchanged and sees the same short prompt with the exact list, and a reply that breaks a rule is refused with the reason and asked again (checked with a stand-in model in the tests, not with a live one).

The run took about eight minutes (the plan said about two; the run was measured at about 100 seconds a seed). The share of violations in the stream came out at 45.3 percent against the plan's "about 40": the stream draws again when a template has nothing to act on, which shifts the mix toward the templates that always can.
