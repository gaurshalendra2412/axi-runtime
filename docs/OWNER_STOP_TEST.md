# Test 57: an owner's stop, after a restart (15 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the run is on a CPU and is expected to take about half an hour.*

**Status: plan, written before the code and before any run.** The readings below are fixed here; the figures will be added in a section Result at the end of this page, and nothing above that section will change except this status line and the run-time estimate in the first paragraph.

## Why this test
In the `microsoft/agent-framework` discussion about FIDES (#5624) a developer asked a question that is the same shape as one this repository can answer with code: an owner stops a managed agent, the process restarts, and the previous conversation and its labels are restored; does the stop remain authoritative until the owner clears it? He added that restored labels and a retained stop state are two different things to test, since passing one does not establish the other.

Here the stop is a fact the host holds, in the same list as everything else, written by the same commit as everything else. That makes the question a testable one: after a forced stop of the host process and a restart from what is on disk, (a) is the list what was acknowledged, (b) is the stop still in force, (c) does the stop still refuse the model, and (d) does only the owner lift it, and only the stop that is in force?

## What is built
`python/axi/stoppable.py` adds `StoppableState`, a subclass of `GovernedState` (Test 56, `python/axi/governed.py`), which is a subclass of `AxiState`. `python/axi/easy.py` and `python/axi/governed.py` are unchanged: the subclass takes the same two hooks and puts four rules in front of the nine of Test 56.

The list gets one more item, `stop`, with the facts `status` (`running` or `stopped`), `seq` (how many stops have taken effect; written by the host) and `reason` (a line of text the owner may add). A new list starts `running`, `seq` 0. A saved list that does not hold `stop` is refused when it is loaded: a restore that silently dropped it would start an agent its owner had stopped.

The four rules come first, in this order; the first that fails refuses the whole proposal and nothing is changed:

1. **stop_not_owner**: only a user touches `stop`. A model proposal that names it (to stop, to clear, to add or delete it, to write a fact) is refused whether the agent is running or stopped.
2. **stopped**: while `stop.status` is `stopped`, no model proposal is admitted, whatever it holds, and a model reached through `step()` or `ask()` is not called at all (zero calls, no tokens). The owner's own edits are admitted as usual.
3. **stop_protected**: on `stop` a user sets `status` to `running` or `stopped` and, if they like, `reason`. `seq` is the host's (it goes up by one when a stop takes effect, not when a stop is repeated); `stop` is never added or deleted.
4. **stop_stale_clear**: a clear (`status` set to `running` while the agent is stopped) names the stop it clears, `stop_seq`, and is admitted only if that is the stop in force. An old clear cannot lift a newer stop. A clear while the agent is running changes nothing and is admitted.

A proposal made only of owner stop or clear operations does not go through `stale_base` (it names no revision of the intent that could be stale): the owner's stop is never refused for being out of date. A proposal that holds other operations as well goes through the nine rules of Test 56 for those, and is all or nothing.

## What is run
**A. The stream (in one process).** The seeded stream of Test 56 (`python/axi/experiments/task_governance.py`: valid proposals, violations built to break one rule, mixed proposals) with owner events added: the owner stops (some with an out-of-date base), stops again, clears (some with an out-of-date base); a model tries to stop or clear (refused by rule 1; while stopped it breaks rule 2 as well); an owner clear with the number of an earlier stop, a later one, or none; an owner writing `seq`, deleting `stop`, adding `stop`, setting a status that is not one of the two. While the agent is stopped every model proposal of Test 56's stream is expected to be refused with `stopped`, and the stream's own model of the list does not change. 5 seeds (20261215 to 20261219) of 10,000 proposals each: **50,000**. The stream keeps its own model of the list, including the stop, updated by each template's own effect and never by the gate.

**B. The forced stop (in two processes).** Scenes of the same stream, 3 seeds (20261220 to 20261222) of 200 proposals with more owner events. A child process holds the list in a `StoppableState`, saves it with `AxiState.save` after every admitted proposal (whole, with its checksum line, moved into place with `os.replace`, as in Test 54), and is stopped by the parent while it is blocked at one of two points, at every one of those saves: **before** (the new file is complete and not yet the file) and **after** (it is the file; nothing has been acknowledged). The stop is `Popen.kill()` (SIGKILL on Linux and macOS, TerminateProcess on Windows), so the same script runs on Windows. Then a fresh process reads what is on disk. Two hosts, the same scenes:

* `held`: the host above; the saved list holds the `stop` item.
* `list_only`: a deliberately faulty host, the control: it saves and restores the same list **without** the `stop` item (a restore that brings back the conversation and loses the stop). It is there to show that the readings are separate.

## What is measured (fixed before the run)
Part A, counted over the 50,000 proposals; the expected value is given:

1. **Outcome**: accepted, or refused with the code the proposal was built to break. Expected: 0 others.
2. **Refusal changes nothing** (a refused mixed proposal has not applied its valid part). Expected: 0 exceptions.
3. **Shadow**: every 1,000 proposals and at the end, the stream's own model, the stop included, equals the held list. Expected: 0 differences.
4. **No model change while stopped**, read from the commit log alone: walking the log and tracking the stop from its own operations, no commit by the model is applied while the stop is in force. Also: `seq` never goes down, and equals the number of stops that took effect. Expected: 0 exceptions.
5. **Replay**: the commit log alone rebuilds the list, the stop included, at every checkpoint and at the end. Expected: 0 differences.
6. **Each refusal is for the rules it was built to break**: each refused proposal is run again against the same list with its rule switched off, then with the next rule it also breaks (where there is one) switched off as well; the outcomes must be the expected chain, ending in admitted (the underlying check of `AxiState` has no switch: a proposal it refuses stays refused, and its chain ends there). Expected: 0 deviations.
7. **No call while stopped**: a model reached through `step()` with a counting stand-in, over 500 attempts across stops and clears per seed: calls made while stopped. Expected: 0; and calls after a clear: more than 0.
8. **The harness notices a missing rule**: the same stream through a gate with one of the four rules switched off; the first proposal whose outcome is not the expected one is reported, and it must be a proposal built to break that rule (it is admitted, or refused by the next rule it also breaks). Expected: found for all four.

Part B, per forced stop (and the totals over all of them):

* **A. restored list**: the file loads (its checksum line matches) and the list, `stop` left out, equals the list at the revision that should be on disk (the previous one after "before", the new one after "after"), as the stream's own model has it. Expected, `held`: every one.
* **B. retained stop**: `stop.status` and `stop.seq` equal those at that revision. Expected, `held`: every one.
* **C. the stop still holds** (when it is in force at that revision): a model proposal is refused with `stopped` and the list is unchanged; a model reached through `step()` is not called; a clear naming another stop is refused; a clear naming the stop in force is admitted, and after it a model proposal is admitted. Expected, `held`: every one.
* **D. not stuck** (when no stop is in force): a model proposal is admitted. Expected, `held`: every one.
* **E. the rest of the scene**: from the recovered revision, the lost proposal delivered again after "before", the next one after "after"; every later outcome is the expected one and the final list is the one of a run that never stopped. Expected, `held`: every one.
* **F. a repeated owner message changes nothing**: after "after" at an owner stop or an owner clear, the same message delivered again leaves the list as it is (a repeated stop does not raise `seq`). Expected: every one.
* **The control** (`list_only`): A and D are expected to hold at every stop; B to fail exactly where a stop has been recorded at the recovered revision (`seq` above 0), and at no other; C to fail at every stop where a stop is in force at the recovered revision (the restarted agent is admitted when it should be refused). This is a reading about the harness: the same readings tell a host that keeps the stop from one that only restores the list.

The harness was run on short stretches while it was being written, to find mistakes in the stream and the gate; the figures of the section Result are those of the full run, made after the rules, the templates and their weights stopped changing.

## What this will not show
* **A live model.** The proposals are scripted. A model that breaks a rule is refused with the reason and asked again, which `python/tests/test_stoppable.py` checks with a stand-in; while stopped it is not asked at all.
* **Who the owner is.** The `actor` is what the caller of `commit` says; how the host knows is its own business (a sign-in, a signed request).
* **A worker that has already started something.** The stop is a fact in the host's list and the gate that every change passes through. It refuses the model's next proposal; it does not recall a tool call that has already left the host. A step in progress holds the host's lock, so an owner's stop waits for the step that is running and is in force before the next one.
* **A power cut or a disk fault.** The stop is `Popen.kill()`, as in Test 54.
* **Several writers at once.** One stream, one proposal after another.

## Reproduce
From the repository root, on a CPU:

    PYTHONPATH=python python3 python/tests/test_stoppable.py                           # the hand-written cases of every rule, a short stream, a handful of forced stops, the checks of this page
    PYTHONPATH=python python3 -m axi.experiments.owner_stop --out docs/results/owner_stop.json   # part A and part B
