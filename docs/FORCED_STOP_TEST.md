# Test 54: a forced stop immediately before and immediately after the commit, the host's file against a plain indexed SQLite journal (7 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the test runs on a CPU in about five minutes.*

## Why this test
Test 53 (`RESTART_TEST.md`) stopped the host inside its own process. In the NVIDIA-NeMo `labs-OO-Agents` discussion (#738) a reader, RMANOV, whose team had killed a separate SQLite writer immediately before and immediately after COMMIT on two synthetic journals, asked for the same on our stream: **a forced stop immediately before and after the commit, with the same inputs and a plain indexed SQLite journal as the baseline.** This page does that, with a real process kill.

## What is run
The 400 saved real replies of Gemini 3.8 Flash (Test 23, `docs/results/axi_gemini_fuzzy_seed20261122_default.json`) go through `python/axi/easy.py` as in Test 53. The harness is `python/axi/experiments/forced_stop.py`. At **each of the 400 steps** the host runs in its own process and the parent kills it with `SIGKILL` while it is blocked at one of two points:

* **before**: the step has been applied and the new revision is written in full, and the process is stopped immediately before the commit (for the file, before `os.replace` moves the new file into place; for the journal, after the INSERT and immediately before `COMMIT`). Nothing has been acknowledged.
* **after**: the process is stopped immediately after the commit returned (`os.replace` returned; `COMMIT` returned), before the write could be acknowledged.

Then a fresh process (a new Python) reads what is on disk, and the page checks: the revision it recovered (the previous one after "before", the new one after "after"); the held list against the true list at every step to step 400, once the message that was never acknowledged is delivered again; the final list; and the prompt sent at every step against the prompt of the run that never stopped. After a kill "after" it also goes on without delivering the message again (the host learned that the write was committed).

Two hosts take the same inputs. **The file**: `AxiState.save` after every step (the list, whole, with its checksum line). **The baseline**: a plain indexed SQLite journal, `journal(step INTEGER PRIMARY KEY, kind, message, reply)` with an index on `(kind, step)`, WAL and `synchronous=FULL` (the settings the reader used), one row committed per step. The journal holds every message and reply; the list is rebuilt after a restart by replaying the messages through the same host loop (a question never changes the list, so questions are not replayed).

That is 1,600 kills (400 steps, two points, two hosts). Controls: 21 runs a host (every 20th step and the last) that are not killed and return their acknowledgement.

## Result
Each cell is the number of the 400 kills (21 controls) in which the reading held.

| reading | file, before | file, after | journal, before | journal, after |
|---|---|---|---|---|
| process killed by SIGKILL | 400 | 400 | 400 | 400 |
| fresh process recovered the expected revision (previous after "before", new after "after") | 400 | 400 | 400 | 400 |
| held list true at every step to step 400 once the message is delivered again | 400 | 400 | 400 | 400 |
| final list the same as the run that never stopped | 400 | 400 | 400 | 400 |
| prompt at every step after the restart the same as the uninterrupted run's | 400 | 400 | 400 | 400 |
| host goes on without delivering the message again: list true, prompts the same, final list the same | not asked | 400 | not asked | 400 |

The controls (not killed, acknowledged) recovered the new revision in 21 of 21 for each host, with the held list true and the prompts the same to the end.

Two things the table does not say on its face. At 359 of the 400 steps the step changed the list; at the other 41 (questions, and changes the gate refused) the previous and the new revision are the same list, so there the recovered revision cannot tell the two points apart. And after a kill "after", the message delivered again meets a list that already holds its change, so the prompt of that one step differs from the uninterrupted run's in 359 of 400 (it is the same in the 41 unchanged steps), by design; the list after it, the list at every later step and every later prompt are the same. After a kill "before" the file on disk was the previous one in 400 of 400 while the complete new file sat unread beside it as `held.json.tmp`.

What recovery and a write cost, from the same runs (a CPU container, Linux; the disk here makes an fsync cheap, so read the write times as this machine's, not as a real disk's):

| | file | journal |
|---|---|---|
| recovery after a kill, median over the 400 kills at each point (before / after) | 0.17 ms / 0.17 ms | 10.2 ms / 10.2 ms |
| the same, last 20 steps (journal of 380 to 400 rows) | 0.23 ms / 0.19 ms | 21.4 ms / 18.9 ms |
| the slowest recovery | 3.0 ms | 39.8 ms |
| a write, mean over the 400 steps (largest) | 0.22 ms (2.61 ms) | 0.29 ms with `synchronous=FULL` (2.32 ms); 0.016 ms with `synchronous=OFF` (0.14 ms) |
| on disk after step 400 | 2,259 bytes | 86,016 bytes (3,452,592 bytes of WAL before the checkpoint) |

What the recovery columns measure: for the file, `AxiState.load`; for the journal, opening the database after the kill (SQLite's own WAL recovery), reading the rows and replaying the messages through the host loop. Not-killed controls close the journal cleanly first, and their journal recovery is 5.2 ms at the median.

## Reading
Both hosts recover the right revision at both points in all 1,600 kills, and from either one the held list, the final list and every later prompt are those of the run that never stopped. The file's recovery stays at the size of the list: 0.17 ms at the median over the job and 0.19 to 0.23 ms in its last 20 steps, and the file after step 400 is 2,259 bytes. The journal's recovery is a replay and follows the number of steps: 10.2 ms at the median over the job and 21.4 ms in its last 20 steps. This test measured the journal to 400 rows only. The two keep different things: the file keeps the list, the journal keeps every message and reply. This test asks both for the list and the prompt; it does not ask either where a fact came from, which is what the journal's rows are for.

## What this does not show
* **A power cut or a disk fault.** A killed process leaves the operating system's cache intact. `AxiState.save` does not call fsync; the journal at `synchronous=FULL` does. The write times above are this container's.
* **Windows.** This ran on Linux with `SIGKILL`; RMANOV's runs were on Windows. The same test with a stop that Windows has too, the exact steps to run it there and one reader's Windows 11 run of them (1,600 of 1,600) are in [FORCED_STOP_WINDOWS.md](FORCED_STOP_WINDOWS.md).
* **A live model.** The model is not called: its replies are the saved ones. After a restart with a live model the message delivered again may get a different reply; the gate admits or refuses whatever it is.
* **Their journals.** The job is our 400-turn stream (a list of up to 27 items; at most 400 journal rows), not their 7,000- and 15,000-event journals, and the two sets of timings are not set against each other.

## Reproduce
From the repository root, on a CPU, on Linux:

    PYTHONPATH=python python3 python/tests/test_forced_stop.py        # the checks of this page on every 100th step, about 20 seconds
    PYTHONPATH=python python3 -m axi.experiments.forced_stop --out docs/results/forced_stop.json       # all 400 steps, both points, both hosts, about 5 minutes

The figures above are the ones in `docs/results/forced_stop.json`; the test checks that the page quotes them.
