# Test 53: the held list across a restart, at all 400 cut points, with a death in the middle of a write and a damaged file (7 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the test runs on a CPU in a few minutes.*

## Why this test
A company that puts the held list under a service has to restart the host: a deploy, a crash, a rolling update. The question a reader of the NVIDIA-NeMo `labs-OO-Agents` discussion (#738, "Held state next to model-managed context") asked of held state is the plain one: **after a restart from the file, is the list the same list, and is the prompt the same prompt?** The first run of this test was posted there on 6 December 2026. This page is the full account, and it records the one change the run led to: the saved file now carries its own checksum.

## What is run
The 400 real replies of Gemini 3.8 Flash saved by Test 23 (`docs/results/axi_gemini_fuzzy_seed20261122_default.json`) go through `python/axi/easy.py` exactly as `axi-demo` does, with no rules (the structural check only). After every step the host calls `AxiState.save`, which writes the list whole to `<file>.tmp` and moves it into place. The harness is `python/axi/experiments/restart_recovery.py`. For **every one of the 400 steps** it stops the host there, in two ways, and continues the job to step 400:

* **between**: the host stops cleanly between two steps and is started again from the file.
* **midwrite**: the host has applied the step in memory, dies in the middle of writing the file (half of the bytes are in the `.tmp` file, nothing is moved into place), is started again from the file, and the same message is delivered again.

That is 800 runs. Each is compared with the run that never stopped on four things: the held list equals the true list at every step; the final list is the same; the list is the same at every step; and the prompt sent at every step after the restart is the same, byte for byte (the size and sha1 of the messages). Then the saved file is damaged (cut in half, emptied, and 3,000 single-bit flips at positions and bits drawn with the fixed seed 20261207) and each damaged file is loaded. The flips are run twice: on the file as it is saved now (a checksum line, then the list as JSON), and, as the control, on the same list written the way files were written before the checksum (the JSON alone).

## Result
| reading | result |
|---|---|
| The run that never stopped | held list exact on **400 of 400** steps; **39 of 39** questions right; the whole host loop, 400 saves included, took 0.12 s |
| **between**, stopped at each of the 400 steps | 400 of 400 runs: held list true at every step, same final list, same list at every step, **same prompt at every step after the restart** |
| **midwrite**, died inside the write at each of the 400 steps | 400 of 400 runs: the same four checks; the file held the previous commit whole in 400 of 400 (the half-written file was never read), and delivering the message again gave the same list |

What a save and a load cost, from the same runs:

| | mean | largest |
|---|---|---|
| a save | 0.16 ms | 1.28 ms |
| a load | 0.11 ms | 1.38 ms |
| the file | 1,503 bytes | 2,317 bytes (smallest 134; the file after step 400 is 2,259) |

The prompt the model reads after a restart is the prompt it would have read without one, so what it costs is what a step costs: 1,177 prompt tokens on average, from the saved counts of the real calls.

A damaged file, 3,000 single-bit flips each:

| the file | cut in half | emptied | one bit flipped, 3,000 times |
|---|---|---|---|
| with its checksum line (as saved now, 2,259 bytes) | refused | refused | **3,000 refused**, 0 loaded |
| the JSON alone (as saved before the checksum, 2,194 bytes) | refused | refused | 1,421 refused, 84 loaded as the same list, **1,495 loaded as a different list** |

## What changed because of this run
The first run showed that a file in the old form, with one bit changed, could still be valid JSON and load as another list: 1,495 of the 3,000 flips did. The host's own save could not tell. `AxiState.save` now writes one line, the SHA-256 of the list, before the list, and `AxiState.load` refuses a file that does not match its line (`SavedStateError`, nothing is guessed). A file written before the change loads as it always did and gets its checksum line at its next save. The 3,000 flips were repeated on the new form: all 3,000 are refused. The change is in the one-file host loop (`axi/easy.py`) and touches nothing else; `tests/test_easy.py` and `tests/test_axi_easy_demo.py` pass unchanged.

## What this does not show
* **A live model.** The model is not called: its replies are the saved ones. After a restart with a live model the message delivered again may get a different reply; the gate admits or refuses whatever it is, and the list stays one the rules allow.
* **A power cut or a disk fault.** The host is stopped inside the process. The file is written whole and moved into place; this test does not ask the disk to have flushed it.
* **Any other job.** The stream is the 400-turn job of Test 23, with a list of up to 27 items.

## Reproduce
From the repository root, on a CPU:

    PYTHONPATH=python python3 python/tests/test_restart_recovery.py        # the checks of this page; the restart run on every 20th cut point, in about 10 seconds
    PYTHONPATH=python python3 -m axi.experiments.restart_recovery --out docs/results/restart_recovery.json       # all 400 cut points in both modes, about 2 minutes

The figures above are the ones in `docs/results/restart_recovery.json`; the test checks that the page quotes them.
