# Test 54 on Windows: how to run it, and what to send back (14 Dec 2026)

*The architecture is Rajnish Choubey's; the code and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host side: the host holds the state, the model is unchanged, and every claim here is about the state the host holds. No model is called, no GPU and no key are used: the test runs on a CPU.*

## What this is
[Test 54](FORCED_STOP_TEST.md) stops the host process, with `SIGKILL`, immediately before and immediately after the commit, at each of 400 steps, for the host's file and for a plain indexed SQLite journal: 1,600 stops on Linux, the right revision recovered in all 1,600. Windows has no `SIGKILL`, and the Test 54 script is written with it, so it does not run there as it stands. This page is the same test with a stop that Windows has too, and the steps to run it. One reader's run of these steps on Windows 11 is recorded below.

The new file is `python/axi/experiments/forced_stop_portable.py`. It runs the **same child and the same reader** as Test 54 (it calls `forced_stop.child` and `forced_stop.reader`, unchanged) and changes only this:

| | Test 54 | this page |
|---|---|---|
| how the parent stops the child | `os.kill(pid, SIGKILL)` | `Popen.kill()`: `SIGKILL` on Linux and macOS (exit code -9), `TerminateProcess` on Windows (exit code 1) |
| what counts as stopped | the exit code is -9 | the child said `READY`, was still running, was stopped, and left the exit code that stop gives on this system |
| `import resource` (a Unix-only module, imported by `endurance.py` for a memory reading this test never takes) | needed | if it cannot be imported, an empty stand-in is put in its place |
| the temporary folder at the end | removed, an error raises | removed, errors ignored (a virus scanner holding a file for a moment cannot throw the result away) |

Both the file and the journal are asked what Test 54 asks: the revision recovered by a fresh process (the previous one after a stop before the commit, the new one after a stop after it), the held list at every step to step 400 once the message that was never acknowledged is delivered again, the final list, and the prompt at every step after the restart, each against the run that never stopped.

## Run it
You need Windows 10 or 11 and Python 3.10 or later (`py --version` shows it; python.org has the installer). Nothing else: no GPU, no model, no key, no packages to install. Open PowerShell (or Command Prompt) and, in a folder of your choice:

    git clone https://github.com/gaurshalendra2412/axi-runtime
    cd axi-runtime

(Without git: on the repository page choose Code, then Download ZIP, unzip it, and open PowerShell in the folder that holds `python`, `docs` and `README.md`.)

Tell Python where the code is. In PowerShell:

    $env:PYTHONPATH = "python"

(In Command Prompt: `set PYTHONPATH=python`.)

**A quick look**, every 20th step, 84 stops, a minute or two:

    py -m axi.experiments.forced_stop_portable --every 20

The first line it prints names your system and `the child is stopped by TerminateProcess`. The last line should be `ALL 84 STOPS OK`.

**The whole test**, every one of the 400 steps, both points, both hosts, 1,600 stops (about 5 minutes on the Linux machine used here; each stop starts two Python processes, so expect longer on Windows, perhaps 15 to 40 minutes):

    py -m axi.experiments.forced_stop_portable --out forced_stop_windows.json

The last line should be `ALL 1,600 STOPS OK`, above it a table like the one below, and `forced_stop_windows.json` is written to the folder.

## What to send back
The table and the last line, and `forced_stop_windows.json` (it records your Windows and Python versions, the SQLite version, and how the child was stopped). If any line says something else, send that as it is: the lines above the table show what happened.

## If something goes wrong
* A cell lower than 400, or `errors:` above 0, or `the child did not reach its stop point`: the lines printed above the table (a Python traceback from the child) say why. A file that another program holds open (a virus scanner, a search indexer, a synced folder) can make `os.replace` or SQLite wait or fail. Run the test in a folder that is not synced, or point it at one: `mkdir C:\axi_tmp`, then `$env:RESTART_TMP = "C:\axi_tmp"` before the command.
* `ModuleNotFoundError`: the folder is wrong (run the command in the folder that holds `python`) or `PYTHONPATH` is not set in this window.
* `py` is not found: use `python` in its place.

## A Windows run by a reader (15 Dec 2026)
A GitHub user, forgottenlab, ran the steps on this page on Windows and posted the result in the [`openai/codex` discussion #64264](https://github.com/openai/codex/discussions/64264). These are the figures in that post; the code was run as it stands in this repository, and the post reports no change to it.

| | |
|---|---|
| repository revision | `1cd19f36c7d04f9323923d23a2406f20c2dad5f4` |
| system | Windows 11 (build 26300), Python 3.13.9, SQLite 3.51.0 |
| how the child was stopped | `TerminateProcess` |
| quick run (`--every 20`) | all 84 stops passed |
| full run | `ALL 1,600 STOPS OK`, exit code 0, 626.222 seconds |

| reading | file, before | file, after | journal, before | journal, after |
|---|---|---|---|---|
| process stopped | 400 of 400 | 400 of 400 | 400 of 400 | 400 of 400 |
| fresh process recovered the expected revision | 400 | 400 | 400 | 400 |
| held list true at every step to the end | 400 | 400 | 400 | 400 |
| final list the same as the run that never stopped | 400 | 400 | 400 | 400 |
| every later prompt the same as the uninterrupted run's | 400 | 400 | 400 | 400 |

`errors:` was 0 in all four columns, and both control groups (the host not stopped, the message acknowledged) passed 21 of 21. The `forced_stop_windows.json` that the script wrote is attached to the post; it is not copied into this repository.

## The same script on Linux
The script was run here, on Linux, in full: the figures are in `docs/results/forced_stop_portable_linux.json`.

| reading | file, before | file, after | journal, before | journal, after |
|---|---|---|---|---|
| process stopped by `SIGKILL` (exit code -9) | 400 of 400 | 400 of 400 | 400 of 400 | 400 of 400 |
| fresh process recovered the expected revision | 400 | 400 | 400 | 400 |
| held list true at every step to the end | 400 | 400 | 400 | 400 |
| final list the same as the run that never stopped | 400 | 400 | 400 | 400 |
| every later prompt the same as the uninterrupted run's | 400 | 400 | 400 | 400 |

The last line was `ALL 1,600 STOPS OK`; the 21 controls a host (not stopped, acknowledged) recovered the new revision in 21 of 21 for each host; the run took 302 seconds. Recovery from the file took 0.15 to 0.16 ms at the median, and the journal's replay 7.5 to 8.5 ms. Test 54 reported 0.17 and 10.2 ms: the same order, and timings differ from run to run and machine to machine. This page is about what the stop is made of, not about the timings.

## What this does not show
* **More than one Windows run.** The script was written and run here on Linux. The one Windows run recorded above is a single machine (Windows 11, Python 3.13.9) and was not made here; other Windows versions, drives and virus scanners are not tested. On Windows only the stop differs (`TerminateProcess` instead of `SIGKILL`), and the table above shows which of the readings held there.
* **A power cut or a disk fault.** A stopped process leaves the operating system's cache intact, on Windows as on Linux. `AxiState.save` does not call fsync, and the journal at `synchronous=FULL` does; a power cut needs another kind of test.
* **A live model, or a longer job.** The model is not called: its replies are the 400 saved ones of Test 23.
