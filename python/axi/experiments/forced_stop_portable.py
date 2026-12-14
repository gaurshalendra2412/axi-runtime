"""Test 54 again, with a forced stop that Windows has as well as Linux. CPU only, no model called, no key.

`forced_stop.py` (Test 54) stops the host process with `os.kill(pid, SIGKILL)`. Windows has no SIGKILL. This module runs the same children and the same readers (it calls
`forced_stop.child` and `forced_stop.reader`, unchanged) and changes only how the parent stops the child and how it recognises that the child was stopped:

    parent:  the child prints READY while it is blocked at its stop point; the parent checks it is still running, then calls `Popen.kill()`.
             Linux and macOS: SIGKILL (exit code -9).  Windows: TerminateProcess (exit code 1).
    result:  "killed" counts a child that was running and blocked at READY when it was stopped and whose exit code is the one that stop gives.

Two more things, both for Windows. (1) `axi.experiments.endurance` starts with `import resource`, a Unix-only module, for a memory reading that this test never takes; if
`resource` cannot be imported, an empty stand-in is put in its place so that the import goes through. (2) The temporary folder is removed with errors ignored, so that a virus
scanner holding a file for a moment at the end cannot throw the result away.

    PYTHONPATH=python python3 -m axi.experiments.forced_stop_portable --every 20                 # a quick look: every 20th step (84 stops), about half a minute
    PYTHONPATH=python python3 -m axi.experiments.forced_stop_portable --out forced_stop_result.json   # all 400 steps, both points, both hosts (1,600 stops), 5 to 15 minutes

It prints the table of Test 54 and one line at the end, "ALL 1600 STOPS OK" or what failed, and exits with 0 only when every reading held. The JSON it writes also records the
machine (system, Python, SQLite, how the child was stopped). It does not test a power cut or a disk fault.
"""
import argparse, json, os, platform, signal, sqlite3, subprocess, sys, tempfile, threading, types

try: import resource  # noqa: F401  (Unix only)
except ImportError: sys.modules["resource"] = types.ModuleType("resource")      # a stand-in: endurance.py imports it for a reading this test never takes

from axi.experiments import forced_stop as FS

MODULE = "axi.experiments.forced_stop_portable"
WINDOWS = os.name == "nt"
STOP_NAME = "TerminateProcess" if WINDOWS else "SIGKILL"
STOP_CODE = 1 if WINDOWS else -signal.SIGKILL           # the exit code Popen.kill() leaves: TerminateProcess(handle, 1) on Windows, -SIGKILL on POSIX
N = FS.N


class _TolerantTemp(tempfile.TemporaryDirectory):
    """The usual temporary folder, but a file that cannot be removed at the end (for example one a virus scanner still holds) does not raise."""
    def __init__(self, *a, **k):
        try: super().__init__(*a, ignore_cleanup_errors=True, **k)
        except TypeError: super().__init__(*a, **k)            # Python before 3.10 has no such option


def one_run(system, cut, point, wd, sync="FULL"):
    """FS.one_run with Popen.kill() in place of os.kill(pid, SIGKILL). Same child, same reader, same fields in the result."""
    work = tempfile.mkdtemp(dir=wd); target = os.path.join(work, "held.json" if system == "axi" else "journal.db")
    p = subprocess.Popen([sys.executable, "-m", MODULE, "child", system, target, str(cut), point, sync], stdout=subprocess.PIPE, text=True, env=FS.env())
    timer = threading.Timer(300, p.kill); timer.start()
    try:
        line = p.stdout.readline().strip()
        if point == "ack": p.wait(); res = dict(acked=line.startswith("ACK"), returncode=p.returncode, **(json.loads(line[4:]) if line.startswith("ACK") else {}))
        else:
            blocked = (line == "READY" and p.poll() is None)              # it said READY and is still running: it is blocked at its stop point
            if blocked: p.kill()
            p.wait(); res = dict(killed=(blocked and p.returncode == STOP_CODE), returncode=p.returncode, tmp_left=os.path.exists(target + ".tmp"))
    finally: timer.cancel(); p.stdout.close()
    if point != "ack" and not res["killed"]: res["error"] = "the child did not reach its stop point"; return res
    r = subprocess.run([sys.executable, "-m", MODULE, "reader", system, target, str(cut), point], capture_output=True, text=True, env=FS.env())
    if r.returncode: res["error"] = r.stderr[-400:]; return res
    res.update(json.loads(r.stdout.strip().splitlines()[-1])); res["cut"] = cut; return res


def machine():
    return dict(system=platform.platform(), python=sys.version.split()[0], sqlite=sqlite3.sqlite_version, stopped_by=STOP_NAME, exit_code_of_a_stopped_child=STOP_CODE)


_summarize = FS.summarize


def summarize(runs, point):
    """FS.summarize, with the key that counted SIGKILLs renamed `stopped`: it counts whatever stop this system has."""
    s = _summarize(runs, point)
    if "killed_by_sigkill" in s: s["stopped"] = s.pop("killed_by_sigkill")
    return s


def measure(every=1, control_every=20, workers=2, log=None):
    """FS.measure over this module's one_run and summarize, and a temporary folder that tolerates a file that cannot be removed at the end."""
    FS.one_run, FS.summarize = one_run, summarize
    FS.tempfile = types.SimpleNamespace(TemporaryDirectory=_TolerantTemp, mkdtemp=tempfile.mkdtemp)
    out = FS.measure(every, control_every, workers, log); out["machine"] = machine()
    return out


def table(out, n):
    """The readings of Test 54 for this run, one row each: -> (text, every reading held)."""
    cells = [(s, p) for s in ("axi", "sqlite") for p in ("before", "after")]; names = {"axi": "file", "sqlite": "journal"}
    rows = [("process stopped by " + STOP_NAME, lambda s, p: out[s][p]["stopped"]),
            ("fresh process recovered the expected revision", lambda s, p: out[s][p]["recovered_the_expected_revision"]),
            ("held list true at every step to the end", lambda s, p: out[s][p]["held_true_at_every_step_to_the_end"] if p == "before" else out[s][p]["held_true_at_every_step_after_redelivery"]),
            ("final list the same as the run that never stopped", lambda s, p: out[s][p]["final_same_as_uninterrupted"]),
            ("every later prompt the same as the uninterrupted run's", lambda s, p: out[s][p]["prompts_same_at_every_step_to_the_end"] if p == "before" else out[s][p]["prompts_same_after_redelivery"])]
    runs = {c: out[c[0]][c[1]]["runs"] for c in cells}; ok = True
    head = f"{'reading':<58}" + "".join(f"{names[s] + ', ' + p:>16}" for s, p in cells)
    lines = [head, "-" * len(head)]
    for label, get in rows:
        vals = [get(*c) for c in cells]; ok &= all(v == runs[c] for v, c in zip(vals, cells))
        lines.append(f"{label:<58}" + "".join(f"{str(v) + ' of ' + str(runs[c]):>16}" for v, c in zip(vals, cells)))
    for s, p in cells: ok &= out[s][p]["errors"] == 0
    for s in ("axi", "sqlite"):
        c = out[s]["control_not_killed"]; ok &= (c["acknowledged"] == c["runs"] == c["recovered_the_expected_revision"] == c["final_same_as_uninterrupted"])
    lines.append("errors: " + ", ".join(f"{names[s]}, {p} {out[s][p]['errors']}" for s, p in cells))
    lines.append("controls (not stopped, acknowledged): " + ", ".join(f"{names[s]} {out[s]['control_not_killed']['acknowledged']} of {out[s]['control_not_killed']['runs']}" for s in ("axi", "sqlite")))
    return "\n".join(lines), ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child": return FS.child(argv[1], argv[2], int(argv[3]), argv[4], argv[5] if len(argv) > 5 else "FULL")
    if argv and argv[0] == "reader": return FS.reader(argv[1], argv[2], int(argv[3]), argv[4])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out"); ap.add_argument("--every", type=int, default=1, help="stop at every Nth step (1 = all 400)")
    ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(argv)
    print(f"{machine()['system']} | Python {machine()['python']} | SQLite {machine()['sqlite']} | the child is stopped by {STOP_NAME}", flush=True)
    out = measure(a.every, workers=a.workers, log=lambda s: print(s, file=sys.stderr, flush=True))
    n = sum(out["axi"][p]["runs"] for p in ("before", "after")) + sum(out["sqlite"][p]["runs"] for p in ("before", "after"))
    text, ok = table(out, N); print(text); print(("ALL %s STOPS OK" % f"{n:,}") if ok else "NOT ALL READINGS HELD: see the table above (and the lines above it for the error)")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(json.dumps(out, indent=1, default=str) + "\n")
        print("written:", a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
