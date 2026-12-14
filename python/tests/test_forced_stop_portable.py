"""Test 54 with a forced stop that Windows has too (docs/FORCED_STOP_WINDOWS.md). CPU only, no model called, no key. Written and run on Linux; the first Windows run is still to come.

  1. the portable parent (Popen.kill(): SIGKILL on Linux and macOS, TerminateProcess on Windows) runs the same children and readers as Test 54: on every 100th step and the last one
     both hosts recover the right revision after a stop before and after the commit, the held list is true to the end, the final list and every later prompt are the uninterrupted run's;
  2. the exit code that a stopped child leaves is the one the module expects on this system (-9 on Linux and macOS, 1 on Windows), checked with a child that does nothing but wait;
  3. the module imports on a system with no `resource` module (Windows has none): checked here by hiding it;
  4. the table reports a failure when one reading is short, so that "ALL ... STOPS OK" cannot be printed for a run that was not;
  5. the figures on the page are the ones in docs/results/forced_stop_portable_linux.json, which the full run on Linux wrote.
What it does NOT show: Windows itself (this file runs there with the same checks, and the page asks for that run), a power cut or a disk fault, a live model."""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.experiments import forced_stop_portable as P

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "forced_stop_portable_linux.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "FORCED_STOP_WINDOWS.md")


def test_the_portable_parent_runs_test_54_and_every_reading_holds():
    out = P.measure(every=100, control_every=100, workers=2)
    text, ok = P.table(out, P.N)
    assert ok, text
    for system in ("axi", "sqlite"):
        for point in ("before", "after"):
            s = out[system][point]; assert s["runs"] == 5 and s["errors"] == 0 and s["stopped"] == 5 and "killed_by_sigkill" not in s, (system, point, s)
    assert out["machine"]["stopped_by"] == P.STOP_NAME and out["machine"]["exit_code_of_a_stopped_child"] == P.STOP_CODE


def test_a_stopped_child_leaves_the_exit_code_the_module_expects():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert p.poll() is None
    p.kill(); p.wait()
    assert p.returncode == P.STOP_CODE, (p.returncode, P.STOP_CODE)
    assert P.STOP_CODE == (1 if os.name == "nt" else -9)


def test_the_module_imports_where_there_is_no_resource_module():
    code = ("import sys; sys.modules['resource'] = None\n"                            # `import resource` now raises ImportError, as on Windows
            "from axi.experiments import forced_stop_portable as P\n"
            "print(type(sys.modules['resource']).__name__, P.STOP_NAME)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(HERE, "..")))
    assert r.returncode == 0, r.stderr[-400:]
    assert r.stdout.split()[0] == "module"


def test_the_table_does_not_pass_a_run_with_one_reading_short():
    s = lambda: dict(runs=400, errors=0, stopped=400, recovered_the_expected_revision=400, final_same_as_uninterrupted=400, held_true_at_every_step_to_the_end=400,
                     prompts_same_at_every_step_to_the_end=400, held_true_at_every_step_after_redelivery=400, prompts_same_after_redelivery=400)
    c = lambda: dict(acknowledged=21, runs=21, recovered_the_expected_revision=21, final_same_as_uninterrupted=21)
    out = {sys_: dict(before=s(), after=s(), control_not_killed=c()) for sys_ in ("axi", "sqlite")}
    assert P.table(out, 400)[1] is True
    out["sqlite"]["after"]["recovered_the_expected_revision"] = 399
    assert P.table(out, 400)[1] is False
    out["sqlite"]["after"]["recovered_the_expected_revision"] = 400; out["axi"]["before"]["errors"] = 1
    assert P.table(out, 400)[1] is False


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read(); n = P.N
    for system in ("axi", "sqlite"):
        for point in ("before", "after"):
            s = r[system][point]
            assert s["runs"] == n and s["errors"] == 0 and s["stopped"] == n and s["recovered_the_expected_revision"] == n and s["final_same_as_uninterrupted"] == n, (system, point)
        assert r[system]["control_not_killed"]["acknowledged"] == r[system]["control_not_killed"]["runs"]
    assert r["machine"]["stopped_by"] == "SIGKILL" and "Linux" in r["machine"]["system"]
    assert "ALL 1,600 STOPS OK" in page and "1,600" in page and "TerminateProcess" in page


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
