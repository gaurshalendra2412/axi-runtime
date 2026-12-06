"""Checks python/axi/demo.py (the `axi-demo` command; python/axi_easy_demo.py is a thin wrapper of it): the replay of the saved real run reproduces the true list at every step with no rules;
the savings table prices the Test 23 job from its measured numbers (the AXI line is the $0.0014 a step of docs/PRICE_CHECK.md); the live path prints real prompt sizes and compares with the
true list (here with the saved replies standing in for a model); the saved run packaged inside axi/data is byte-identical to docs/results. No key, no network."""
import hashlib, io, json, os, sys, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import axi.demo as D
import axi_easy_demo as OLD
from axi.easy import AxiState


def run(f, *a, **k):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): r = f(*a, **k)
    return r, b.getvalue()


def test_replay_reproduces_the_true_list():
    ok, out = run(D.replay); assert ok and "400 of 400 steps" in out and "39 of 39 questions" in out and "No rules were given" in out


def test_savings_table_matches_the_measured_job():
    r, out = run(D.main, ["--savings"]); assert r == 0
    line = [l for l in out.splitlines() if l.strip().startswith("AXI (a fresh")][0].split()
    per_step = float(line[-2]); assert abs(per_step - 0.0014) < 0.0002                      # the repository's own priced figure for one AXI step
    assert "39,840,600" in out and "470,800" in out


def test_live_path_prints_and_compares():
    rows = json.load(open(D.SAVED))["A"]["rows"]; cur = {"i": 0}                            # the saved real replies stand in for a model, one per step
    desk = AxiState(lambda m: rows[cur["i"]]["text"], about="x", max_reasks=0)
    real_step, real_ask = desk.step, desk.ask
    def step(msg, around=""): r = real_step(msg, around=around); cur["i"] += 1; return r
    def ask(msg, around=""): r = real_ask(msg, around=around); cur["i"] += 1; return r
    desk.step, desk.ask = step, ask
    n, out = run(D.live, desk, 12); assert n == 12 and "12 of 12 steps" in out and "prompt tokens" in out


def test_live_needs_provider_and_key():
    r, out = run(D.main, ["--live"]); assert r == 2 and "--provider" in out


def test_packaged_saved_run_is_the_repository_file():
    repo_copy = os.path.join(HERE, "..", "..", "docs", "results", "axi_gemini_fuzzy_seed20261122_default.json")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert os.path.exists(D.SAVED) and sha(D.SAVED) == sha(repo_copy)
    assert sha(D.SAVED) == "fd104d4be5103d4dbb49a225ce5975194b4551c48f6be83c285b35ce83ec00e8"     # the hash tests/test_billing_check.py also pins


def test_old_entry_point_still_works():
    assert OLD.main is D.main and OLD.replay is D.replay and OLD.SAVED == D.SAVED
    r, out = run(OLD.main, ["--savings"]); assert r == 0 and "SAVINGS" in out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("ok", name)
