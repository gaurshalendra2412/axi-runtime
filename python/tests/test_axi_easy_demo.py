"""Checks python/axi_easy_demo.py: the replay of the saved real run reproduces the true list at every step with no rules; the savings table prices the Test 23 job from its measured numbers
(the AXI line is the $0.0014 a step of docs/PRICE_CHECK.md); the live path prints real prompt sizes and compares with the true list (here with the saved replies standing in for a model). No key, no network."""
import io, json, os, sys, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import axi_easy_demo as D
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
