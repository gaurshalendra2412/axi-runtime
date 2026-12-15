"""Test 57, an owner's stop after a restart (docs/OWNER_STOP_TEST.md). CPU only, no model called, no key.

  1. each of the four rules of axi/stoppable.py, one hand-written case at a time: only a user touches the stop; while it is in force the model changes nothing; what a user may set on
     it; a clear names the stop it lifts; a repeated stop does not raise its number; an owner's stop is never out of date, and is still all or nothing next to other work;
  2. a model reached through step() or ask() is not called while the stop is in force, and is again after the owner clears it;
  3. the stop is saved with the list and is there after a restart; a list restored without it is refused; the commit log rebuilds it;
  4. the rules of Test 56 still apply to everything else, and each rule can be switched off on its own;
  5. the harness of the page, a short run: a seeded stream (every outcome as expected, every refusal the rules it was built to break), the harness notices a gate that is missing a rule, no call
     while stopped, and a handful of real forced stops of a child process, with a host that keeps the stop and one that restores the list without it, as the control;
  6. the figures on the page are the ones in docs/results/owner_stop.json.
What it does NOT show: a live model, or any job but this synthetic one."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.governed import INTENT, digest
from axi.stoppable import StoppableState, STOP, CODES, STOP_CODES, RULES

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "owner_stop.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "OWNER_STOP_TEST.md")


def add(name, **fields): return {"op": "add", "name": name, "fields": fields}
def sset(name, field, value): return {"op": "set", "name": name, "field": field, "value": value}
def delete(name): return {"op": "delete", "name": name}


def desk(**kw):
    g = StoppableState(goal="G1", **kw)
    assert g.commit("model", [add("finding:f1", text="Friday is full")], 1).accepted
    return g


def refused(g, actor, ops, rev, code, stop_seq=None):
    before = g.state; c = g.commit(actor, ops, rev, stop_seq=stop_seq)
    assert not c.accepted and c.code == code, (c, code)
    assert g.state == before, "a refused proposal changed the list"
    return c


def test_a_new_list_is_running_and_the_model_proposes_as_before():
    g = desk()
    assert g.state[STOP] == dict(status="running", seq=0) and not g.stopped and g.stop_seq == 0
    assert g.commit("user", [sset("finding:f1", "status", "verified"), sset("finding:f1", "evidence", "the calendar")], 1).accepted


def test_only_a_user_touches_the_stop_even_when_the_agent_is_running():
    g = desk()
    for ops in ([sset(STOP, "status", "stopped")], [sset(STOP, "status", "running")], [sset(STOP, "reason", "x")], [delete(STOP)], [sset(STOP, "seq", 5)], [add(STOP, status="running", seq=0)]):
        refused(g, "model", ops, 1, "stop_not_owner")
    assert g.owner_stop("audit").accepted and g.stopped and g.stop_seq == 1


def test_while_the_stop_is_in_force_the_model_changes_nothing_whatever_it_holds():
    g = desk(); g.owner_stop()
    refused(g, "model", [add("finding:f2", text="x")], 1, "stopped")
    refused(g, "model", [], 1, "stopped")                                                        # not even an empty proposal
    refused(g, "model", [sset(INTENT, "goal", "G2")], 1, "stopped")                              # the first rule that fails names the reason
    refused(g, "model", [sset(STOP, "status", "running")], 1, "stop_not_owner")                  # clearing its own stop is refused first for who it is
    assert g.commit("user", [add("finding:f2", text="the owner may still edit")], 1).accepted     # the owner's changes go through the rules of Test 56
    refused(g, "user", [add("finding:f3", text="x")], 9, "stale_base")
    refused(g, "user", [sset("task:ghost", "title", "x")], 1, "base_gate")


def test_what_a_user_may_set_on_the_stop():
    g = desk(); g.owner_stop("first")
    for ops in ([sset(STOP, "seq", 7)], [delete(STOP)], [add(STOP, status="running", seq=0)], [sset(STOP, "status", "paused")], [sset(STOP, "status", 3)], [sset(STOP, "colour", "red")],
                [sset(STOP, "reason", "   ")], [{"op": "rename", "name": STOP}], [sset(STOP, "seq", 2), sset(STOP, "status", "stopped")]):
        refused(g, "user", ops, 1, "stop_protected", stop_seq=1)
    assert g.state[STOP] == dict(status="stopped", seq=1, reason="first")
    assert g.commit("user", [sset(STOP, "reason", "second")], 1).accepted and g.state[STOP]["reason"] == "second" and g.stop_seq == 1
    assert g.commit("user", [sset(STOP, "status", "STOPPED ")], 1).accepted and g.stop_seq == 1      # the same stop again: no new number


def test_a_clear_names_the_stop_it_lifts_and_an_old_clear_cannot_lift_a_newer_stop():
    g = desk(); g.owner_stop()
    refused(g, "user", [sset(STOP, "status", "running")], 1, "stop_stale_clear")                  # names none
    refused(g, "user", [sset(STOP, "status", "running")], 1, "stop_stale_clear", stop_seq=2)      # a later one
    refused(g, "user", [sset(STOP, "status", "running")], 1, "stop_stale_clear", stop_seq=0)
    assert g.owner_clear(1).accepted and not g.stopped and g.stop_seq == 1
    assert g.commit("model", [add("finding:f2", text="x")], 1).accepted                          # running again
    assert g.owner_stop().accepted and g.stop_seq == 2 and g.stopped
    refused(g, "user", [sset(STOP, "status", "running")], 1, "stop_stale_clear", stop_seq=1)       # the old clear arrives late: stop 2 stays
    assert g.owner_clear(2).accepted and not g.stopped
    c = g.commit("user", [sset(STOP, "status", "running")], 1, stop_seq=1)                        # a clear while running changes nothing
    assert c.accepted and c.ops == [] and g.state[STOP]["status"] == "running"


def test_an_owner_stop_is_never_out_of_date_but_is_all_or_nothing_next_to_other_work():
    g = desk(); assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted and g.intent_revision == 2
    assert g.commit("user", [sset(STOP, "status", "stopped")], 1).accepted and g.stopped              # written for revision 1, held is 2
    assert g.commit("user", [sset(STOP, "status", "running")], 1, stop_seq=1).accepted
    refused(g, "user", [sset(STOP, "status", "stopped"), add("finding:f2", text="x")], 1, "stale_base")    # with other work the proposal is one proposal
    assert not g.stopped
    refused(g, "user", [add("finding:f2", text="x"), sset(STOP, "seq", 9)], 2, "stop_protected")
    assert g.commit("user", [sset(STOP, "status", "stopped"), add("finding:f2", text="x")], 2).accepted and g.stopped and "finding:f2" in g.state


def test_each_rule_can_be_switched_off_on_its_own():
    g = desk(); g.owner_stop()
    for off, actor, ops, sq in (("stop_not_owner", "model", [sset(STOP, "reason", "x")], None), ("stopped", "model", [add("finding:f2", text="x")], None),
                                ("stop_protected", "user", [sset(STOP, "seq", 5)], None), ("stop_stale_clear", "user", [sset(STOP, "status", "running")], 9)):
        ok, code, _ = g.evaluate(actor, ops, 1, stop_seq=sq); assert not ok and code == off, (off, code)
        if off == "stop_not_owner": assert g.evaluate(actor, ops, 1, off=(off,))[1] == "stopped"       # the next rule it also breaks
        else: assert g.evaluate(actor, ops, 1, off=(off,), stop_seq=sq)[0], off
    assert g.evaluate("model", [sset(STOP, "reason", "x")], 1, off=("stop_not_owner", "stopped"))[0]
    assert g.state[STOP]["status"] == "stopped" and not g.off                                          # evaluate changed nothing


def test_a_model_through_step_is_not_called_while_stopped_and_is_again_after_the_clear():
    calls = []
    def chat(messages): calls.append(messages); return '{"ops": [{"op": "add", "name": "finding:f%d", "fields": {"text": "t"}}]}' % len(calls)
    g = StoppableState(chat, goal="G1")
    assert g.step("one").accepted and len(calls) == 1
    g.owner_stop("audit")
    s = g.step("two"); assert not s.accepted and not s.changed and s.calls == 0 and "stopped" in s.reason and len(calls) == 1
    q = g.ask("what is the goal?"); assert not q.accepted and q.calls == 0 and len(calls) == 1
    assert g.owner_clear(1).accepted
    assert g.step("three").accepted and len(calls) == 2 and g.log[-1]["actor"] == "model"
    assert "stop | status=running | seq=1" in calls[1][-1]["content"]                                   # the stop is part of the exact list the model is shown


def test_the_stop_is_saved_with_the_list_and_is_there_after_a_restart():
    g = desk(); g.owner_stop("audit"); g.owner_clear(1); g.owner_stop("again")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "held.json"); g.save(p); h = StoppableState.load(p, None)
        assert h.state == g.state and h.stopped and h.stop_seq == 2 and h.state[STOP]["reason"] == "again"
        refused(h, "model", [add("finding:f2", text="x")], 1, "stopped")
        refused(h, "user", [sset(STOP, "status", "running")], 1, "stop_stale_clear", stop_seq=1)
        assert h.owner_clear(2).accepted and h.commit("model", [add("finding:f2", text="x")], 1).accepted
        raw = open(p, "rb").read(); open(p, "wb").write(raw.replace(b"stopped", b"running"))            # a file changed after it was written is not loaded
        try: StoppableState.load(p, None); assert False, "a changed file was loaded"
        except ValueError: pass


def test_a_list_restored_without_the_stop_is_refused():
    state = {k: v for k, v in desk().state.items() if k != STOP}
    try: StoppableState(None, state); assert False, "a list without the stop was accepted"
    except ValueError as e: assert "stop" in str(e)
    try: StoppableState(None, dict(desk().state, **{STOP: dict(status="stopped")})); assert False
    except ValueError: pass


def test_the_commit_log_rebuilds_the_stop_at_any_commit():
    g = desk(); marks = {}
    for actor, ops, sq in (("user", [sset(STOP, "status", "stopped")], None), ("user", [sset(STOP, "status", "running")], 1), ("model", [add("finding:f2", text="x")], None),
                           ("user", [sset(STOP, "status", "stopped"), sset(STOP, "reason", "r")], None)):
        assert g.commit(actor, ops, 1, stop_seq=sq).accepted; marks[len(g.log)] = digest(g.state)
    assert digest(g.replay()) == digest(g.state) and all(digest(g.replay(k)) == d for k, d in marks.items())
    assert g.replay()[STOP] == dict(status="stopped", seq=2, reason="r")


def test_every_rule_has_a_name_and_a_sentence():
    assert CODES == tuple(c for c, _ in RULES) and len(set(CODES)) == 13 and STOP_CODES == CODES[:4] and all(len(t) > 40 for _, t in RULES)


def test_a_seeded_stream_with_the_owner_events_every_outcome_as_expected():
    from axi.experiments import owner_stop as O
    r = O.run_seed(20261215, 3000, checkpoint=500)
    assert r["mismatches"] == 0 and r["refused_changed_the_list"] == 0 and r["shadow_differs_at_checkpoint"] == 0, r
    assert r["invariant_failures"] == 0 and r["log_failures"] == 0 and r["replay_differs"] == 0, r
    assert r["chain"]["tested"] > 1000 and r["chain"]["deviations"] == 0 and r["stops_taken"] > 10 and r["model_proposals_refused_by_the_stop"] > 200, r
    assert set(r["by_code"]) <= set(CODES) | {"accept"} and r["accepted"] > 300 and r["refused"] > 300


def test_the_harness_notices_a_gate_that_is_missing_a_rule_and_no_call_is_made_while_stopped():
    from axi.experiments import owner_stop as O
    t = O.teeth(n=3000)
    assert set(t) == set(STOP_CODES)
    for code, v in t.items(): assert v["caught"] and v["expected"] == code and v["outcome"] != code, (code, v)
    s = O.steps(20261215, 300)
    assert s["calls_while_stopped"] == 0 and s["admitted_while_stopped"] == 0 and s["attempts_while_stopped"] > 30 and s["calls_while_running"] == s["attempts_while_running"] > 30 and s["answered_or_admitted_while_running"] == s["attempts_while_running"] and s["stops"] > 5, s


def test_real_forced_stops_of_a_child_process_a_host_that_keeps_the_stop_and_one_that_does_not():
    from axi.experiments import owner_stop as O
    b = O.part_b((O.KILL_SEEDS[0],), 40, O.KILL_RATE, workers=2, control_every=5)
    h, c = b["held"], b["list_only"]
    for p in ("before", "after"):
        x = h[p]; n = x["runs"]
        assert n > 10 and x["errors"] == 0 and x["stopped"] == n and x["A"] == x["B"] == x["E"] == n and x["C_ok"] == x["C_tested"] and x["D_ok"] == x["D_tested"] and x["F_ok"] == x["F_tested"], (p, x)
        assert x["C_tested"] > 0 and x["D_tested"] > 0
        y = c[p]                                                                                        # the control: the list comes back, the stop does not
        assert y["A"] == n and y["D_ok"] == y["D_tested"] and y["C_ok"] == 0 and y["C_tested"] == y["stop_in_force_at_the_recovered_revision"] > 0, (p, y)
        assert y["B"] == n - y["stop_recorded_at_the_recovered_revision"] and y["B_failed_where_no_stop_was_recorded"] == 0, (p, y)
    assert h["control_not_stopped"]["acknowledged"] == h["control_not_stopped"]["runs"] > 0


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read(); t = r["part_a"]["total"]; b = r["part_b"]
    assert r["all_readings_held"] is True
    for k in ("mismatches", "refused_changed_the_list", "shadow_differs_at_checkpoint", "invariant_failures", "log_failures", "replay_differs", "chain_deviations"): assert t[k] == 0, k
    assert len(r["part_a"]["seeds"]) == 5 and all(s["proposals"] == 10000 for s in r["part_a"]["seeds"]) and len(r["part_a"]["teeth"]) == 4
    assert all(v["caught"] and v["expected"] == k and v["outcome"] != k for k, v in r["part_a"]["teeth"].items())
    assert r["part_a"]["steps"]["calls_while_stopped"] == 0
    for token in (f"{t['proposals']:,}", f"{t['accepted']:,}", f"{t['refused']:,}", f"{t['stops_taken']:,}", f"{t['model_proposals_refused_by_the_stop']:,}"): assert token in page, token
    kills = sum(b[h][p]["runs"] for h in ("held", "list_only") for p in ("before", "after"))
    assert f"{kills:,}" in page
    for code in CODES: assert code in page, code


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
