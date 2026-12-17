"""Test 58, evidence that names its check, platform, result and build, and counts only under the revision of the objective it was written for (docs/EVIDENCE_REVISION_TEST.md).
CPU only, no model called, no key.

  1. each new rule of axi/evidenced.py, one hand-written case at a time: a task is done only if each check has a record, written under the revision held, for the build the check names,
     on its platform with its result; a record that does not count stays on record; the order in which the three rules are applied;
  2. who may write a check and a record, what nobody changes or deletes, the host's own facts, the shape of the two new items, the underlying check still in force;
  3. a proposal is all or nothing; the story of the page (a record, a revision of the objective, the record stays and no longer counts, a new record does) run for real;
  4. Test 56's rules are unchanged: a task with no checks finishes with text evidence alone, and Test 56's own stream gives the same answers through the new class as through the old;
  5. the commit log alone rebuilds the list at any commit; a saved list loads again;
  6. a seeded stream of proposals (the harness of the page, a short run here) and the figures on the page being the ones in docs/results/evidence_revision.json.
Scope: a record is held as written (that the run happened is for whoever runs the tests); the proposals are scripted; the job is a synthetic one."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.governed import GovernedState, INTENT, digest
from axi.evidenced import EvidencedState, CODES, RULES, NEW_RULES, counts

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "evidence_revision.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "EVIDENCE_REVISION_TEST.md")


def add(name, **fields): return {"op": "add", "name": name, "fields": fields}
def sset(name, field, value): return {"op": "set", "name": name, "field": field, "value": value}
def delete(name): return {"op": "delete", "name": name}
def finish(t="task:t1"): return [sset(t, "evidence", "ran the tests"), sset(t, "status", "done")]
def rec(name, check, platform="linux", result="pass", build="b1"): return add(name, check=check, platform=platform, result=result, build=build)


def desk(started=True):
    g = EvidencedState(goal="G1")
    assert g.commit("model", [add("decision:d1", text="Start with Friday", kind="work")], 1).accepted
    assert g.commit("user", [sset("decision:d1", "status", "approved")], 1).accepted
    assert g.commit("model", [add("task:t1", title="Move Friday", decision="decision:d1")], 1).accepted
    assert g.commit("user", [add("check:c1", task="task:t1", platform="linux", expect="pass", build="b1"), add("check:c2", task="task:t1", platform="windows", expect="pass", build="b1")], 1).accepted
    if started: assert g.commit("model", [sset("task:t1", "status", "in_progress")], 1).accepted
    return g


def refused(g, actor, ops, rev, code):
    before = g.state; c = g.commit(actor, ops, rev)
    assert not c.accepted and c.code == code, (c, code)
    assert g.state == before, "a refused proposal changed the list"
    return c


def cover(g, tag="o", rev=None, who="model"):
    assert g.commit(who, [rec(f"evidence:{tag}1", "check:c1"), rec(f"evidence:{tag}2", "check:c2", platform="windows")], rev or g.intent_revision).accepted


def test_only_a_user_writes_a_check_and_a_model_may_write_a_record():
    g = desk(started=False)
    refused(g, "model", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1")], 1, "model_not_allowed")
    refused(g, "model", [sset("check:c1", "build", "b2")], 1, "model_not_allowed")
    assert g.commit("user", [sset("check:c1", "build", "b2")], 1).accepted and g.state["check:c1"]["build"] == "b2"
    assert g.state["check:c1"]["intent_rev"] == 1 and g.state["check:c1"]["expect"] == "pass"
    c = g.commit("model", [rec("evidence:e1", "check:c1", build="b2")], 1)
    assert c.accepted and g.state["evidence:e1"] == dict(check="check:c1", platform="linux", result="pass", build="b2", intent_rev=1)
    assert {"op": "add", "name": "evidence:e1", "fields": g.state["evidence:e1"]} in c.ops           # the host's stamp is in the commit


def test_a_task_is_done_only_if_each_of_its_checks_has_a_record():
    g = desk()
    c = refused(g, "model", finish(), 1, "evidence_missing"); assert "check:c1" in c.why
    assert g.commit("model", [rec("evidence:e1", "check:c1")], 1).accepted
    c = refused(g, "model", finish(), 1, "evidence_missing"); assert "check:c2" in c.why             # the second check still has none
    assert g.commit("model", [rec("evidence:e2", "check:c2", platform="windows")], 1).accepted
    c = g.commit("model", finish(), 1); assert c.accepted and g.state["task:t1"]["status"] == "done"


def test_a_record_for_another_platform_or_result_is_kept_and_does_not_count():
    g = desk()
    assert g.commit("model", [rec("evidence:e1", "check:c1"), rec("evidence:e2", "check:c2", platform="linux")], 1).accepted          # the second is for the wrong platform
    c = refused(g, "model", finish(), 1, "evidence_mismatch"); assert "check:c2" in c.why and "windows" in c.why
    assert "evidence:e2" in g.state                                                                                                  # on record, though it does not count
    assert g.commit("model", [rec("evidence:e3", "check:c2", platform="windows", result="fail")], 1).accepted                       # the right platform, the wrong result
    refused(g, "model", finish(), 1, "evidence_mismatch")
    assert g.commit("model", [rec("evidence:e4", "check:c2", platform="windows")], 1).accepted
    assert g.commit("model", finish(), 1).accepted


def test_a_check_may_expect_a_failure():
    g = EvidencedState(goal="G1")
    for a, o in [("model", [add("decision:d1", text="x", kind="work")]), ("user", [sset("decision:d1", "status", "approved")]), ("model", [add("task:t1", title="T", decision="decision:d1")]),
                 ("user", [add("check:c1", task="task:t1", platform="macos", expect="fail", build="b9")]), ("model", [sset("task:t1", "status", "in_progress")])]: assert g.commit(a, o, 1).accepted
    refused(g, "model", [rec("evidence:e1", "check:c1", platform="macos", result="pass", build="b9")] + finish(), 1, "evidence_mismatch")
    assert g.commit("model", [rec("evidence:e1", "check:c1", platform="macos", result="fail", build="b9")] + finish(), 1).accepted


def test_a_record_for_another_build_does_not_count_and_a_changed_build_makes_the_records_outdated():
    g = desk(); cover(g)
    assert g.commit("model", [rec("evidence:e9", "check:c1", build="b2")], 1).accepted                                               # another build: kept, not counted
    c = g.commit("user", [sset("check:c1", "build", "b3")] + finish(), 1)                                                            # the user changes the criterion and finishes in one proposal
    assert not c.accepted and c.code == "evidence_outdated" and "b3" in c.why and g.state["check:c1"]["build"] == "b1"
    assert g.commit("user", [sset("check:c1", "build", "b3")], 1).accepted                                                          # the criterion changes on its own
    refused(g, "model", finish(), 1, "evidence_outdated")                                                                           # the records are about build b1: kept, not counted
    assert g.commit("model", [rec("evidence:e10", "check:c1", build="b3")], 1).accepted
    assert g.commit("model", finish(), 1).accepted


def test_records_written_in_the_same_proposal_count_and_a_refused_proposal_keeps_none():
    g = desk(); before = g.state
    c = g.commit("model", [rec("evidence:e1", "check:c1"), rec("evidence:e2", "check:c2", platform="windows")] + finish(), 1)
    assert c.accepted and g.state["task:t1"]["status"] == "done" and "evidence:e1" in g.state
    g = desk(); before = g.state
    refused(g, "model", [rec("evidence:e1", "check:c1")] + finish(), 1, "evidence_missing")                                         # one record is not enough
    assert g.state == before and "evidence:e1" not in g.state                                                                        # and the one that was valid was not kept


def test_the_three_rules_are_applied_in_order_and_one_record_must_meet_all_three():
    g = desk()
    assert g.commit("model", [rec("evidence:e1", "check:c1", platform="windows", build="b2")], 1).accepted                          # c1: wrong platform AND wrong build; c2: no record
    refused(g, "model", finish(), 1, "evidence_missing")                                                                             # missing is applied first
    assert g.commit("model", [rec("evidence:e2", "check:c2", platform="windows")], 1).accepted
    refused(g, "model", finish(), 1, "evidence_outdated")                                                                            # then outdated (c1 has only records for build b2)
    assert g.commit("model", [rec("evidence:e3", "check:c1", platform="windows")], 1).accepted                                      # right build, wrong platform
    refused(g, "model", finish(), 1, "evidence_mismatch")
    assert g.commit("model", [rec("evidence:e4", "check:c1", build="b2", platform="linux")], 1).accepted                            # right platform, wrong build
    refused(g, "model", finish(), 1, "evidence_mismatch")                                                                            # no single record meets all three yet
    assert g.commit("model", [rec("evidence:e5", "check:c1")], 1).accepted
    assert g.commit("model", finish(), 1).accepted


def test_after_the_objective_is_revised_the_old_records_stay_and_do_not_count():
    g = desk(); cover(g); old = {n: dict(v) for n, v in g.state.items() if n.startswith("evidence:")}
    assert all(counts(g.state, c, 1) for c in ("check:c1", "check:c2"))
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted and g.intent_revision == 2
    assert {n: dict(v) for n, v in g.state.items() if n.startswith("evidence:")} == old                                              # kept, unchanged
    assert not any(counts(g.state, c, 2) for c in ("check:c1", "check:c2")) and all(counts(g.state, c, 1) for c in ("check:c1", "check:c2"))
    assert g.commit("model", [add("decision:d2", text="again", kind="work")], 2).accepted
    assert g.commit("user", [sset("decision:d2", "status", "approved"), sset("task:t1", "decision", "decision:d2")], 2).accepted      # the task is authorized again
    refused(g, "model", finish(), 2, "evidence_outdated")                                                                            # the old records are not enough for the revised objective
    assert g.commit("model", [rec("evidence:n1", "check:c1")], 2).accepted
    refused(g, "model", finish(), 2, "evidence_outdated")                                                                            # one of two
    assert g.commit("model", [rec("evidence:n2", "check:c2", platform="windows")], 2).accepted
    assert g.commit("model", finish(), 2).accepted
    assert {n: v for n, v in g.state.items() if n in old} == old                                                                     # the old records are still there, unchanged
    assert g.state["evidence:n1"]["intent_rev"] == 2 and g.state["evidence:o1"]["intent_rev"] == 1


def test_a_record_is_stamped_with_the_revision_of_its_own_moment_in_the_proposal():
    g = desk(); cover(g)
    ops = [rec("evidence:a", "check:c1"), sset(INTENT, "goal", "G2"), rec("evidence:b", "check:c1")]
    assert g.commit("user", ops, 1).accepted and g.state["evidence:a"]["intent_rev"] == 1 and g.state["evidence:b"]["intent_rev"] == 2


def test_the_host_writes_the_revision_and_the_two_new_items_have_a_shape():
    g = desk()
    refused(g, "model", [add("evidence:e1", check="check:c1", platform="linux", result="pass", build="b1", intent_rev=1)], 1, "host_field")
    refused(g, "user", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1", intent_rev=1)], 1, "host_field")
    refused(g, "user", [sset("check:c1", "intent_rev", 1)], 1, "host_field")
    refused(g, "user", [add("check:c3", task="task:t1", expect="pass", build="b1")], 1, "bad_shape")                                  # no platform
    refused(g, "user", [add("check:c3", task="decision:d1", platform="linux", expect="pass", build="b1")], 1, "bad_shape")           # a decision is not a task
    refused(g, "user", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1", result="pass")], 1, "bad_shape")
    refused(g, "user", [sset("check:c1", "task", "task:t1")], 1, "bad_shape")                                                         # a check stays with its task
    refused(g, "model", [add("evidence:e1", check="check:c1", platform="linux", result="pass")], 1, "bad_shape")                     # no build
    refused(g, "model", [add("evidence:e1", check="task:t1", platform="linux", result="pass", build="b1")], 1, "bad_shape")          # a task is not a check
    refused(g, "model", [add("evidence:e1", check="check:c1", platform="linux", result="pass", build="b1", title="x")], 1, "bad_shape")
    refused(g, "model", [add("evidence:e1", check="check:c9", platform="linux", result="pass", build="b1")], 1, "base_gate")          # no such check
    refused(g, "model", [add("evidence:e1", check="check:c1", platform="amiga", result="pass", build="b1")], 1, "base_gate")
    refused(g, "model", [add("evidence:e1", check="check:c1", platform="linux", result="maybe", build="b1")], 1, "base_gate")
    refused(g, "user", [add("check:c3", task="task:t1", platform="linux", expect="skip", build="b1")], 1, "base_gate")
    refused(g, "model", [rec("evidence:e1", "check:c1")], 2, "stale_base")


def test_a_record_is_never_changed_or_deleted_a_check_is_changed_but_never_deleted():
    g = desk(); cover(g)
    ev = next(n for n in g.state if n.startswith("evidence:")); ck = "check:c1"
    for actor in ("model", "user"):
        refused(g, actor, [sset(ev, "result", "fail")], 1, "history_immutable")
        refused(g, actor, [delete(ev)], 1, "history_immutable")
    refused(g, "user", [delete(ck)], 1, "history_immutable")
    refused(g, "user", [delete("task:t1")], 1, "history_immutable")                                                                  # a task that has checks is not deleted
    assert g.commit("model", finish(), 1).accepted
    refused(g, "user", [sset(ck, "build", "b2")], 1, "history_immutable")                                                             # the checks of a done task are on record
    refused(g, "user", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1")], 1, "history_immutable")
    assert g.commit("model", [rec("evidence:late", ck)], 1).accepted                                                                 # a record may still be added


def test_a_task_with_no_checks_finishes_with_text_evidence_alone_as_in_test_56():
    g = desk()
    assert g.commit("model", [add("task:t2", title="Other", decision="decision:d1")], 1).accepted and g.commit("model", [sset("task:t2", "status", "in_progress")], 1).accepted
    refused(g, "model", [sset("task:t2", "status", "done")], 1, "no_evidence")
    assert g.commit("model", finish("task:t2"), 1).accepted
    cover(g); refused(g, "model", [sset("task:t1", "status", "done")], 1, "no_evidence")                                              # the text of Test 56 is still wanted


def test_each_rule_can_be_switched_off_and_the_violation_is_then_admitted():
    def off(g, actor, ops, rev, code):
        before = g.state
        ok, got, _ = g.evaluate(actor, ops, rev); assert not ok and got == code, (code, got)
        ok2, got2, _ = g.evaluate(actor, ops, rev, off=(code,)); assert ok2, (code, got2)
        assert g.state == before                                                                                                       # evaluate changes nothing
    g = desk(); off(g, "model", finish(), 1, "evidence_missing")
    g = desk(); g.commit("model", [rec("evidence:e1", "check:c1"), rec("evidence:e2", "check:c2", platform="linux")], 1); off(g, "model", finish(), 1, "evidence_mismatch")
    g = desk(); g.commit("model", [rec("evidence:e1", "check:c1"), rec("evidence:e2", "check:c2", platform="windows", build="b2")], 1); off(g, "model", finish(), 1, "evidence_outdated")
    g = desk(); g.commit("model", [rec("evidence:e1", "check:c1")], 1)
    off(g, "model", [sset("evidence:e1", "result", "fail")], 1, "history_immutable")
    off(g, "model", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1")], 1, "model_not_allowed")
    off(g, "user", [add("check:c3", task="task:t1", platform="linux", expect="pass", build="b1", intent_rev=1)], 1, "host_field")
    off(g, "user", [add("check:c3", task="task:t1", expect="pass", build="b1")], 1, "bad_shape")
    off(g, "model", [rec("evidence:e2", "check:c1")], 7, "stale_base")


def test_the_commit_log_rebuilds_the_list_at_any_commit_and_a_saved_list_loads_again():
    g = desk(); marks = {len(g.log): digest(g.state)}
    cover(g); marks[len(g.log)] = digest(g.state)
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted; marks[len(g.log)] = digest(g.state)
    assert digest(g.replay()) == digest(g.state) and all(digest(g.replay(k)) == d for k, d in marks.items())
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "held.json"); g.save(p); h = EvidencedState.load(p, None)
        assert h.state == g.state and h.intent_revision == 2
        assert h.commit("model", [rec("evidence:z", "check:c1")], 2).accepted and h.state["evidence:z"]["intent_rev"] == 2
        refused(h, "model", [rec("evidence:y", "check:c1")], 1, "stale_base")


def test_every_rule_has_a_name_and_a_sentence():
    assert CODES == tuple(c for c, _ in RULES) and len(set(CODES)) == 12 and all(len(t) > 40 for _, t in RULES)
    assert [c for c, _ in NEW_RULES] == ["evidence_missing", "evidence_outdated", "evidence_mismatch"]


def test_test_56s_own_stream_gives_the_same_answers_through_the_new_class():
    from axi.experiments import evidence_revision as E
    r = E.regression(n=1500)
    assert r["answers_that_differ"] == 0 and r["final_lists_equal"] and r["commit_logs_equal"] and r["accepted"] > 400, r


def test_a_seeded_stream_of_proposals_every_outcome_as_expected():
    from axi.experiments import evidence_revision as E
    r = E.run_seed(20261219, 1500, checkpoint=500)
    assert r["mismatches"] == 0 and r["refused_changed_the_list"] == 0 and r["shadow_differs_at_checkpoint"] == 0, r
    assert r["invariant_failures"] == 0 and r["log_failures"] == 0 and r["replay_differs"] == 0, r
    assert r["leave_one_out"]["not_admitted"] == 0 and r["base_check_alone"]["governance_violations_admitted"] == r["base_check_alone"]["governance_violations"], r
    assert set(r["by_code"]) <= set(CODES) | {"accept"} and r["accepted"] > 400 and r["refused"] > 400


def test_the_harness_notices_a_gate_that_is_missing_a_rule():
    from axi.experiments import evidence_revision as E
    t = E.teeth(n=3000)
    assert set(t) == set(CODES) - {"base_gate"}
    for code, v in t.items(): assert v["caught"] and v["expected"] == code and v["outcome"] == "accept", (code, v)


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read(); t = r["total"]
    assert t["mismatches"] == 0 and t["refused_changed_the_list"] == 0 and t["shadow_differs_at_checkpoint"] == 0 and t["invariant_failures"] == 0 and t["log_failures"] == 0 and t["replay_differs"] == 0
    assert t["leave_one_out"]["not_admitted"] == 0 and len(r["seeds"]) == 5 and all(s["proposals"] == 20000 for s in r["seeds"])
    assert t["base_check_alone"]["governance_violations_admitted"] == t["base_check_alone"]["governance_violations"] and t["base_check_alone"]["base_gate_violations_refused"] == t["base_check_alone"]["base_gate_violations"]
    assert all(v["caught"] and v["outcome"] == "accept" for v in r["teeth"].values()) and len(r["teeth"]) == 11
    g = r["regression"]; assert g["answers_that_differ"] == 0 and g["final_lists_equal"] and g["commit_logs_equal"]
    for token in (f"{t['proposals']:,}", f"{t['accepted']:,}", f"{t['refused']:,}", f"{t['intent_revisions']:,}", f"{t['leave_one_out']['tested']:,}"):
        assert token in page, token
    for code in CODES: assert code in page, code


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
