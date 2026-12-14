"""Test 56, who proposed a change, which revision it was written for, and what evidence backs it (docs/TASK_GOVERNANCE_TEST.md). CPU only, no model called, no key.

  1. each rule of axi/governed.py, one hand-written case at a time: what a user may do and a model may not, a proposal written for an earlier revision, a decision approved under an
     earlier revision, done and verified only with evidence, the earlier revisions of the intent and the finished records that nobody changes, the underlying check still in force;
  2. a proposal is all or nothing, and a refused one leaves the list exactly as it was;
  3. the model path of AxiState (`step`) goes through the same rules, and the reason of a refusal is sent back for the re-ask;
  4. the commit log alone rebuilds the list at any commit; a saved list loads again;
  5. a seeded stream of proposals (the harness of the page, a short run here): every outcome is the one the stream's own model of the list expects, every refused proposal leaves the list
     as it was, each violation is refused by exactly the rule it was built to break, and the figures on the page are the ones in docs/results/task_governance.json.
What it does NOT show: a live model, or any job but this synthetic one."""
import json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.easy import AxiState
from axi.governed import GovernedState, INTENT, CODES, RULES, digest

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "task_governance.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "TASK_GOVERNANCE_TEST.md")


def add(name, **fields): return {"op": "add", "name": name, "fields": fields}
def sset(name, field, value): return {"op": "set", "name": name, "field": field, "value": value}
def delete(name): return {"op": "delete", "name": name}


def desk():
    g = GovernedState(goal="G1")
    assert g.commit("model", [add("decision:d1", text="Start with Friday", kind="work")], 1).accepted
    assert g.commit("user", [sset("decision:d1", "status", "approved")], 1).accepted
    assert g.commit("model", [add("task:t1", title="Move Friday", decision="decision:d1")], 1).accepted
    return g


def refused(g, actor, ops, rev, code):
    before = g.state; c = g.commit(actor, ops, rev)
    assert not c.accepted and c.code == code, (c, code)
    assert g.state == before, "a refused proposal changed the list"
    return c


def test_a_model_proposes_and_only_a_user_approves():
    g = GovernedState(goal="G1")
    assert g.commit("model", [add("decision:d1", text="x", kind="work")], 1).accepted
    assert g.state["decision:d1"] == dict(text="x", kind="work", status="proposed", intent_rev=1)
    refused(g, "model", [sset("decision:d1", "status", "approved")], 1, "model_not_allowed")
    refused(g, "model", [add("decision:d2", text="y", kind="work", status="approved")], 1, "model_not_allowed")
    c = g.commit("user", [sset("decision:d1", "status", "approved")], 1)
    assert c.accepted and g.state["decision:d1"]["status"] == "approved" and g.state["decision:d1"]["approved_rev"] == 1
    assert {"op": "set", "name": "decision:d1", "field": "approved_rev", "value": 1} in c.ops          # the host's stamp is in the commit


def test_a_proposal_written_for_an_earlier_revision_is_refused_whoever_makes_it():
    g = desk()
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted and g.intent_revision == 2
    refused(g, "model", [add("finding:f1", text="a")], 1, "stale_base")
    refused(g, "user", [add("finding:f1", text="a")], 1, "stale_base")
    refused(g, "user", [add("finding:f1", text="a")], 3, "stale_base")                  # written for a revision that is not held yet
    assert g.commit("model", [add("finding:f1", text="a")], 2).accepted


def test_a_decision_proposed_for_an_earlier_revision_cannot_be_approved():
    g = GovernedState(goal="G1")
    g.commit("model", [add("decision:d1", text="x", kind="work")], 1)
    g.commit("user", [sset(INTENT, "goal", "G2")], 1)
    refused(g, "user", [sset("decision:d1", "status", "approved")], 2, "stale_proposal")
    assert g.commit("user", [sset("decision:d1", "status", "rejected")], 2).accepted      # it may be rejected
    g.commit("model", [add("decision:d2", text="x", kind="work")], 2)
    assert g.commit("user", [sset("decision:d2", "status", "approved")], 2).accepted


def test_done_and_verified_need_evidence_in_the_same_proposal_or_already_there():
    g = desk()
    assert g.commit("model", [sset("task:t1", "status", "in_progress")], 1).accepted
    refused(g, "model", [sset("task:t1", "status", "done")], 1, "no_evidence")
    assert g.commit("model", [sset("task:t1", "status", "done"), sset("task:t1", "evidence", "Friday's 3 bookings show in the new calendar")], 1).accepted     # either order
    g.commit("model", [add("finding:f1", text="two rooms clash")], 1)
    refused(g, "user", [sset("finding:f1", "status", "verified")], 1, "no_evidence")
    refused(g, "model", [add("finding:f2", text="x", status="verified")], 1, "no_evidence")
    refused(g, "model", [sset("finding:f1", "evidence", "   "), sset("finding:f1", "status", "verified")], 1, "base_gate")    # blank evidence is not a value
    assert g.commit("user", [sset("finding:f1", "evidence", "calendar export, rows 12 and 14"), sset("finding:f1", "status", "verified")], 1).accepted


def test_an_approval_given_under_an_earlier_revision_no_longer_authorizes():
    g = desk()
    g.commit("model", [sset("task:t1", "status", "in_progress")], 1)
    g.commit("model", [add("task:t2", title="Move Saturday", decision="decision:d1")], 1)
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted
    assert g.state["decision:d1"]["status"] == "approved" and not g.authorized("decision:d1")            # on record, not current
    refused(g, "model", [sset("task:t2", "status", "in_progress")], 2, "no_current_authorization")
    refused(g, "model", [sset("task:t1", "evidence", "e"), sset("task:t1", "status", "done")], 2, "no_current_authorization")
    g.commit("model", [add("decision:d2", text="Friday first, under G2", kind="work")], 2)
    g.commit("user", [sset("decision:d2", "status", "approved")], 2)
    refused(g, "model", [sset("task:t1", "decision", "decision:d2")], 2, "model_not_allowed")          # a started task is re-pointed by a user
    assert g.commit("user", [sset("task:t1", "decision", "decision:d2")], 2).accepted
    assert g.commit("model", [sset("task:t1", "evidence", "e"), sset("task:t1", "status", "done")], 2).accepted
    refused(g, "model", [sset("task:t2", "status", "in_progress")], 2, "no_current_authorization")      # d1 is still the earlier revision's
    assert g.commit("model", [sset("task:t2", "decision", "decision:d2")], 2).accepted                    # an open task may be re-pointed by anyone
    assert g.commit("model", [sset("task:t2", "status", "in_progress")], 2).accepted


def test_the_earlier_revisions_and_the_finished_records_are_never_changed():
    g = desk(); g.commit("model", [sset("task:t1", "status", "in_progress")], 1)
    g.commit("model", [sset("task:t1", "evidence", "e"), sset("task:t1", "status", "done")], 1)
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted
    assert g.state["intent@1"] == dict(goal="G1", revision=1, status="superseded", superseded_by=2)
    for actor in ("user", "model"):
        refused(g, actor, [sset("intent@1", "goal", "changed")], 2, "history_immutable")
        refused(g, actor, [delete("intent@1")], 2, "history_immutable")
        refused(g, actor, [delete(INTENT)], 2, "history_immutable")
        refused(g, actor, [add("intent@9", goal="x")], 2, "history_immutable")
        refused(g, actor, [delete("task:t1")], 2, "history_immutable")
        refused(g, actor, [sset("task:t1", "evidence", "other")], 2, "history_immutable")
        refused(g, actor, [delete("decision:d1")], 2, "history_immutable")
    refused(g, "model", [sset("decision:d1", "status", "rejected")], 2, "history_immutable")         # a model cannot revoke
    assert g.commit("user", [sset("decision:d1", "status", "rejected")], 2).accepted                    # a user can revoke an approval


def test_a_user_revises_the_intent_and_only_a_user():
    g = GovernedState(goal="G1")
    refused(g, "model", [sset(INTENT, "goal", "G2")], 1, "model_not_allowed")
    refused(g, "user", [sset(INTENT, "revision", 5)], 1, "host_field")
    refused(g, "user", [sset(INTENT, "status", "active")], 1, "host_field")
    refused(g, "user", [sset(INTENT, "title", "x")], 1, "bad_shape")
    assert g.commit("user", [sset(INTENT, "goal", "G1")], 1).accepted and g.intent_revision == 1       # the same goal is not a revision
    assert g.commit("user", [sset(INTENT, "goal", "G2")], 1).accepted and g.commit("user", [sset(INTENT, "goal", "G3")], 2).accepted
    assert g.intent_revision == 3 and g.state[INTENT]["goal"] == "G3" and [g.state[f"intent@{i}"]["goal"] for i in (1, 2)] == ["G1", "G2"]


def test_the_host_owns_its_facts_and_each_kind_of_item_has_its_own_shape():
    g = desk(); g.commit("model", [add("decision:d2", text="y", kind="work")], 1)
    for actor in ("user", "model"):
        refused(g, actor, [sset("decision:d2", "approved_rev", 1)], 1, "host_field")
        refused(g, actor, [add("task:t9", title="x", intent_rev=1)], 1, "host_field")
        refused(g, actor, [sset("task:t1", "status", "approved")], 1, "bad_shape")
        refused(g, actor, [sset("task:t1", "text", "x")], 1, "bad_shape")
        refused(g, actor, [add("decision:d9", text="x", kind="work", evidence="e")], 1, "bad_shape")


def test_the_underlying_check_is_still_in_force():
    g = desk()
    refused(g, "model", [sset("task:t1", "status", "finished")], 1, "base_gate")
    refused(g, "model", [sset("task:nope", "title", "x")], 1, "base_gate")
    refused(g, "model", [add("task:t1", title="again", decision="decision:d1")], 1, "base_gate")
    refused(g, "model", [add("task:t9", title="x", decision="decision:missing")], 1, "base_gate")
    refused(g, "model", [add("thing", title="x")], 1, "base_gate")
    refused(g, "model", [{"op": "rename", "name": "task:t1"}], 1, "base_gate")
    g.commit("model", [add("decision:d9", text="x", kind="work")], 1); g.commit("model", [add("task:t9", title="x", decision="decision:d9")], 1)
    assert g.commit("user", [delete("decision:d9")], 1).accepted and "decision" not in g.state["task:t9"]       # the repair of the underlying check


def test_a_proposal_is_all_or_nothing():
    g = desk()
    refused(g, "model", [add("finding:f1", text="a"), sset("decision:d1", "status", "rejected")], 1, "history_immutable")
    refused(g, "model", [add("finding:f1", text="a"), add("decision:d2", text="x", kind="work", status="approved")], 1, "model_not_allowed")
    refused(g, "model", [sset("decision:d1", "status", "approved"), add("finding:f1", text="a")], 1, "history_immutable")
    assert "finding:f1" not in g.state


def test_each_rule_can_be_switched_off_and_the_violation_is_then_admitted():
    g = desk(); g.commit("model", [add("decision:d2", text="y", kind="work")], 1); before = g.state
    cases = [("model", [sset("task:t1", "status", "in_progress"), sset("task:t1", "status", "done")], 1, "no_evidence"),
             ("model", [add("decision:d3", text="x", kind="work", status="approved")], 1, "model_not_allowed"),
             ("model", [add("finding:f1", text="a")], 7, "stale_base"),
             ("user", [sset("decision:d2", "approved_rev", 1)], 1, "host_field"),
             ("model", [sset("task:t1", "status", "approved")], 1, "bad_shape")]
    for actor, ops, rev, code in cases:
        ok, got, _ = g.evaluate(actor, ops, rev); assert not ok and got == code, (code, got)
        ok2, got2, _ = g.evaluate(actor, ops, rev, off=(code,)); assert ok2, (code, got2)
    assert g.state == before                                                                               # evaluate changes nothing


def test_a_model_through_step_meets_the_same_rules_and_is_told_why():
    replies = iter(['{"ops": [{"op": "add", "name": "decision:d1", "fields": {"text": "x", "kind": "work", "status": "approved"}}]}',
                    '{"ops": [{"op": "add", "name": "decision:d1", "fields": {"text": "x", "kind": "work"}}]}'])
    seen = []
    def chat(messages): seen.append(messages[-1]["content"]); return next(replies)
    g = GovernedState(chat, goal="G1")
    s = g.step("Please propose starting with Friday.")
    assert s.accepted and s.calls == 2 and g.state["decision:d1"]["status"] == "proposed"
    assert "model_not_allowed" in seen[1] and g.log[-1]["actor"] == "model"


def test_the_commit_log_rebuilds_the_list_at_any_commit_and_a_saved_list_loads_again():
    g = desk(); marks = {}
    for i, ops in enumerate([[sset("task:t1", "status", "in_progress")], [sset(INTENT, "goal", "G2")], [add("finding:f1", text="a")]]):
        actor = "user" if ops[0].get("name") == INTENT else "model"
        assert g.commit(actor, ops, g.intent_revision).accepted; marks[len(g.log)] = digest(g.state)
    assert digest(g.replay()) == digest(g.state)
    assert all(digest(g.replay(k)) == d for k, d in marks.items())
    assert g.log[0]["seq"] == 1 and {e["actor"] for e in g.log} == {"user", "model"}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "held.json"); g.save(p); h = GovernedState.load(p, None)
        assert h.state == g.state and h.intent_revision == 2
        assert h.commit("model", [add("finding:f2", text="b")], 2).accepted and not h.commit("model", [add("finding:f3", text="b")], 1).accepted


def test_every_rule_has_a_name_and_a_sentence():
    assert CODES == tuple(c for c, _ in RULES) and len(set(CODES)) == 9 and all(len(t) > 40 for _, t in RULES)


def test_a_seeded_stream_of_proposals_every_outcome_as_expected():
    from axi.experiments import task_governance as T
    r = T.run_seed(20261214, 1500, checkpoint=500)
    assert r["mismatches"] == 0 and r["refused_changed_the_list"] == 0 and r["shadow_differs_at_checkpoint"] == 0, r
    assert r["invariant_failures"] == 0 and r["replay_differs"] == 0, r
    assert r["leave_one_out"]["not_admitted"] == 0 and r["base_check_alone"]["governance_violations_admitted"] == r["base_check_alone"]["governance_violations"], r
    assert set(r["by_code"]) <= set(CODES) | {"accept"} and r["accepted"] > 400 and r["refused"] > 400


def test_the_harness_notices_a_gate_that_is_missing_a_rule():
    from axi.experiments import task_governance as T
    t = T.teeth(n=3000)
    assert set(t) == set(CODES) - {"base_gate"}
    for code, v in t.items(): assert v["caught"] and v["expected"] == code and v["outcome"] == "accept", (code, v)


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read(); t = r["total"]
    assert t["mismatches"] == 0 and t["refused_changed_the_list"] == 0 and t["shadow_differs_at_checkpoint"] == 0 and t["invariant_failures"] == 0 and t["replay_differs"] == 0
    assert t["leave_one_out"]["not_admitted"] == 0 and len(r["seeds"]) == 5 and all(s["proposals"] == 20000 for s in r["seeds"])
    assert t["base_check_alone"]["governance_violations_admitted"] == t["base_check_alone"]["governance_violations"] and t["base_check_alone"]["base_gate_violations_refused"] == t["base_check_alone"]["base_gate_violations"]
    assert all(v["caught"] and v["outcome"] == "accept" for v in r["teeth"].values()) and len(r["teeth"]) == 8
    for token in (f"{t['proposals']:,}", f"{t['accepted']:,}", f"{t['refused']:,}", f"{t['intent_revisions']:,}"):
        assert token in page, token
    for code in CODES: assert code in page, code


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
