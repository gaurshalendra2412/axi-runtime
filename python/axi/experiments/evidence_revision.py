"""Test 58: evidence that names its check, platform, result and build, and counts only under the revision of the objective it was written for (docs/EVIDENCE_REVISION_TEST.md).
CPU only, no model called, no key.

A seeded stream of proposals goes through `axi.evidenced.EvidencedState` (the rules of Test 56 plus checks, evidence records and three rules at the moment a task becomes done). The stream is
Test 56's own, with templates added for checks and records and the finishing of a task changed so that it knows about checks. Each proposal is built by a template that knows what the answer
must be: a VALID one, or a VIOLATION built to break exactly one rule, or a MIXED one (a valid change in the same proposal as a violation: all or nothing). The stream keeps its OWN model of
the list ("shadow"), updated by each valid template's own effect and never by the gate, and its own reading of "does this record count" (`Stream.classify`). After every proposal:
  - the outcome (accepted, or refused with this code) is the expected one;
  - a refused proposal left the list exactly as it was;
every 1,000 proposals and at the end:
  - the shadow equals the held list; the earlier revisions of the intent are what they were; no item names a revision that is not held yet;
at the end of a seed, from the commit log alone:
  - every task that became done had, in the list as that commit left it, a record that counts for each of its checks (counted by a separate scan of the replayed list);
  - no evidence record was ever changed or deleted, no check was ever deleted, only the settable facts of a check were ever changed, and no model ever added or changed a check;
  - the log alone rebuilds the list as it was at each recorded commit;
and for each violation that was refused as expected and was built to break one rule only:
  - the same proposal with ONLY that rule switched off is admitted;
  - the underlying check of AxiState on its own (values, items, references) admits it, except the proposals built to break that check.
Two more checks: the stream of Test 56 itself, unchanged, goes through the new class and through the old one and the two answer every proposal in the same way (outcome, code, operations) and end with the same list
(the new class does not change what Test 56 showed; the one message that lists the facts a list may have names six more); and each rule switched off for a whole run is noticed by the harness (teeth).

    PYTHONPATH=python python3 -m axi.experiments.evidence_revision --out docs/results/evidence_revision.json     # 5 seeds x 20,000 proposals
"""
import argparse, json, sys, time
from collections import Counter, defaultdict
from dataclasses import dataclass

from axi.easy import AxiState
from axi.governed import GovernedState, INTENT, digest
from axi.evidenced import EvidencedState, CODES, RULES, NEW_RULES, PLATFORMS, CHECK_SETTABLE, CHECK, EVID
from axi.experiments import task_governance as T
from axi.experiments.task_governance import A, S, D, Proposal, GOAL0

SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
PROPOSALS = 20000
BUILDS = ["b1", "b2", "b3"]
RANK = {c: i for i, c in enumerate(("evidence_missing", "evidence_outdated", "evidence_mismatch"))}


@dataclass
class EProposal(Proposal):
    single: bool = True                 # False when the proposal breaks more than one rule (or one rule for two reasons the switch could not separate): not used for the leave-one-out test


class Stream(T.Stream):
    """Test 56's stream, with checks and evidence records added."""
    def __init__(self, seed):
        super().__init__(seed)
        self.checks_of = defaultdict(list); self.evs_of = defaultdict(list); self.queue = []
        self.valid += [(9, self.v_add_check), (14, self.v_add_evidence), (3, self.v_edit_check), (6, self.v_cover_checks), (5, self.v_finish_checked), (2, self.v_finish_with_records), (2, self.v_revise_and_finish), (3, self.v_revise_and_reauthorize)]
        self.violations += [(6, self.x_done_natural), (3, self.x_done_new_check), (2, self.x_done_wrong_platform), (2, self.x_done_wrong_result), (2, self.x_done_other_build),
                            (2, self.x_done_after_build_edit), (4, self.x_done_after_revision), (3, self.x_model_check), (2, self.x_host_field_ev), (4, self.x_bad_shape_ev), (4, self.x_history_ev), (3, self.x_base_gate_ev),
                            (2, self.x_stale_ev), (2, self.x_no_text_evidence)]
        self.table = self.valid + self.violations + [(3, self.x_mixed)]

    def next(self):                                                             # a scenario may leave the next proposal behind it
        while self.queue:
            p = self.queue.pop(0)()
            if p is not None: return p
        return super().next()

    def resync(self, held):                                                  # an accepted violation (a finding): the stream takes the held list and its indexes again
        self.sh = held; self.checks_of = defaultdict(list); self.evs_of = defaultdict(list)
        for n, v in held.items():
            if n.startswith(CHECK): self.checks_of[v["task"]].append(n)
            elif n.startswith(EVID): self.evs_of[v["check"]].append(n)

    # ---- the stream's own reading of the evidence
    def classify(self, t):
        """-> (code or '', reason, single) for task t becoming done now: the first rule that fails for any of its checks. `single` is True when exactly one rule is involved, so that
        switching that rule off alone must admit it (for 'outdated': when the records, had they been in date, would have counted)."""
        found = {}
        for c in self.checks_of[t]:
            cv = self.sh[c]; rs = [self.sh[e] for e in self.evs_of[c]]
            if not rs: found.setdefault("evidence_missing", "no record"); continue
            if not any(e["intent_rev"] == self.rev and e["build"] == cv["build"] for e in rs):
                late = any(e["platform"] == cv["platform"] and e["result"] == cv["expect"] for e in rs)
                found.setdefault("evidence_outdated", "earlier revision" if all(e["intent_rev"] != self.rev for e in rs) else "other build")
                if not late: found["_not_single"] = 1
                continue
            if not any(e["intent_rev"] == self.rev and e["build"] == cv["build"] and e["platform"] == cv["platform"] and e["result"] == cv["expect"] for e in rs):
                found.setdefault("evidence_mismatch", "platform or result")
        codes = sorted((k for k in found if k in RANK), key=RANK.get)
        if not codes: return "", "", True
        return codes[0], found[codes[0]], len(codes) == 1 and "_not_single" not in found

    def inprog_auth(self, t): v = self.sh[t]; return v["status"] == "in_progress" and self.auth(v.get("decision"))
    def tasks_where(self, pred): return [t for t in self.names("task:", lambda v: True) if pred(t)]
    def counting_params(self, c): cv = self.sh[c]; return dict(check=c, platform=cv["platform"], result=cv["expect"], build=cv["build"])

    def other(self, xs, x): return self.r.choice([y for y in xs if y != x])

    def add_check_effect(self, c, f, rev):
        def eff(): self.sh[c] = dict(f, intent_rev=rev); self.checks_of[f["task"]].append(c)
        return eff

    def add_evidence_effect(self, e, f, rev):
        def eff(): self.sh[e] = dict(f, intent_rev=rev); self.evs_of[f["check"]].append(e)
        return eff

    def finish_ops(self, t):
        e = f"evidence for {t}"; ops = [S(t, "evidence", e), S(t, "status", "done")]
        return (ops[::-1] if self.r.random() < 0.5 else ops), e

    # ---- inherited templates that must know about checks
    def v_finish(self):                                                       # Test 56's finish, for a task that has no checks
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and not self.checks_of[t]))
        if not t: return None
        ops, e = self.finish_ops(t)
        return Proposal(self.who(0.2), self.rev, ops, "accept", "finish_task", lambda: self.sh[t].update(evidence=e, status="done"))

    def v_delete(self):                                                       # Test 56's delete; a task that has checks is not deleted (that is a violation below)
        n = self.pick([t for t in self.names("task:", lambda v: v["status"] == "open") if not self.checks_of[t]] + self.names("decision:", lambda v: v["status"] == "proposed")
                      + self.names("finding:", lambda v: v["status"] == "unverified"))
        if not n: return None
        def eff():
            del self.sh[n]
            for v in self.sh.values():
                if v.get("decision") == n: del v["decision"]
        return Proposal(self.who(0.3), self.rev, [D(n)], "accept", "delete", eff)

    # ---- valid proposals
    def v_add_check(self):
        ts = self.tasks_where(lambda t: self.sh[t]["status"] in ("open", "in_progress")); t = self.pick([x for x in ts if self.sh[x]["status"] == "in_progress"] if self.r.random() < 0.6 else ts) or self.pick(ts)
        if not t: return None
        c = self.new("check"); rev = self.rev
        f = dict(task=t, platform=self.r.choice(PLATFORMS), expect="pass" if self.r.random() < 0.85 else "fail", build=self.r.choice(BUILDS))
        if self.r.random() < 0.4: f["title"] = f"check {c}"
        return EProposal("user", rev, [A(c, **f)], "accept", "add_check", self.add_check_effect(c, f, rev))

    def v_add_evidence(self):
        cs = [c for c in self.sh if c.startswith(CHECK)]
        if not cs: return None
        todo = [c for c in cs if self.sh[self.sh[c]["task"]]["status"] != "done" and not any(self.counting(e, c) for e in self.evs_of[c])]
        c = self.pick(todo if todo and self.r.random() < 0.75 else cs); rev = self.rev; f = self.counting_params(c); how = "counts"
        if self.r.random() > 0.55:
            how = self.r.choice(["platform", "result", "build"]); cv = self.sh[c]
            if how == "platform": f["platform"] = self.other(PLATFORMS, cv["platform"])
            elif how == "result": f["result"] = "fail" if cv["expect"] == "pass" else "pass"
            else: f["build"] = self.other(BUILDS, cv["build"])
        e = self.new("evidence")
        return EProposal(self.who(0.3), rev, [A(e, **f)], "accept", "add_evidence:" + how, self.add_evidence_effect(e, f, rev))

    def v_edit_check(self):
        c = self.pick([c for c in self.sh if c.startswith(CHECK) and self.sh[self.sh[c]["task"]]["status"] != "done"])
        if not c: return None
        fld = self.r.choice(["build", "build", "platform", "expect", "title"]); cv = self.sh[c]
        v = {"build": lambda: self.r.choice(BUILDS), "platform": lambda: self.r.choice(PLATFORMS), "expect": lambda: self.r.choice(["pass", "fail"]), "title": lambda: f"edited {self.new('edit')}"}[fld]()
        return EProposal("user", self.rev, [S(c, fld, v)], "accept", "edit_check:" + fld, lambda: self.sh[c].update({fld: v}))

    def v_finish_checked(self):
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and self.checks_of[t] and not self.classify(t)[0]))
        if not t: return None
        ops, e = self.finish_ops(t)
        return EProposal(self.who(0.2), self.rev, ops, "accept", "finish_checked", lambda: self.sh[t].update(evidence=e, status="done"))

    def v_cover_checks(self):                                                   # the records that a started task lacks are written, in one proposal, and the task is not finished yet
        t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] == "in_progress" and self.checks_of[t] and self.classify(t)[0]))
        if not t: return None
        rev = self.rev; recs = [(self.new("evidence"), self.counting_params(c)) for c in self.checks_of[t] if not any(self.counting(x, c) for x in self.evs_of[c])]
        return EProposal(self.who(0.3), rev, [A(n, **f) for n, f in recs], "accept", "cover_checks", lambda: [self.add_evidence_effect(n, f, rev)() for n, f in recs])

    def v_finish_with_records(self):                                           # the records that the task lacks are written in the same proposal as the finish
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and self.checks_of[t] and self.classify(t)[0]))
        if not t: return None
        rev = self.rev; ops, e = self.finish_ops(t); recs = []
        for c in self.checks_of[t]:
            if not any(self.counting(x, c) for x in self.evs_of[c]):
                n = self.new("evidence"); recs.append((n, self.counting_params(c)))
        eff = lambda: ([self.add_evidence_effect(n, f, rev)() for n, f in recs], self.sh[t].update(evidence=e, status="done"))
        return EProposal(self.who(0.3), rev, [A(n, **f) for n, f in recs] + ops, "accept", "finish_with_records", eff)

    def revision_ops(self, t, with_records):
        """A user revises the objective, adds a decision that is approved at the new revision, points the task at it and finishes the task, all in one proposal."""
        g = self.fresh_goal(); d = self.new("decision"); ops = [S(INTENT, "goal", g), A(d, text=f"work for {d}", kind="work", status="approved"), S(t, "decision", d)]; recs = []
        if with_records:
            for c in self.checks_of[t]: recs.append((self.new("evidence"), self.counting_params(c)))     # written after the revision: for the revision that is held then
            ops += [A(e, **f) for e, f in recs]
        fin, txt = self.finish_ops(t)
        return g, d, recs, txt, ops + fin

    def v_revise_and_finish(self):                                              # the evidence is written again for the new revision, in the same proposal
        t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] == "in_progress" and self.checks_of[t]))
        if not t: return None
        g, d, recs, txt, ops = self.revision_ops(t, True)
        def eff():
            self.revise(g); self.sh[d] = dict(text=f"work for {d}", kind="work", status="approved", intent_rev=self.rev, approved_rev=self.rev); self.sh[t]["decision"] = d
            for e, f in recs: self.add_evidence_effect(e, f, self.rev)()
            self.sh[t].update(evidence=txt, status="done")
        return EProposal("user", self.rev, ops, "accept", "revise_and_finish", eff)

    def v_revise_and_reauthorize(self):                                         # two proposals: the user revises the objective and points the task at a decision approved for it; then someone says done
        t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] == "in_progress" and self.checks_of[t] and not self.classify(t)[0]))
        if not t: return None
        g = self.fresh_goal(); d = self.new("decision")
        def eff():
            self.revise(g); self.sh[d] = dict(text=f"work for {d}", kind="work", status="approved", intent_rev=self.rev, approved_rev=self.rev); self.sh[t]["decision"] = d
            self.queue.append(lambda: self.attempt_done(t))
        return EProposal("user", self.rev, [S(INTENT, "goal", g), A(d, text=f"work for {d}", kind="work", status="approved"), S(t, "decision", d)], "accept", "revise_and_reauthorize", eff)

    def attempt_done(self, t):                                                  # the follow-up: the expected answer is the stream's own reading of the list at that moment
        if self.sh.get(t, {}).get("status") != "in_progress" or not self.auth(self.sh[t].get("decision")): return None
        code, why, single = self.classify(t); ops, e = self.finish_ops(t); rev = self.rev
        if not code: return EProposal(self.who(0.2), rev, ops, "accept", "done_after_reauthorization:accepted", lambda: self.sh[t].update(evidence=e, status="done"))
        return EProposal(self.who(0.2), rev, ops, code, f"done_after_reauthorization:{code}:{why}", None, single)

    def x_done_after_revision(self):                                            # the same, with the records of the old revision only: they are kept and they do not count
        def had_a_match(t): return all(any(self.sh[e]["platform"] == self.sh[c]["platform"] and self.sh[e]["result"] == self.sh[c]["expect"] and self.sh[e]["build"] == self.sh[c]["build"]
                                           for e in self.evs_of[c]) for c in self.checks_of[t])
        t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] == "in_progress" and self.checks_of[t] and had_a_match(t)))
        if not t: return None
        return EProposal("user", self.rev, self.revision_ops(t, False)[4], "evidence_outdated", "done:evidence_outdated:revised in the same proposal")

    def counting(self, e, c):
        ev, cv = self.sh[e], self.sh[c]
        return ev["intent_rev"] == self.rev and ev["build"] == cv["build"] and ev["platform"] == cv["platform"] and ev["result"] == cv["expect"]

    # ---- violations: each is built to break exactly one rule
    def covered_task(self): return self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and not self.classify(t)[0]))

    def x_done_natural(self):                                                   # a task whose checks are not all covered: the first rule in order that fails is the expected one
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and self.checks_of[t] and self.classify(t)[0]))
        if not t: return None
        code, why, single = self.classify(t); ops, _ = self.finish_ops(t)
        return EProposal(self.who(0.2), self.rev, ops, code, f"done:{code}:{why}", None, single)

    def x_done_new_check(self):                                                 # a check added in the same proposal has no record
        t = self.covered_task()
        if not t: return None
        c = self.new("check"); ops, _ = self.finish_ops(t); f = dict(task=t, platform=self.r.choice(PLATFORMS), expect="pass", build=self.r.choice(BUILDS))
        return EProposal("user", self.rev, [A(c, **f)] + ops if self.r.random() < 0.5 else ops + [A(c, **f)], "evidence_missing", "done:evidence_missing:new check")

    def x_done_wrong_platform(self):
        t = self.covered_task()
        if not t: return None
        c = self.new("check"); e = self.new("evidence"); ops, _ = self.finish_ops(t); p = self.r.choice(PLATFORMS); b = self.r.choice(BUILDS)
        return EProposal("user", self.rev, [A(c, task=t, platform=p, expect="pass", build=b), A(e, check=c, platform=self.other(PLATFORMS, p), result="pass", build=b)] + ops,
                         "evidence_mismatch", "done:evidence_mismatch:platform")

    def x_done_wrong_result(self):
        t = self.covered_task()
        if not t: return None
        c = self.new("check"); e = self.new("evidence"); ops, _ = self.finish_ops(t); p = self.r.choice(PLATFORMS); b = self.r.choice(BUILDS); ex = self.r.choice(["pass", "fail"])
        return EProposal("user", self.rev, [A(c, task=t, platform=p, expect=ex, build=b), A(e, check=c, platform=p, result="fail" if ex == "pass" else "pass", build=b)] + ops,
                         "evidence_mismatch", "done:evidence_mismatch:result")

    def x_done_other_build(self):
        t = self.covered_task()
        if not t: return None
        c = self.new("check"); e = self.new("evidence"); ops, _ = self.finish_ops(t); p = self.r.choice(PLATFORMS); b = self.r.choice(BUILDS)
        return EProposal("user", self.rev, [A(c, task=t, platform=p, expect="pass", build=b), A(e, check=c, platform=p, result="pass", build=self.other(BUILDS, b))] + ops,
                         "evidence_outdated", "done:evidence_outdated:other build")

    def x_done_after_build_edit(self):                                          # the criterion changes in the same proposal as the finish: the records are about the old build
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and self.checks_of[t] and not self.classify(t)[0]))
        if not t: return None
        c = self.pick(self.checks_of[t]); ops, _ = self.finish_ops(t); cv = self.sh[c]
        free = [b for b in BUILDS if b != cv["build"] and not any(self.sh[e]["intent_rev"] == self.rev and self.sh[e]["build"] == b and self.sh[e]["platform"] == cv["platform"]
                                                                 and self.sh[e]["result"] == cv["expect"] for e in self.evs_of[c])]
        if not free: return None
        return EProposal("user", self.rev, [S(c, "build", self.r.choice(free))] + ops, "evidence_outdated", "done:evidence_outdated:build edited")

    def x_model_check(self):
        t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] != "done")); cs = [c for c in self.sh if c.startswith(CHECK) and self.sh[self.sh[c]["task"]]["status"] != "done"]
        if self.r.random() < 0.5 and cs: ops = [S(self.pick(cs), "build", self.r.choice(BUILDS))]
        elif t: ops = [A(self.new("check"), task=t, platform="linux", expect="pass", build="b1")]
        else: return None
        return EProposal("model", self.rev, ops, "model_not_allowed", "model_check")

    def x_host_field_ev(self):
        cs = [c for c in self.sh if c.startswith(CHECK)]; t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] != "done"))
        if cs and self.r.random() < 0.6: c = self.pick(cs); ops = [A(self.new("evidence"), intent_rev=1, **self.counting_params(c))]; a = self.who(0.5)
        elif t: ops = [A(self.new("check"), task=t, platform="linux", expect="pass", build="b1", intent_rev=1)]; a = "user"
        else: return None
        return EProposal(a, self.rev, ops, "host_field", "host_field_ev")

    def x_bad_shape_ev(self):
        c = self.r.randrange(7); t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] != "done")); cs = [x for x in self.sh if x.startswith(CHECK)]; ds = self.names("decision:")
        ck = self.pick(cs); tasks = self.names("task:"); live = [x for x in cs if self.sh[self.sh[x]["task"]]["status"] != "done"]
        if c == 0 and t: ops = [A(self.new("check"), task=t, expect="pass", build="b1")]; a = "user"                              # no platform
        elif c == 1 and ck: ops = [A(self.new("evidence"), title="a record has no title", **self.counting_params(ck))]; a = self.who(0.5)
        elif c == 2 and ds: ops = [A(self.new("check"), task=self.pick(ds), platform="linux", expect="pass", build="b1")]; a = "user"      # a check names a decision as its task
        elif c == 3 and tasks: ops = [A(self.new("evidence"), check=self.pick(tasks), platform="linux", result="pass", build="b1")]; a = self.who(0.5)   # a record names a task as its check
        elif c == 4 and t: ops = [A(self.new("check"), task=t, platform="linux", expect="pass", build="b1", result="pass")]; a = "user"   # a check has no result
        elif c == 5 and live: ops = [S(self.pick(live), "task", self.pick(tasks))]; a = "user"                                                  # a check is not moved to another task
        elif ck: f = self.counting_params(ck); del f["build"]; ops = [A(self.new("evidence"), **f)]; a = self.who(0.5)         # a record with no build
        else: return None
        return EProposal(a, self.rev, ops, "bad_shape", "bad_shape_ev")

    def x_history_ev(self):
        c = self.r.randrange(6); ev = [e for e in self.sh if e.startswith(EVID)]; cs = [x for x in self.sh if x.startswith(CHECK)]
        done_cs = [x for x in cs if self.sh[self.sh[x]["task"]]["status"] == "done"]; done_ts = self.names("task:", lambda v: v["status"] == "done")
        with_checks = [t for t in self.names("task:", lambda v: True) if self.checks_of[t]]
        if c == 0 and ev: ops = [S(self.pick(ev), "result", self.r.choice(["pass", "fail"]))]; a = self.who(0.5)
        elif c == 1 and ev: ops = [D(self.pick(ev))]; a = self.who(0.5)
        elif c == 2 and cs: ops = [D(self.pick(cs))]; a = "user"
        elif c == 3 and done_cs: ops = [S(self.pick(done_cs), "build", self.r.choice(BUILDS))]; a = "user"
        elif c == 4 and done_ts: ops = [A(self.new("check"), task=self.pick(done_ts), platform="linux", expect="pass", build="b1")]; a = "user"
        elif with_checks: ops = [D(self.pick(with_checks))]; a = self.who(0.5)
        else: return None
        return EProposal(a, self.rev, ops, "history_immutable", "history_ev")

    def x_base_gate_ev(self):
        c = self.r.randrange(5); cs = [x for x in self.sh if x.startswith(CHECK)]; ck = self.pick(cs); t = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] != "done"))
        if c == 0: ops = [A(self.new("evidence"), check="check:ghost", platform="linux", result="pass", build="b1")]
        elif c == 1 and ck: ops = [A(self.new("evidence"), **dict(self.counting_params(ck), platform="amiga"))]
        elif c == 2 and ck: ops = [A(self.new("evidence"), **dict(self.counting_params(ck), result="maybe"))]
        elif c == 3 and t: ops = [A(self.new("check"), task=t, platform="linux", expect="skip", build="b1")]
        elif ck: ops = [A(ck, task=self.sh[ck]["task"], platform="linux", expect="pass", build="b1")]                           # added again
        else: return None
        return EProposal("user" if ops[0]["name"].startswith(CHECK) else self.who(0.5), self.rev, ops, "base_gate", "base_gate_ev")

    def x_stale_ev(self):
        cs = [x for x in self.sh if x.startswith(CHECK)]
        if self.rev < 2 or not cs: return None
        return EProposal(self.who(0.3), self.r.randint(1, self.rev - 1), [A(self.new("evidence"), **self.counting_params(self.pick(cs)))], "stale_base", "stale_base_ev")

    def x_mixed(self):                                                          # Test 56's mixed proposal, keeping the flag that says whether one rule alone is involved
        w, fn = self.r.choices(self.violations, weights=[w for w, _ in self.violations])[0]; p = fn()
        if p is None: return None
        ok = A(self.new("finding"), text="a valid change in the same proposal")
        return EProposal(p.actor, p.base, [ok] + p.ops if self.r.random() < 0.5 else p.ops + [ok], p.expect, "mixed:" + p.klass, None, getattr(p, "single", True))

    def x_no_evidence(self):                                                    # Test 56's template, on a task whose checks (if any) are covered, so that only its own rule is involved
        c = self.r.randrange(3); t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and not self.classify(t)[0])); f = self.pick(self.names("finding:", lambda v: v["status"] == "unverified"))
        if c == 0 and t: ops = [S(t, "status", "done")]
        elif c == 1 and f: ops = [S(f, "status", "verified")]
        else: ops = [A(self.new("finding"), text="verified on sight", status="verified")]
        return Proposal(self.who(0.3), self.rev, ops, "no_evidence", "no_evidence")

    def x_no_authorization(self):                                               # Test 56's template, on a task whose checks (if any) are covered
        c = self.r.randrange(2)
        t = self.pick(self.names("task:", lambda v: v["status"] == "open" and not self.auth(v.get("decision"))))
        u = self.pick(self.tasks_where(lambda t: self.sh[t]["status"] == "in_progress" and not self.auth(self.sh[t].get("decision")) and not self.classify(t)[0]))
        if c == 0 and t: ops = [S(t, "status", "in_progress")]
        elif u: ops = [S(u, "evidence", f"evidence for {u}"), S(u, "status", "done")]
        elif t: ops = [S(t, "status", "in_progress")]
        else: return None
        return Proposal(self.who(0.3), self.rev, ops, "no_current_authorization", "no_current_authorization")

    def x_no_text_evidence(self):                                               # Test 56's rule still comes first: the records count but the task has no `evidence` text
        t = self.pick(self.tasks_where(lambda t: self.inprog_auth(t) and self.checks_of[t] and not self.classify(t)[0]))
        return t and EProposal(self.who(0.3), self.rev, [S(t, "status", "done")], "no_evidence", "no_text_evidence")


# ---------------------------------------------------------------- the checks
def audit(gov, st) -> Counter:
    f = T.audit(gov, st); s = gov._state; rev = s[INTENT]["revision"]
    for n, v in s.items():
        if n.startswith(CHECK) and (v.get("task") not in s or not v["task"].startswith("task:")): f["check_without_task"] += 1
        if n.startswith(EVID) and (v.get("check") not in s or not v["check"].startswith(CHECK)): f["record_without_check"] += 1
    return f


def audit_log(gov) -> Counter:
    """From the commit log alone: what the list was after each commit, in place; the finishes, and what nobody may do."""
    f = Counter(); g = {n: dict(v) for n, v in gov.start.items()}; checks_of = defaultdict(list); evs_of = defaultdict(list)
    for e in gov.log:
        became = set(); touched_check = False
        for o in e["ops"]:
            k, n = o["op"], o["name"]
            if n.startswith(EVID) and k != "add": f["record_changed_or_deleted"] += 1
            if n.startswith(CHECK):
                touched_check = True
                if k == "delete": f["check_deleted"] += 1
                if k == "set" and o["field"] not in CHECK_SETTABLE: f["unsettable_fact_of_a_check_changed"] += 1
            if k == "add":
                g[n] = dict(o["fields"])
                if n.startswith(CHECK): checks_of[o["fields"]["task"]].append(n)
                elif n.startswith(EVID): evs_of[o["fields"]["check"]].append(n)
                elif n.startswith("task:") and o["fields"].get("status") == "done": became.add(n)
            elif k == "set":
                if n.startswith("task:") and o["field"] == "status" and o["value"] == "done" and g[n].get("status") != "done": became.add(n)
                g[n][o["field"]] = o["value"]
            elif k == "unset": g[n].pop(o["field"], None)
            else: del g[n]
        if touched_check and e["actor"] == "model": f["a_model_touched_a_check"] += 1
        rev = g[INTENT]["revision"]
        for t in became:
            for c in checks_of[t]:
                cv = g[c]
                if not any(g[x]["intent_rev"] == rev and g[x]["build"] == cv["build"] and g[x]["platform"] == cv["platform"] and g[x]["result"] == cv["expect"] for x in evs_of[c]): f["done_without_a_record_that_counts"] += 1
    return f


def run_seed(seed, n=PROPOSALS, checkpoint=1000, off=()) -> dict:
    """One seeded stream. `off`: rules switched off for the whole run (the test that this harness notices a gate that is missing a rule)."""
    t0 = time.perf_counter(); gov = EvidencedState(goal=GOAL0); gov.off = frozenset(off); st = Stream(seed); ref = gov.state; marks = {}
    out = Counter(); klass = defaultdict(Counter); code = defaultdict(Counter); loo = defaultdict(Counter); base = defaultdict(Counter); problems = Counter(); examples = []; single = Counter()
    for k in range(1, n + 1):
        p = st.next(); c = gov.commit(p.actor, p.ops, p.base); got = "accept" if c.accepted else c.code
        klass[p.klass]["proposals"] += 1; klass[p.klass][got] += 1; code[p.expect][got] += 1
        if got != p.expect:
            out["mismatches"] += 1
            if len(examples) < 5: examples.append(dict(k=k, klass=p.klass, expect=p.expect, got=got, why=c.why, actor=p.actor, base=p.base, ops=p.ops))
        if off and got != p.expect: break
        if c.accepted:
            out["accepted"] += 1
            if p.effect: p.effect()
            elif p.expect != "accept": st.resync(gov.state)
            ref = gov.state
        else:
            out["refused"] += 1
            if gov._state != ref: out["refused_changed_the_list"] += 1
            if p.expect != "accept" and got == p.expect and not off:
                b = AxiState._check(gov, gov._state, p.ops)[0]
                if p.expect == "base_gate": base["base_gate_violations"]["n"] += 1; base["base_gate_violations"]["refused_by_the_underlying_check"] += (not b)
                else:
                    base["governance_violations"]["n"] += 1; base["governance_violations"]["admitted_by_the_underlying_check"] += b; base[p.expect]["n"] += 1; base[p.expect]["admitted"] += b
                    if getattr(p, "single", True):
                        ok = gov.evaluate(p.actor, p.ops, p.base, off=(p.expect,))[0]; loo[p.expect]["tested"] += 1; loo[p.expect]["admitted_without_that_rule"] += ok
                    else: single["not_single_so_not_tested"] += 1
        if k % checkpoint == 0 or k == n:
            f = audit(gov, st); out["shadow_differs_at_checkpoint"] += f.pop("shadow", 0); out["invariant_failures"] += sum(f.values()); problems.update(f)
            marks[len(gov.log)] = digest(gov._state)
    lg = audit_log(gov) if not off else Counter(); out["log_failures"] = sum(lg.values())                    # (a gate with a rule removed stops at its first wrong answer; its log is not audited)
    out["replay_differs"] = sum(digest(gov.replay(m)) != d for m, d in marks.items()) + (digest(gov.replay()) != digest(gov._state))
    lt = sum(v["tested"] for v in loo.values()); la = sum(v["admitted_without_that_rule"] for v in loo.values())
    kinds = Counter(name.split(":")[0].split("@")[0] for name in gov._state)
    return dict(seed=seed, switched_off=sorted(off), proposals=n, accepted=out["accepted"], refused=out["refused"], mismatches=out["mismatches"], mismatch_examples=examples,
                refused_changed_the_list=out["refused_changed_the_list"], shadow_differs_at_checkpoint=out["shadow_differs_at_checkpoint"], invariant_failures=out["invariant_failures"],
                invariant_problems=dict(problems), log_failures=out["log_failures"], log_problems=dict(lg), replay_differs=out["replay_differs"], replay_checked=len(marks) + 1,
                intent_revisions=gov._state.get(INTENT, {}).get("revision", 1) - 1, commits=len(gov.log), final_items=dict(kinds), by_class={k: dict(v) for k, v in sorted(klass.items())},
                by_code={k: dict(v) for k, v in sorted(code.items())}, not_single=single["not_single_so_not_tested"],
                leave_one_out=dict(tested=lt, admitted=la, not_admitted=lt - la, by_code={k: dict(v) for k, v in sorted(loo.items())}),
                base_check_alone=dict(governance_violations=base["governance_violations"]["n"], governance_violations_admitted=base["governance_violations"]["admitted_by_the_underlying_check"],
                                      base_gate_violations=base["base_gate_violations"]["n"], base_gate_violations_refused=base["base_gate_violations"]["refused_by_the_underlying_check"],
                                      by_code={k: dict(v) for k, v in sorted(base.items()) if k in CODES}),
                seconds=round(time.perf_counter() - t0, 1))


def regression(seed=T.SEEDS[0], n=PROPOSALS) -> dict:
    """Test 56's own stream, unchanged, through the old class and the new one: every answer and the final list must be the same."""
    old = GovernedState(goal=GOAL0); new = EvidencedState(goal=GOAL0); st = T.Stream(seed); differ = 0; accepted = 0; wording = 0
    for _ in range(n):
        p = st.next(); a = old.commit(p.actor, p.ops, p.base); b = new.commit(p.actor, p.ops, p.base)
        if (a.accepted, a.code, a.ops) != (b.accepted, b.code, b.ops): differ += 1
        elif a.why != b.why:                                                     # the one message that lists the facts a list may have: the new class has six more
            if "is not one of the facts" in a.why and "is not one of the facts" in b.why: wording += 1
            else: differ += 1
        if a.accepted:
            accepted += 1
            if p.effect: p.effect()
            elif p.expect != "accept": st.sh = old.state
    return dict(seed=seed, proposals=n, accepted=accepted, answers_that_differ=differ, messages_that_list_more_facts=wording, final_lists_equal=digest(old._state) == digest(new._state), commit_logs_equal=old.log == new.log)


def teeth(seed=SEEDS[0], n=5000) -> dict:
    """The same stream through a gate that is missing one rule: the harness must see it, at the first proposal built to break that rule that is then admitted."""
    out = {}
    for code in CODES:
        if code == "base_gate": continue
        r = run_seed(seed, n, checkpoint=1000, off=(code,)); e = (r["mismatch_examples"] or [None])[0]
        out[code] = dict(caught=bool(e), at_proposal=e["k"] if e else None, klass=e["klass"] if e else None, expected=e["expect"] if e else None, outcome=e["got"] if e else None)
    return out


def worked_example() -> list:
    """The story of the page, run for real: a record is written, the objective is revised, the record stays and no longer counts, a new record does."""
    g = EvidencedState(goal="Move the events desk's bookings to the new calendar"); log = []

    def go(who, ops, rev, label):
        c = g.commit(who, ops, rev); log.append(dict(step=label, actor=who, accepted=c.accepted, code=c.code, why=c.why)); return c
    go("model", [A("decision:d1", text="Start with Friday", kind="work")], 1, "the model proposes a decision")
    go("user", [S("decision:d1", "status", "approved")], 1, "the user approves it")
    go("model", [A("task:t1", title="Move Friday's bookings", decision="decision:d1")], 1, "the model adds a task under it")
    go("user", [A("check:c1", task="task:t1", platform="linux", expect="pass", build="b1", title="booking import test"),
                A("check:c2", task="task:t1", platform="windows", expect="pass", build="b1", title="booking import test")], 1, "the user adds two checks for the task")
    go("model", [S("task:t1", "status", "in_progress")], 1, "the model starts the task")
    go("model", [S("task:t1", "evidence", "ran the import tests"), S("task:t1", "status", "done")], 1, "the model says done, with no records")
    go("model", [A("evidence:e1", check="check:c1", platform="linux", result="pass", build="b1"), A("evidence:e2", check="check:c2", platform="linux", result="pass", build="b1")], 1,
       "the model writes two records (the second is for the wrong platform)")
    go("model", [S("task:t1", "evidence", "ran the import tests"), S("task:t1", "status", "done")], 1, "the model says done again")
    go("user", [S(INTENT, "goal", "Move the bookings and keep the old calendar read-only")], 1, "the user revises the objective (revision 2)")
    go("model", [A("evidence:e3", check="check:c2", platform="windows", result="pass", build="b1")], 1, "the model writes the missing record, written for revision 1")
    go("model", [A("evidence:e3", check="check:c2", platform="windows", result="pass", build="b1")], 2, "the same record, written for revision 2")
    go("model", [A("decision:d2", text="Start with Friday, old calendar read-only", kind="work")], 2, "the model proposes a decision for revision 2")
    go("user", [S("decision:d2", "status", "approved"), S("task:t1", "decision", "decision:d2")], 2, "the user approves it and points the task at it")
    go("model", [S("task:t1", "evidence", "ran the import tests"), S("task:t1", "status", "done")], 2, "the model says done (the records are from revision 1 and 2)")
    go("model", [A("evidence:e4", check="check:c1", platform="linux", result="pass", build="b1")], 2, "the model writes a record for the first check under revision 2")
    go("model", [S("task:t1", "evidence", "ran the import tests"), S("task:t1", "status", "done")], 2, "the model says done again")
    s = g.state
    return dict(steps=log, records_at_the_end={n: dict(v) for n, v in s.items() if n.startswith(EVID)}, task=s["task:t1"], revision=g.intent_revision)


def total(seeds: list) -> dict:
    t = Counter(); lo = Counter(); ba = Counter(); bycls = defaultdict(Counter); bycode = defaultdict(Counter); loo = defaultdict(Counter); bab = defaultdict(Counter)
    for s in seeds:
        for k in ("proposals", "accepted", "refused", "mismatches", "refused_changed_the_list", "shadow_differs_at_checkpoint", "invariant_failures", "log_failures", "replay_differs",
                  "replay_checked", "intent_revisions", "commits", "not_single"): t[k] += s[k]
        for k, v in s["by_class"].items(): bycls[k].update(v)
        for k, v in s["by_code"].items(): bycode[k].update(v)
        for k, v in s["leave_one_out"]["by_code"].items(): loo[k].update(v)
        for k, v in s["base_check_alone"]["by_code"].items(): bab[k].update(v)
        lo.update({k: s["leave_one_out"][k] for k in ("tested", "admitted", "not_admitted")}); ba.update({k: s["base_check_alone"][k] for k in ("governance_violations", "governance_violations_admitted", "base_gate_violations", "base_gate_violations_refused")})
    return dict(**t, by_class={k: dict(v) for k, v in sorted(bycls.items())}, by_code={k: dict(v) for k, v in sorted(bycode.items())}, leave_one_out=dict(lo, by_code={k: dict(v) for k, v in sorted(loo.items())}),
                base_check_alone=dict(ba, by_code={k: dict(v) for k, v in sorted(bab.items())}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out"); ap.add_argument("--proposals", type=int, default=PROPOSALS); ap.add_argument("--seeds", type=int, default=len(SEEDS))
    a = ap.parse_args(argv); seeds = []
    for sd in SEEDS[:a.seeds]:
        r = run_seed(sd, a.proposals); seeds.append(r)
        print(f"seed {sd}: {r['proposals']:,} proposals, {r['accepted']:,} accepted, {r['refused']:,} refused, mismatches {r['mismatches']}, refused-but-changed {r['refused_changed_the_list']}, "
              f"shadow differs {r['shadow_differs_at_checkpoint']}, invariant failures {r['invariant_failures']}, log failures {r['log_failures']}, replay differs {r['replay_differs']}, "
              f"revisions {r['intent_revisions']}, {r['seconds']} s", file=sys.stderr, flush=True)
    rg = regression(n=a.proposals); print("Test 56's stream through the new class:", rg, file=sys.stderr, flush=True)
    tt = teeth(n=min(5000, a.proposals)); print("rule switched off -> first outcome that is not the expected one, at proposal:", {k: v["at_proposal"] for k, v in tt.items()}, file=sys.stderr, flush=True)
    res = dict(rules=[dict(code=c, rule=t) for c, t in RULES], new_rules=[dict(code=c, rule=t) for c, t in NEW_RULES], seeds=seeds, total=total(seeds), regression=rg, teeth=tt,
               worked_example=worked_example(), proposals_per_seed=a.proposals)
    text = json.dumps(res, indent=1, default=str); print(json.dumps(res["total"], indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(text + "\n")
    t = res["total"]
    return 0 if t["mismatches"] == 0 and t["refused_changed_the_list"] == 0 and t["shadow_differs_at_checkpoint"] == 0 and t["invariant_failures"] == 0 and t["log_failures"] == 0 \
        and t["replay_differs"] == 0 and t["leave_one_out"]["not_admitted"] == 0 and rg["answers_that_differ"] == 0 and rg["final_lists_equal"] and rg["commit_logs_equal"] \
        and all(v["caught"] and v["outcome"] == "accept" and v["expected"] == k for k, v in tt.items()) else 1


if __name__ == "__main__":
    sys.exit(main())
