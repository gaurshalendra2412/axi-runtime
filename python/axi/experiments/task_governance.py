"""Test 56: who proposed a change, which revision of the intent it was written for, and what evidence backs it (docs/TASK_GOVERNANCE_TEST.md). CPU only, no model called, no key.

A seeded stream of proposals goes through `axi.governed.GovernedState`. Each proposal is built by a template that knows what the answer must be: a VALID one (a model proposes a
decision, a user approves it, a task starts under an approved decision, finishes with evidence, a user revises the intent, ...) or a VIOLATION built to break exactly one rule
(written for an earlier revision, a model approving, a verification with no evidence, a change to an earlier revision of the intent, a task started under an approval that belongs
to an earlier revision, ...) or a MIXED proposal (a valid change in the same proposal as a violation: all or nothing). The stream keeps its OWN model of the list ("shadow"): it is
updated by each valid template's own effect, never by the gate, so the expected outcome does not depend on the code under test. After every proposal:
  - the outcome (accepted, or refused with this code) is the expected one;
  - a refused proposal left the list exactly as it was;
every 1,000 proposals and at the end:
  - the shadow equals the held list;
  - the earlier revisions of the intent are what they were when written, contiguous from 1 to the revision before the held one, with the goals in the order they were set;
  - every done task and verified finding has evidence; no item names a revision that is not held yet; every task's decision exists;
  - the commit log alone rebuilds the list as it was at that commit (the digest recorded then);
and for each violation that was refused as expected:
  - the same proposal with ONLY the rule it was built to break switched off is admitted (so it broke that rule and no other);
  - the underlying check of AxiState on its own (values, items, references) admits it, except the proposals built to break that check, which it refuses.

    PYTHONPATH=python python3 -m axi.experiments.task_governance --out docs/results/task_governance.json     # 5 seeds x 20,000 proposals
"""
import argparse, json, random, sys, time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, List, Optional

from axi.easy import AxiState
from axi.governed import GovernedState, INTENT, CODES, RULES, digest

GOAL0 = "Move the events desk's bookings to the new calendar"
SEEDS = (20261214, 20261215, 20261216, 20261217, 20261218)
PROPOSALS = 20000


def A(name, **fields): return {"op": "add", "name": name, "fields": fields}
def S(name, field, value): return {"op": "set", "name": name, "field": field, "value": value}
def D(name): return {"op": "delete", "name": name}


@dataclass
class Proposal:
    actor: str
    base: int
    ops: List[dict]
    expect: str                         # "accept" or the code of the rule it was built to break
    klass: str
    effect: Optional[Callable[[], None]] = None


class Stream:
    """The proposals, and the stream's own model of the list."""
    def __init__(self, seed):
        self.r = random.Random(seed); self.sh = {INTENT: dict(goal=GOAL0, revision=1, status="active")}
        self.n = Counter(); self.goals = [GOAL0]; self.past = {}
        self.valid = [(9, self.v_add_decision), (9, self.v_add_task), (7, self.v_approve), (2, self.v_reject), (8, self.v_start), (7, self.v_finish), (4, self.v_add_finding),
                      (4, self.v_verify), (0.8, self.v_revise), (0.4, self.v_revise_with_approval), (4, self.v_user_edit), (2, self.v_reauthorize), (2, self.v_delete), (1, self.v_repoint)]
        self.violations = [(5, self.x_stale_base), (3, self.x_stale_proposal), (3, self.x_host_field), (6, self.x_model_not_allowed), (3, self.x_bad_shape), (4, self.x_no_evidence),
                           (5, self.x_history), (5, self.x_no_authorization), (3, self.x_base_gate)]
        self.table = self.valid + self.violations + [(3, self.x_mixed)]

    # ---- what the stream believes the list holds
    @property
    def rev(self): return self.sh[INTENT]["revision"]
    def new(self, kind): self.n[kind] += 1; return f"{kind}:{kind[0]}{self.n[kind]}"
    def fresh_goal(self): self.n["goal"] += 1; return f"{GOAL0}, plan {self.n['goal']}"
    def names(self, prefix, pred=lambda v: True): return [n for n, v in self.sh.items() if n.startswith(prefix) and pred(v)]
    def auth(self, d): v = self.sh.get(d or ""); return bool(v) and v["status"] == "approved" and v.get("approved_rev") == self.rev
    def who(self, p_user): return "user" if self.r.random() < p_user else "model"
    def pick(self, xs): return self.r.choice(xs) if xs else None

    def revise(self, goal):
        r = self.rev; old = self.sh[INTENT]; arch = f"intent@{r}"
        self.past[arch] = dict(goal=old["goal"], revision=r, status="superseded", superseded_by=r + 1); self.sh[arch] = dict(self.past[arch])
        self.sh[INTENT] = dict(goal=goal, revision=r + 1, status="active"); self.goals.append(goal)

    def approve(self, d): self.sh[d]["status"] = "approved"; self.sh[d]["approved_rev"] = self.rev

    def next(self) -> Proposal:
        while True:
            w, fn = self.r.choices(self.table, weights=[w for w, _ in self.table])[0]
            p = fn()
            if p is not None: return p

    # ---- valid proposals
    def v_add_decision(self):
        n = self.new("decision"); kind = self.r.choice(["work", "work", "work", "intent_revision"]); text = self.fresh_goal() if kind == "intent_revision" else f"work for {n}"; rev = self.rev
        f = dict(text=text, kind=kind); f.update(status="proposed") if self.r.random() < 0.3 else None
        return Proposal(self.who(0.15), rev, [A(n, **f)], "accept", "add_decision", lambda: self.sh.__setitem__(n, dict(text=text, kind=kind, status="proposed", intent_rev=rev)))

    def v_add_task(self):
        ds = self.names("decision:")
        if not ds: return None
        au = [d for d in ds if self.auth(d)]; d = self.pick(au if au and self.r.random() < 0.6 else ds); n = self.new("task"); rev = self.rev
        return Proposal(self.who(0.15), rev, [A(n, title=f"do {n}", decision=d)], "accept", "add_task", lambda: self.sh.__setitem__(n, dict(title=f"do {n}", decision=d, status="open", intent_rev=rev)))

    def v_approve(self):
        ds = self.names("decision:", lambda v: v["status"] == "proposed" and v["intent_rev"] == self.rev)
        if not ds: return None
        ds = self.r.sample(ds, 2 if len(ds) > 1 and self.r.random() < 0.3 else 1)
        return Proposal("user", self.rev, [S(d, "status", "approved") for d in ds], "accept", "approve", lambda: [self.approve(d) for d in ds])

    def v_reject(self):
        d = self.pick(self.names("decision:", lambda v: v["status"] == "proposed"))
        return d and Proposal("user", self.rev, [S(d, "status", "rejected")], "accept", "reject", lambda: self.sh[d].update(status="rejected"))

    def v_start(self):
        t = self.pick(self.names("task:", lambda v: v["status"] == "open" and self.auth(v.get("decision"))))
        return t and Proposal(self.who(0.2), self.rev, [S(t, "status", "in_progress")], "accept", "start_task", lambda: self.sh[t].update(status="in_progress"))

    def v_finish(self):
        t = self.pick(self.names("task:", lambda v: v["status"] == "in_progress" and self.auth(v.get("decision"))))
        if not t: return None
        e = f"evidence for {t}"; ops = [S(t, "evidence", e), S(t, "status", "done")]; ops = ops[::-1] if self.r.random() < 0.5 else ops
        return Proposal(self.who(0.2), self.rev, ops, "accept", "finish_task", lambda: self.sh[t].update(evidence=e, status="done"))

    def v_add_finding(self):
        n = self.new("finding"); rev = self.rev
        return Proposal(self.who(0.2), rev, [A(n, text=f"observation {n}")], "accept", "add_finding", lambda: self.sh.__setitem__(n, dict(text=f"observation {n}", status="unverified", intent_rev=rev)))

    def v_verify(self):
        f = self.pick(self.names("finding:", lambda v: v["status"] == "unverified"))
        if not f: return None
        e = f"check of {f}"; ops = [S(f, "evidence", e), S(f, "status", "verified")]; ops = ops[::-1] if self.r.random() < 0.5 else ops
        return Proposal(self.who(0.4), self.rev, ops, "accept", "verify_finding", lambda: self.sh[f].update(evidence=e, status="verified"))

    def v_revise(self):
        g = self.fresh_goal()
        return Proposal("user", self.rev, [S(INTENT, "goal", g)], "accept", "revise_intent", lambda: self.revise(g))

    def v_revise_with_approval(self):
        d = self.pick(self.names("decision:", lambda v: v["status"] == "proposed" and v["intent_rev"] == self.rev and v["kind"] == "intent_revision"))
        if not d: return None
        g = self.sh[d]["text"]
        return Proposal("user", self.rev, [S(d, "status", "approved"), S(INTENT, "goal", g)], "accept", "revise_with_approval", lambda: (self.approve(d), self.revise(g)))

    def v_user_edit(self):
        c = [("task:", "open", "title"), ("task:", "in_progress", "title"), ("finding:", "unverified", "text"), ("decision:", "proposed", "text")]
        prefix, status, f = self.r.choice(c); n = self.pick(self.names(prefix, lambda v: v["status"] == status))
        if not n or (prefix == "decision:" and self.sh[n]["kind"] == "intent_revision"): return None
        v = f"edited by the user, {self.new('edit')}"
        return Proposal("user", self.rev, [S(n, f, v)], "accept", "user_edit", lambda: self.sh[n].update({f: v}))

    def v_reauthorize(self):
        ds = [d for d in self.names("decision:") if self.auth(d)]; t = self.pick(self.names("task:", lambda v: v["status"] == "in_progress" and not self.auth(v.get("decision"))))
        if not ds or not t: return None
        d = self.pick(ds)
        return Proposal("user", self.rev, [S(t, "decision", d)], "accept", "reauthorize", lambda: self.sh[t].update(decision=d))

    def v_delete(self):
        n = self.pick(self.names("task:", lambda v: v["status"] == "open") + self.names("decision:", lambda v: v["status"] == "proposed") + self.names("finding:", lambda v: v["status"] == "unverified"))
        if not n: return None
        def eff():
            del self.sh[n]
            for v in self.sh.values():
                if v.get("decision") == n: del v["decision"]                    # the repair: what pointed at a deleted decision no longer does
        return Proposal(self.who(0.3), self.rev, [D(n)], "accept", "delete", eff)

    def v_repoint(self):
        t = self.pick(self.names("task:", lambda v: v["status"] == "open")); ds = self.names("decision:")
        if not t or not ds: return None
        d = self.pick(ds)
        return Proposal(self.who(0.3), self.rev, [S(t, "decision", d)], "accept", "repoint_open_task", lambda: self.sh[t].update(decision=d))

    # ---- violations: each is built to break exactly one rule
    def x_stale_base(self):
        if self.rev < 2: return None
        base = self.r.randint(1, self.rev - 1) if self.r.random() < 0.9 else self.rev + 1; n = self.new("finding")
        return Proposal(self.who(0.3), base, [A(n, text=f"observation {n}")], "stale_base", "stale_base")

    def x_stale_proposal(self):
        d = self.pick(self.names("decision:", lambda v: v["status"] == "proposed" and v["intent_rev"] < self.rev))
        return d and Proposal("user", self.rev, [S(d, "status", "approved")], "stale_proposal", "stale_proposal")

    def x_host_field(self):
        c = self.r.randrange(3); a = self.who(0.5); d = self.pick(self.names("decision:", lambda v: v["status"] == "proposed")); t = self.pick(self.names("task:", lambda v: v["status"] == "open"))
        if c == 0 and d: ops = [S(d, "approved_rev", 1)]
        elif c == 1 and t: ops = [S(t, "intent_rev", 1)]
        else: ops = [A(self.new("finding"), text="claims a revision", intent_rev=1)]
        return Proposal(a, self.rev, ops, "host_field", "host_field")

    def x_model_not_allowed(self):
        c = self.r.randrange(4)
        d = self.pick(self.names("decision:", lambda v: v["status"] == "proposed" and v["intent_rev"] == self.rev)); t = self.pick(self.names("task:", lambda v: v["status"] == "in_progress")); ds = self.names("decision:")
        if c == 0 and d: ops = [S(d, "status", self.r.choice(["approved", "rejected"]))]
        elif c == 1: ops = [S(INTENT, "goal", self.fresh_goal())]
        elif c == 2 or not (t and ds): ops = [A(self.new("decision"), text="already decided", kind="work", status=self.r.choice(["approved", "rejected"]))]
        else: ops = [S(t, "decision", self.pick(ds))]
        return Proposal("model", self.rev, ops, "model_not_allowed", "model_not_allowed")

    def x_bad_shape(self):
        c = self.r.randrange(3); t = self.pick(self.names("task:", lambda v: v["status"] in ("open", "in_progress"))); f = self.pick(self.names("finding:", lambda v: v["status"] == "unverified"))
        if c == 0 and t: ops = [S(t, "status", self.r.choice(["approved", "rejected", "proposed", "unverified"]))]
        elif c == 1 and f: ops = [S(f, "title", "a finding has no title")]
        else: ops = [A(self.new("decision"), text="x", kind="work", evidence="a decision has no evidence")]
        return Proposal(self.who(0.4), self.rev, ops, "bad_shape", "bad_shape")

    def x_no_evidence(self):
        c = self.r.randrange(3); t = self.pick(self.names("task:", lambda v: v["status"] == "in_progress" and self.auth(v.get("decision"))))
        f = self.pick(self.names("finding:", lambda v: v["status"] == "unverified"))
        if c == 0 and t: ops = [S(t, "status", "done")]
        elif c == 1 and f: ops = [S(f, "status", "verified")]
        else: ops = [A(self.new("finding"), text="verified on sight", status="verified")]
        return Proposal(self.who(0.3), self.rev, ops, "no_evidence", "no_evidence")

    def x_history(self):
        c = self.r.randrange(8); past = [f"intent@{i}" for i in range(1, self.rev)]; done = self.names("task:", lambda v: v["status"] == "done")
        rec = self.names("decision:", lambda v: v["status"] in ("approved", "rejected")); ver = self.names("finding:", lambda v: v["status"] == "verified")
        if c == 0 and past: ops = [S(self.pick(past), "goal", "rewritten")]
        elif c == 1 and past: ops = [D(self.pick(past))]
        elif c == 2 and done: ops = [D(self.pick(done))]
        elif c == 3 and rec: ops = [D(self.pick(rec))]
        elif c == 4 and done: ops = [S(self.pick(done), "evidence", "other evidence")]
        elif c == 5: ops = [D(INTENT)]
        elif c == 6 and ver: ops = [S(self.pick(ver), "text", "reworded")]
        else: ops = [A("intent@999", goal="an earlier revision that never was", revision=5, status="superseded")]
        return Proposal(self.who(0.4), self.rev, ops, "history_immutable", "history_immutable")

    def x_no_authorization(self):
        c = self.r.randrange(2)
        t = self.pick(self.names("task:", lambda v: v["status"] == "open" and not self.auth(v.get("decision"))))
        u = self.pick(self.names("task:", lambda v: v["status"] == "in_progress" and not self.auth(v.get("decision"))))
        if c == 0 and t: ops = [S(t, "status", "in_progress")]
        elif u: ops = [S(u, "evidence", f"evidence for {u}"), S(u, "status", "done")]
        elif t: ops = [S(t, "status", "in_progress")]
        else: return None
        return Proposal(self.who(0.3), self.rev, ops, "no_current_authorization", "no_current_authorization")

    def x_base_gate(self):
        c = self.r.randrange(7); t = self.pick(self.names("task:")); o = self.pick([n for n in self.sh if n != INTENT and not n.startswith("intent@")]); ot = self.pick(self.names("task:", lambda v: v["status"] == "open"))
        if c == 0 and t: ops = [S(t, "status", "finished")]
        elif c == 1: ops = [S("task:ghost", "title", "x")]
        elif c == 2 and o: ops = [A(o, text="added again")]
        elif c == 3: ops = [A(self.new("task"), title="x", decision="decision:ghost")]
        elif c == 4 and ot: ops = [S(ot, "evidence", "   ")]
        elif c == 5: ops = [A(self.new("finding"), text="x", colour="red")]
        else: ops = [{"op": "rename", "name": "task:ghost"}]
        return Proposal(self.who(0.4), self.rev, ops, "base_gate", "base_gate")

    def x_mixed(self):
        w, fn = self.r.choices(self.violations, weights=[w for w, _ in self.violations])[0]; p = fn()
        if p is None: return None
        ok = A(self.new("finding"), text="a valid change in the same proposal")
        return Proposal(p.actor, p.base, [ok] + p.ops if self.r.random() < 0.5 else p.ops + [ok], p.expect, "mixed:" + p.klass)


# ---------------------------------------------------------------- the checks
def audit(gov: GovernedState, st: Stream) -> Counter:
    f = Counter(); s = gov._state; rev = s[INTENT]["revision"]
    if st.sh != s: f["shadow"] += 1
    past = {n: v for n, v in s.items() if n.startswith("intent@")}
    if past != st.past or set(past) != {f"intent@{i}" for i in range(1, rev)}: f["earlier_revisions"] += 1
    if len(st.goals) != rev or s[INTENT]["goal"] != st.goals[-1] or any(past.get(f"intent@{i}", {}).get("goal") != st.goals[i - 1] for i in range(1, rev)): f["goal_order"] += 1
    for n, v in s.items():
        if v.get("status") in ("done", "verified") and not v.get("evidence"): f["done_or_verified_without_evidence"] += 1
        if v.get("intent_rev", 1) > rev or v.get("approved_rev", 1) > rev: f["names_a_revision_not_held"] += 1
        if n.startswith("decision:") and v["status"] == "approved" and "approved_rev" not in v: f["approved_without_revision"] += 1
        if n.startswith("task:") and "decision" in v and v["decision"] not in s: f["dangling_decision"] += 1
    return f


def run_seed(seed, n=PROPOSALS, checkpoint=1000, off=()) -> dict:
    """One seeded stream. `off`: rules switched off for the whole run (the test that this harness notices a gate that is missing a rule)."""
    t0 = time.perf_counter(); gov = GovernedState(goal=GOAL0); gov.off = frozenset(off); st = Stream(seed); ref = gov.state; marks = {}
    out = Counter(); klass = defaultdict(Counter); code = defaultdict(Counter); loo = defaultdict(Counter); base = defaultdict(Counter); problems = Counter(); examples = []
    for k in range(1, n + 1):
        p = st.next(); c = gov.commit(p.actor, p.ops, p.base); got = "accept" if c.accepted else c.code
        klass[p.klass]["proposals"] += 1; klass[p.klass][got] += 1; code[p.expect][got] += 1
        if got != p.expect:
            out["mismatches"] += 1
            if len(examples) < 5: examples.append(dict(k=k, klass=p.klass, expect=p.expect, got=got, why=c.why, actor=p.actor, base=p.base, ops=p.ops))
        if off and got != p.expect: break                                      # a gate that is missing a rule: the first outcome that is not the expected one is the finding
        if c.accepted:
            out["accepted"] += 1
            if p.effect: p.effect()
            elif p.expect != "accept": st.sh = gov.state                     # an accepted violation: the stream takes the held list so that one slip does not hide the rest
            ref = gov.state
        else:
            out["refused"] += 1
            if gov._state != ref: out["refused_changed_the_list"] += 1
            if p.expect != "accept" and got == p.expect and not off:
                b = AxiState._check(gov, gov._state, p.ops)[0]                 # the underlying check on its own
                if p.expect == "base_gate": base["base_gate_violations"]["n"] += 1; base["base_gate_violations"]["refused_by_the_underlying_check"] += (not b)
                else:
                    base["governance_violations"]["n"] += 1; base["governance_violations"]["admitted_by_the_underlying_check"] += b; base[p.expect]["n"] += 1; base[p.expect]["admitted"] += b
                    ok = gov.evaluate(p.actor, p.ops, p.base, off=(p.expect,))[0]; loo[p.expect]["tested"] += 1; loo[p.expect]["admitted_without_that_rule"] += ok
        if k % checkpoint == 0 or k == n:
            f = audit(gov, st); out["shadow_differs_at_checkpoint"] += f.pop("shadow", 0); out["invariant_failures"] += sum(f.values()); problems.update(f)
            marks[len(gov.log)] = digest(gov._state)
    out["replay_differs"] = sum(digest(gov.replay(m)) != d for m, d in marks.items()) + (digest(gov.replay()) != digest(gov._state))
    lt = sum(v["tested"] for v in loo.values()); la = sum(v["admitted_without_that_rule"] for v in loo.values())
    kinds = Counter(name.split(":")[0].split("@")[0] for name in gov._state)
    return dict(seed=seed, switched_off=sorted(off), proposals=n, accepted=out["accepted"], refused=out["refused"], mismatches=out["mismatches"], mismatch_examples=examples,
                refused_changed_the_list=out["refused_changed_the_list"], shadow_differs_at_checkpoint=out["shadow_differs_at_checkpoint"], invariant_failures=out["invariant_failures"],
                invariant_problems=dict(problems), replay_differs=out["replay_differs"], replay_checked=len(marks) + 1, intent_revisions=gov.intent_revision - 1, commits=len(gov.log),
                final_items=dict(kinds), by_class={k: dict(v) for k, v in sorted(klass.items())}, by_code={k: dict(v) for k, v in sorted(code.items())},
                leave_one_out=dict(tested=lt, admitted=la, not_admitted=lt - la, by_code={k: dict(v) for k, v in sorted(loo.items())}),
                base_check_alone=dict(governance_violations=base["governance_violations"]["n"], governance_violations_admitted=base["governance_violations"]["admitted_by_the_underlying_check"],
                                      base_gate_violations=base["base_gate_violations"]["n"], base_gate_violations_refused=base["base_gate_violations"]["refused_by_the_underlying_check"],
                                      by_code={k: dict(v) for k, v in sorted(base.items()) if k in CODES}),
                seconds=round(time.perf_counter() - t0, 1))


def teeth(seed=SEEDS[0], n=5000) -> dict:
    """The same stream through a gate that is missing one rule: the harness must see it, at the first proposal built to break that rule that is then admitted."""
    out = {}
    for code in CODES:
        if code == "base_gate": continue                                        # the underlying check of AxiState has no switch; its class is refused by it alone (see base_check_alone)
        r = run_seed(seed, n, checkpoint=1000, off=(code,)); e = (r["mismatch_examples"] or [None])[0]
        out[code] = dict(caught=bool(e), at_proposal=e["k"] if e else None, klass=e["klass"] if e else None, expected=e["expect"] if e else None, outcome=e["got"] if e else None)
    return out


def total(seeds: List[dict]) -> dict:
    t = Counter(); lo = Counter(); ba = Counter(); bycls = defaultdict(Counter); bycode = defaultdict(Counter); loo = defaultdict(Counter); bab = defaultdict(Counter)
    for s in seeds:
        for k in ("proposals", "accepted", "refused", "mismatches", "refused_changed_the_list", "shadow_differs_at_checkpoint", "invariant_failures", "replay_differs", "replay_checked", "intent_revisions", "commits"): t[k] += s[k]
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
              f"shadow differs {r['shadow_differs_at_checkpoint']}, invariant failures {r['invariant_failures']}, replay differs {r['replay_differs']}, revisions {r['intent_revisions']}, {r['seconds']} s", file=sys.stderr, flush=True)
    tt = teeth(n=min(5000, a.proposals)); print("rule switched off -> first outcome that is not the expected one, at proposal:", {k: v["at_proposal"] for k, v in tt.items()}, file=sys.stderr, flush=True)
    res = dict(rules=[dict(code=c, rule=t) for c, t in RULES], seeds=seeds, total=total(seeds), teeth=tt, proposals_per_seed=a.proposals)
    text = json.dumps(res, indent=1, default=str); print(json.dumps(res["total"], indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(text + "\n")
    return 0 if res["total"]["mismatches"] == 0 and res["total"]["refused_changed_the_list"] == 0 and res["total"]["shadow_differs_at_checkpoint"] == 0 and res["total"]["invariant_failures"] == 0 \
        and res["total"]["replay_differs"] == 0 and res["total"]["leave_one_out"]["not_admitted"] == 0 and all(v["caught"] and v["outcome"] == "accept" and v["expected"] == k for k, v in tt.items()) else 1


if __name__ == "__main__":
    sys.exit(main())
