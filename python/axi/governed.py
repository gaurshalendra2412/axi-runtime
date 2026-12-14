"""Who proposed a change, which revision of the intent it was written for, and what evidence backs it: the same commit for a user and for a model. Standard library only.

AXI is a layer on the host side, for the company that runs the model; the architecture is Rajnish Choubey's. `axi/easy.py` holds a list of named items, the model proposes
changes, a deterministic check admits or refuses them all or nothing. This file adds, as a subclass and without touching `easy.py`, the checks of a task list that has an
objective: every change is a PROPOSAL carrying who made it (`user` or `model`) and the revision of the intent it was written against; the host admits it only if it passes the
underlying check and then the rules below. A user's edit and a model's proposal go through the same `commit`, with different authority.

    gov = GovernedState(goal="Move the events desk's bookings to the new calendar")
    gov.commit("model", [{"op": "add", "name": "decision:d1", "fields": {"text": "Start with Friday", "kind": "work"}}], intent_rev=1).accepted      # True: a model may propose
    gov.commit("model", [{"op": "set", "name": "decision:d1", "field": "status", "value": "approved"}], intent_rev=1).code                              # 'model_not_allowed'
    gov.commit("user",  [{"op": "set", "name": "decision:d1", "field": "status", "value": "approved"}], intent_rev=1).accepted                          # True: approved at revision 1
    gov.commit("user",  [{"op": "set", "name": "intent", "field": "goal", "value": "Move to the new calendar, Fridays first"}], intent_rev=1).accepted # True: revision 2, intent@1 kept

A model reached through `step()` is the actor `model` (the AxiState loop is unchanged: a refused reply is sent back with the reason and asked again); `commit` is the call for everything else.

The items. `intent` (the current objective: goal, revision, status). `intent@N`: the earlier revisions, written by the host when a user revises the goal, never changed. `task:*`
(open, in_progress, done; facts title, decision, evidence), `decision:*` (proposed, approved, rejected; facts text, kind), `finding:*` (unverified, verified; facts text, evidence).
The host stamps `intent_rev` on every item it is added to (the revision it was proposed against) and `approved_rev` on a decision when it is approved.

The rules, in the order they are applied (the first that fails refuses the whole proposal, and nothing is changed):
"""
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from axi.easy import AxiState

INTENT = "intent"
HOST_FACTS = ("revision", "intent_rev", "approved_rev", "superseded_by")
KINDS = {
    "task:":     dict(start="open", statuses=("open", "in_progress", "done"), terminal=("done",), facts=("title", "status", "evidence", "decision", "intent_rev")),
    "decision:": dict(start="proposed", statuses=("proposed", "approved", "rejected"), terminal=("approved", "rejected"), facts=("text", "kind", "status", "intent_rev", "approved_rev")),
    "finding:":  dict(start="unverified", statuses=("unverified", "verified"), terminal=("verified",), facts=("text", "status", "evidence", "intent_rev")),
}
FIELDS = {"goal": str, "title": str, "text": str, "evidence": str, "decision": str, "kind": ["work", "intent_revision"],
          "status": ["active", "superseded", "open", "in_progress", "done", "proposed", "approved", "rejected", "unverified", "verified"],
          "revision": range(1, 100001), "intent_rev": range(1, 100001), "approved_rev": range(1, 100001), "superseded_by": range(2, 100002)}

RULES = (
    ("stale_base", "A proposal says which revision of the intent it was written for. If the held intent has moved on (or is not there yet), it is refused."),
    ("base_gate", "The underlying check of AxiState: a value must be an allowed one, an item must be there to be changed and must not be there to be added, a reference must name an item that is there."),
    ("history_immutable", "The earlier revisions of the intent (intent@1, intent@2, ...) are written by the host and nobody changes or deletes them; nobody deletes the intent itself. A done task, a verified "
                          "finding and an approved or rejected decision are records: nobody changes or deletes them (a user may revoke an approval by setting it to rejected)."),
    ("host_field", "revision, intent_rev, approved_rev and superseded_by are written by the host. A proposal that names one of them is refused, and so is one that sets the status of the intent."),
    ("bad_shape", "Each kind of item has its own facts and its own statuses (a task is open, in_progress or done; a decision is proposed, approved or rejected; a finding is unverified or verified)."),
    ("model_not_allowed", "Only a user may change the goal of the intent, set a decision to approved or rejected, add a decision that is not proposed, or change the decision a task rests on once the task has started."),
    ("stale_proposal", "A decision is approved only if it was proposed against the revision of the intent that is held now."),
    ("no_evidence", "A task becomes done and a finding becomes verified only with evidence attached (in the same proposal or already there)."),
    ("no_current_authorization", "A task moves to in_progress or done only if the decision it rests on is approved and was approved at the revision held after the proposal. An approval given under an earlier revision is on record and no longer authorizes."),
)
CODES = tuple(c for c, _ in RULES)
__doc__ += "\n".join(f"  {i + 1}. {c}: {t}" for i, (c, t) in enumerate(RULES)) + "\n"


def _no_model(messages):
    raise RuntimeError("this GovernedState was built without a model: use commit(), or pass chat=")


def digest(state: Dict[str, dict]) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _family(name: str) -> Optional[str]:
    if name == INTENT: return "intent"
    if name.startswith("intent@"): return "past"
    for p in KINDS:
        if name.startswith(p): return p
    return None


@dataclass
class Commit:
    accepted: bool
    code: str                  # "" when accepted, otherwise one of CODES
    why: str
    ops: list                  # the operations as applied (canonical values, the host's stamps and the intent archive included); [] when refused
    intent_rev: int            # the revision the proposal was written against


class GovernedState(AxiState):
    def __init__(self, chat=None, state: Optional[Dict[str, dict]] = None, goal: Optional[str] = None, about: str = "a task list under a stated objective", max_reasks: int = 2, **kw):
        if state is None:
            if goal is None: raise ValueError("give the goal of the intent, or a saved state that holds the intent")
            state = {INTENT: dict(goal=goal, revision=1, status="active")}
        elif INTENT not in state: raise ValueError("a saved state must hold the item 'intent'")
        super().__init__(chat or _no_model, state=state, about=about, fields=FIELDS, refs=("decision",), max_reasks=max_reasks, **kw)
        self.off = frozenset()                      # rules switched off, for the test that each violation breaks exactly the rule it was built to break
        self._ctx: Tuple[str, Optional[int]] = ("model", None)
        self._code = ""
        self.start = self.state; self.log: List[dict] = []

    @property
    def intent_revision(self) -> int: return self._state[INTENT]["revision"]

    def authorized(self, decision: Optional[str]) -> bool:
        """True when the decision is approved and was approved at the revision held now."""
        d = self._state.get(decision or "")
        return bool(d) and d.get("status") == "approved" and d.get("approved_rev") == self.intent_revision

    # ---------------------------------------------------------------- the entry points
    def commit(self, actor: str, ops: list, intent_rev: int) -> Commit:
        """One proposal by `actor` ('user' or 'model'), written against revision `intent_rev` of the intent. All or nothing."""
        if actor not in ("user", "model"): raise ValueError("the actor is 'user' or 'model'")
        with self._lock:
            self._ctx = (actor, intent_rev)
            try:
                ok, why, norm, _ = self._check(self._state, ops); code = "" if ok else self._code
                if ok: self._state = self._apply(self._state, norm)
            finally: self._ctx = ("model", None)
        return Commit(ok, code, "" if ok else why.split(": ", 1)[-1], norm if ok else [], intent_rev)

    def evaluate(self, actor: str, ops: list, intent_rev: Optional[int], off=()) -> Tuple[bool, str, str]:
        """What the check would say, with the rules in `off` switched off. Changes nothing."""
        with self._lock:
            was = self.off; self._ctx, self.off = (actor, intent_rev), was | frozenset(off)
            try: ok, why, _, _ = self._check(self._state, ops); return ok, ("" if ok else self._code), ("" if ok else why)
            finally: self._ctx, self.off = ("model", None), was

    def replay(self, upto: Optional[int] = None) -> Dict[str, dict]:
        """The state after the first `upto` commits (all of them by default), rebuilt from the starting state and the commit log alone."""
        g = {n: dict(v) for n, v in self.start.items()}
        for e in self.log[:upto]:
            for o in e["ops"]:
                if o["op"] == "add": g[o["name"]] = dict(o["fields"])
                elif o["op"] == "set": g[o["name"]][o["field"]] = o["value"]
                elif o["op"] == "unset": g[o["name"]].pop(o["field"], None)
                else: del g[o["name"]]
        return g

    # ---------------------------------------------------------------- AxiState's two hooks (easy.py is unchanged)
    def _apply(self, state, norm_ops):
        after = AxiState._apply(state, norm_ops); actor, base = self._ctx
        self.log.append(dict(seq=len(self.log) + 1, actor=actor, intent_rev=base if base is not None else state[INTENT]["revision"], ops=norm_ops))
        return after

    def _check(self, state, ops):
        actor, base = self._ctx
        ok, code, why, norm, rep = self._govern(state, ops, actor, base)
        self._code = code
        return ok, ("" if ok else f"{code}: {why}"), norm, rep

    # ---------------------------------------------------------------- the rules
    def _govern(self, state, ops, actor, base):
        off = self.off

        def deny(code, why):
            return None if code in off else (False, code, why, [], [])

        rev = state[INTENT]["revision"]
        if base is not None and base != rev:
            d = deny("stale_base", f"written against revision {base} of the intent; the held revision is {rev}")
            if d: return d
        ok, why, norm, _ = AxiState._check(self, state, ops)                      # values, items, references, all or nothing
        if not ok: return False, "base_gate", why, [], []
        main = [o for o in norm if o["op"] != "unset"]                            # one entry per proposed op, canonical values
        cur = {n: dict(v) for n, v in state.items()}; out: list = []; before: Dict[str, Optional[str]] = {}

        def seen(name): before.setdefault(name, cur[name].get("status") if name in cur else None)
        def now(): return cur[INTENT]["revision"] if INTENT in cur else rev                    # the revision as this proposal has left it so far

        for i, o in enumerate(main):
            k, name = o["op"], o["name"]; fam = _family(name); at = f"op {i + 1}: '{name}'"
            if fam is None: return False, "base_gate", f"op {i + 1}: '{name}' is not an allowed item name", [], []
            if fam in ("intent", "past"):
                if k == "add" or k == "delete" or fam == "past":
                    d = deny("history_immutable", f"{at} is the intent or one of its earlier revisions; only the host writes them and nothing deletes them")
                    if d: return d
                    seen(name); out.append(o)                                      # only reached with the rule switched off
                    if k == "add": cur[name] = dict(o["fields"])
                    elif k == "set": cur[name][o["field"]] = o["value"]
                    else: cur.pop(name, None)
                    continue
                f = o["field"]                                                     # a set on the intent
                if f in HOST_FACTS or f == "status":
                    d = deny("host_field", f"{at}: '{f}' is written by the host")
                    if d: return d
                if f != "goal":
                    d = deny("bad_shape", f"{at} has no fact '{f}' to set (only 'goal')")
                    if d: return d
                if actor != "user":
                    d = deny("model_not_allowed", f"{at}: only a user changes the goal of the intent")
                    if d: return d
                if o["value"] == cur[INTENT]["goal"]: continue                      # the same goal: no revision
                old = cur[INTENT]; r = old["revision"]; arch = f"intent@{r}"
                out += [dict(op="add", name=arch, fields=dict(goal=old["goal"], revision=r, status="superseded", superseded_by=r + 1)),
                        dict(op="set", name=INTENT, field="goal", value=o["value"]), dict(op="set", name=INTENT, field="revision", value=r + 1)]
                cur[arch] = dict(goal=old["goal"], revision=r, status="superseded", superseded_by=r + 1); cur[INTENT] = dict(old, goal=o["value"], revision=r + 1); continue
            K = KINDS[fam]
            if k == "add":
                f = dict(o["fields"]); st = f.get("status", K["start"])
                for host in (x for x in f if x in HOST_FACTS):
                    d = deny("host_field", f"{at}: '{host}' is written by the host")
                    if d: return d
                for x in f:
                    if x not in K["facts"]:
                        d = deny("bad_shape", f"{at}: a {fam[:-1]} has no fact '{x}'")
                        if d: return d
                if st not in K["statuses"]:
                    d = deny("bad_shape", f"{at}: a {fam[:-1]} is never '{st}'")
                    if d: return d
                if fam == "decision:" and st != "proposed" and actor != "user":
                    d = deny("model_not_allowed", f"{at}: only a user adds a decision that is {st}")
                    if d: return d
                f["status"] = st; f["intent_rev"] = now()
                if fam == "decision:" and st == "approved": f["approved_rev"] = now()
                seen(name); cur[name] = f; out.append(dict(op="add", name=name, fields=f)); continue
            item = cur[name]; was = state[name]["status"] if name in state else None   # a set or a delete on a task, decision or finding; a record is what it was before this proposal began
            revoke = k == "set" and fam == "decision:" and was == "approved" and o["field"] == "status" and o["value"] == "rejected" and actor == "user"
            if was in K["terminal"] and not revoke:
                d = deny("history_immutable", f"{at} is {was}, which is on record; nobody changes or deletes it")
                if d: return d
            seen(name)
            if k == "delete": del cur[name]; out.append(o); continue
            f, v = o["field"], o["value"]
            if f in HOST_FACTS:
                d = deny("host_field", f"{at}: '{f}' is written by the host")
                if d: return d
            if f not in K["facts"] or (f == "status" and v not in K["statuses"]):
                d = deny("bad_shape", f"{at}: a {fam[:-1]} has no fact '{f}'" if f not in K["facts"] else f"{at}: a {fam[:-1]} is never '{v}'")
                if d: return d
            if fam == "decision:" and f == "status":
                if actor != "user":
                    d = deny("model_not_allowed", f"{at}: only a user sets a decision to {v}")
                    if d: return d
                if v == "approved" and item["intent_rev"] != now():
                    d = deny("stale_proposal", f"{at} was proposed against revision {item['intent_rev']}; the held revision is {now()}")
                    if d: return d
            if fam == "task:" and f == "decision" and item["status"] != "open" and actor != "user":
                d = deny("model_not_allowed", f"{at} has started: only a user changes the decision it rests on")
                if d: return d
            item[f] = v; out.append(o)
            if fam == "decision:" and f == "status" and v == "approved": item["approved_rev"] = now(); out.append(dict(op="set", name=name, field="approved_rev", value=item["approved_rev"]))
        r_end = now()
        for name, was in before.items():                                            # what the proposal leaves behind
            fam = _family(name)
            if name not in cur or fam not in KINDS: continue
            it = cur[name]; st = it.get("status")
            if st in ("done", "verified") and st != was and not it.get("evidence"):
                d = deny("no_evidence", f"'{name}' cannot become {st} without evidence")
                if d: return d
        for name, was in before.items():
            if name in cur and _family(name) == "task:" and cur[name].get("status") in ("in_progress", "done") and cur[name]["status"] != was:
                dn = cur[name].get("decision"); dd = cur.get(dn or "")
                if not (dd and dd.get("status") == "approved" and dd.get("approved_rev") == r_end):
                    d = deny("no_current_authorization", f"'{name}' cannot move to {cur[name]['status']}: its decision {dn!r} is not approved at revision {r_end}")
                    if d: return d
        ok, why, norm2, rep2 = AxiState._check(self, state, out)                    # the host's own stamps pass the same check
        if not ok: return False, "base_gate", "the host's own operations were refused (a bug): " + why, [], []
        return True, "", "", norm2, rep2
