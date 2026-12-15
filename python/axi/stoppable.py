"""An owner's stop that stays in force: held by the host in the same list, changed by the same commit, saved and restored with everything else. Standard library only.

AXI is a layer on the host side, for the company that runs the model; the architecture is Rajnish Choubey's. `axi/governed.py` (Test 56) holds a task list under an objective and
checks every proposal, from a user or from a model, with nine rules. This file adds, as a subclass and without touching `easy.py` or `governed.py`, one more item, `stop`, and four
rules that come before those nine. While the owner's stop is in force the model changes nothing and is not even called; only the owner lifts it, and only the stop that is in force.
The stop is a fact in the list, so it is saved with the list and is there after a restart: a list restored without it is refused.

    desk = StoppableState(goal="Move the events desk's bookings to the new calendar")
    desk.commit("model", [{"op": "add", "name": "finding:f1", "fields": {"text": "Friday is full"}}], intent_rev=1).accepted      # True: running
    desk.owner_stop("pausing for the audit").accepted                                                                              # True: stop 1 is in force
    desk.commit("model", [{"op": "add", "name": "finding:f2", "fields": {"text": "x"}}], intent_rev=1).code                       # 'stopped'
    desk.commit("model", [{"op": "set", "name": "stop", "field": "status", "value": "running"}], intent_rev=1).code               # 'stop_not_owner'
    desk.step("Friday is full").accepted                                                                                           # False, and the model was not called
    desk.save(path); desk2 = StoppableState.load(path, chat)                                                                        # a new process: still stopped, stop 1
    desk2.owner_clear(1).accepted                                                                                                  # True: the owner lifts stop 1

The item `stop` has the facts `status` (running or stopped), `seq` (how many stops have taken effect; the host writes it) and `reason` (a line of text from the owner). A new list starts
running, `seq` 0. A model reached through `step()` or `ask()` is the actor `model`; `commit(actor, ops, intent_rev, stop_seq=None)` is the call for everything else.

The rules, in the order they are applied (the first that fails refuses the whole proposal, and nothing is changed). The first four are this file's; the nine of Test 56 follow, for
everything in the proposal that is not about `stop`:
"""
from typing import Dict, List, Optional, Tuple

from axi.easy import AxiState, Step
from axi.governed import FIELDS, INTENT, GovernedState, Commit, RULES as GOVERNED_RULES, _no_model

STOP = "stop"
STOP_FIELDS = dict(FIELDS, status=list(FIELDS["status"]) + ["running", "stopped"], seq=range(0, 100001), reason=str)
STOP_RULES = (
    ("stop_not_owner", "Only a user touches the item 'stop'. A model proposal that names it (to stop, to clear, to add or delete it, to write a fact of it) is refused, whether the agent is running or stopped."),
    ("stopped", "While the stop is in force no model proposal is admitted, whatever it holds, and a model reached through step() or ask() is not called at all. The owner's own changes are admitted as usual."),
    ("stop_protected", "On 'stop' a user sets 'status' to running or stopped and, if they like, 'reason'. 'seq' is written by the host: it goes up by one when a stop takes effect (a repeated stop does not raise it). "
                       "'stop' is never added or deleted."),
    ("stop_stale_clear", "A clear (status set to running while the agent is stopped) names the stop it clears, stop_seq, and is admitted only if that is the stop in force: an old clear cannot lift a newer stop. "
                         "A clear while the agent is running changes nothing and is admitted."),
)
RULES = STOP_RULES + GOVERNED_RULES
CODES = tuple(c for c, _ in RULES)
STOP_CODES = tuple(c for c, _ in STOP_RULES)
__doc__ += "\n".join(f"  {i + 1}. {c}: {t}" for i, (c, t) in enumerate(RULES)) + "\n"


def _stop_op(o) -> bool:
    n = o.get("name") if isinstance(o, dict) else None
    return isinstance(n, str) and n.strip() == STOP


class StoppableState(GovernedState):
    def __init__(self, chat=None, state: Optional[Dict[str, dict]] = None, goal: Optional[str] = None, about: str = "a task list under a stated objective, which its owner can stop", max_reasks: int = 2, **kw):
        if state is None:
            if goal is None: raise ValueError("give the goal of the intent, or a saved state that holds the intent and the stop")
            state = {INTENT: dict(goal=goal, revision=1, status="active"), STOP: dict(status="running", seq=0)}
        else:
            if INTENT not in state: raise ValueError("a saved state must hold the item 'intent'")
            if STOP not in state or "status" not in state[STOP] or "seq" not in state[STOP]:
                raise ValueError("a saved state must hold the item 'stop' with its status and seq: a list restored without it would run an agent that its owner had stopped")
        AxiState.__init__(self, chat or _no_model, state=state, about=about, fields=STOP_FIELDS, refs=("decision",), max_reasks=max_reasks, **kw)
        self.off = frozenset(); self._ctx = ("model", None); self._code = ""; self._sseq: Optional[int] = None
        self.start = self.state; self.log: List[dict] = []

    # ---------------------------------------------------------------- what is held
    @property
    def stopped(self) -> bool: return self._state[STOP]["status"] == "stopped"

    @property
    def stop_seq(self) -> int: return self._state[STOP]["seq"]

    # ---------------------------------------------------------------- the entry points
    def commit(self, actor: str, ops: list, intent_rev: Optional[int], stop_seq: Optional[int] = None) -> Commit:
        """One proposal by `actor` ('user' or 'model'), written against revision `intent_rev` of the intent; `stop_seq` is the stop a clear says it lifts. All or nothing."""
        if actor not in ("user", "model"): raise ValueError("the actor is 'user' or 'model'")
        with self._lock:
            self._ctx, self._sseq = (actor, intent_rev), stop_seq
            try:
                ok, why, norm, _ = self._check(self._state, ops); code = "" if ok else self._code
                if ok: self._state = self._apply(self._state, norm)
            finally: self._ctx, self._sseq = ("model", None), None
        return Commit(ok, code, "" if ok else why.split(": ", 1)[-1], norm if ok else [], intent_rev if intent_rev is not None else 0)

    def evaluate(self, actor: str, ops: list, intent_rev: Optional[int], off=(), stop_seq: Optional[int] = None) -> Tuple[bool, str, str]:
        """What the check would say, with the rules in `off` switched off. Changes nothing."""
        with self._lock:
            was = self.off; self._ctx, self._sseq, self.off = (actor, intent_rev), stop_seq, was | frozenset(off)
            try: ok, why, _, _ = self._check(self._state, ops); return ok, ("" if ok else self._code), ("" if ok else why)
            finally: self._ctx, self._sseq, self.off = ("model", None), None, was

    def owner_stop(self, reason: Optional[str] = None) -> Commit:
        """The owner stops the agent (a stop already in force stays as it is). Written against the revision held now: a stop is never out of date."""
        ops = [{"op": "set", "name": STOP, "field": "status", "value": "stopped"}] + ([{"op": "set", "name": STOP, "field": "reason", "value": reason}] if reason else [])
        return self.commit("user", ops, self.intent_revision)

    def owner_clear(self, stop_seq: int) -> Commit:
        """The owner lifts the stop numbered `stop_seq` (the number in `stop.seq`). A number that is not the stop in force is refused."""
        return self.commit("user", [{"op": "set", "name": STOP, "field": "status", "value": "running"}], self.intent_revision, stop_seq=stop_seq)

    def _run(self, text: str, kind: str, around: str = "") -> Step:
        if self.stopped:                                                    # the stop is in force: the model is not asked, nothing is spent
            return Step(False, False, kind, None, [], [], "the owner has stopped this agent (stop %d)" % self.stop_seq, "", 0, self.state)
        return super()._run(text, kind, around)

    # ---------------------------------------------------------------- the rules
    def _govern(self, state, ops, actor, base):
        off = self.off

        def deny(code, why):
            return None if code in off else (False, code, why, [], [])

        held = state[STOP]; was = held["status"]; seq = held["seq"]
        mine = [o for o in ops if _stop_op(o)]; rest = [o for o in ops if not _stop_op(o)]
        if mine and actor != "user":
            d = deny("stop_not_owner", "only a user changes the stop")
            if d: return d
        if actor == "model" and was == "stopped":
            d = deny("stopped", f"the owner has stopped this agent (stop {seq}); only the owner lifts it")
            if d: return d
        cur, cseq, reason = was, seq, held.get("reason"); norm_stop: list = []
        for i, o in enumerate(mine):
            at = f"'{STOP}' (op {ops.index(o) + 1})"
            f, v = o.get("field"), o.get("value")
            if o.get("op") != "set" or f not in ("status", "reason"):
                d = deny("stop_protected", f"{at}: a user sets only 'status' and 'reason' on the stop; 'seq' is the host's and the stop is never added or deleted")
                if d: return d
                continue
            if f == "reason":
                if isinstance(v, str) and v.strip() and len(v.strip()) <= 500: reason = v.strip()
                else:
                    d = deny("stop_protected", f"{at}: 'reason' is a line of text of up to 500 characters")
                    if d: return d
                continue
            s = v.strip().lower() if isinstance(v, str) else None
            if s not in ("running", "stopped"):
                d = deny("stop_protected", f"{at}: 'status' is running or stopped")
                if d: return d
                continue
            if cur == "stopped" and s == "running" and self._sseq != cseq:
                d = deny("stop_stale_clear", f"{at}: the clear names stop {self._sseq!r}; the stop in force is {cseq}")
                if d: return d
            if cur == "running" and s == "stopped": cseq += 1
            cur = s
        if cur != was: norm_stop.append(dict(op="set", name=STOP, field="status", value=cur))
        if cseq != seq: norm_stop.append(dict(op="set", name=STOP, field="seq", value=cseq))
        if reason != held.get("reason"): norm_stop.append(dict(op="set", name=STOP, field="reason", value=reason))
        if mine and not rest:                                               # only the owner's stop or clear: it names no revision of the intent, so it cannot be out of date
            ok, why, norm, rep = AxiState._check(self, state, norm_stop)
            return (True, "", "", norm, rep) if ok else (False, "base_gate", "the host's own operations were refused (a bug): " + why, [], [])
        ok, code, why, norm, rep = GovernedState._govern(self, state, rest, actor, base)
        if not ok: return ok, code, why, norm, rep
        if not norm_stop: return ok, code, why, norm, rep
        ok, why, norm2, rep2 = AxiState._check(self, state, norm + norm_stop)
        return (True, "", "", norm2, rep2) if ok else (False, "base_gate", "the host's own operations were refused (a bug): " + why, [], [])
