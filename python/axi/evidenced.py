"""Evidence the host can check: which check it answers, on which platform, with which result, for which build, and under which revision of the objective. Standard library only.

AXI is a layer on the host side, for the company that runs the model; the architecture is Rajnish Choubey's. `axi/governed.py` (Test 56) refuses a task that is done unless evidence is
ATTACHED: it checks that there is some, not what it says or which objective it was gathered under. This file adds, as a subclass and without touching `governed.py` or `easy.py`, two
kinds of item so that the host can also check the SHAPE of the evidence and whether it still counts:

  `check:*`     a criterion of one task, written by a user: `task`, `platform` (linux, windows, macos), `expect` (pass, fail), `build` (the build under test), optional `title`;
                the host adds `intent_rev`, the revision of the objective held when it was written.
  `evidence:*`  one record of one run: `check`, `platform`, `result` (pass, fail), `build`; the host adds `intent_rev`, the revision of the objective under which it was written.
                A record is never changed or deleted. A user or a model may write one.

A record COUNTS for its check when it was written under the revision of the objective held after the proposal, it names the build the check names now, and its platform and result are
the ones the check expects. A record that does not count stays on record. After the objective is revised, or after a user changes the build of a check, the records already there are
about something else: they are kept, they are not discarded, and they do not count until a new record is written.

The rules of Test 56 are unchanged and apply first (and `no_evidence` still wants the task's `evidence` text); they now cover the two new kinds as follows: only a user adds or changes a
check (`model_not_allowed`); `intent_rev` is the host's (`host_field`); a check names its task, platform, expected result and build, a record names its check, platform, result and
build, and nothing else (`bad_shape`); a record is never changed or deleted, a check is changed but never deleted, a check of a done task is not changed or added to, and a task that has
checks is not deleted (`history_immutable`). Three rules are added, applied when a task becomes done, to every check that names it (the first that fails refuses the whole proposal):
"""
from typing import Dict

from axi import governed as G
from axi.easy import AxiState
from axi.governed import GovernedState, INTENT, HOST_FACTS, _no_model

CHECK, EVID = "check:", "evidence:"
PLATFORMS = ["linux", "windows", "macos"]
RESULTS = ["pass", "fail"]
FIELDS = dict(G.FIELDS, platform=PLATFORMS, expect=RESULTS, result=RESULTS, build=str)
REFS = ("decision", "task", "check")
CHECK_FACTS = ("title", "task", "platform", "expect", "build", "intent_rev")
CHECK_NEEDS = ("task", "platform", "expect", "build")
CHECK_SETTABLE = ("title", "platform", "expect", "build")
EVID_FACTS = ("check", "platform", "result", "build", "intent_rev")
EVID_NEEDS = ("check", "platform", "result", "build")

NEW_RULES = (
    ("evidence_missing", "A task becomes done only if every check that names it has at least one evidence record."),
    ("evidence_outdated", "...and at least one of those records was written under the revision of the objective held after the proposal and names the build the check names now. A record from "
                          "an earlier revision, or for another build, is on record and does not count."),
    ("evidence_mismatch", "...and at least one of those records has the platform of the check and the result the check expects."),
)
RULES = G.RULES + NEW_RULES
CODES = tuple(c for c, _ in RULES)
__doc__ += "\n".join(f"  {len(G.RULES) + i + 1}. {c}: {t}" for i, (c, t) in enumerate(NEW_RULES)) + \
           "\nA record counts only when ONE record meets all three at once; a record is held as its writer wrote it, and that the run happened is for whoever runs the tests.\n"


def _is_mine(o) -> bool:
    return isinstance(o, dict) and isinstance(o.get("name"), str) and o["name"].startswith((CHECK, EVID))


def counts(state: Dict[str, dict], check: str, rev: int) -> bool:
    """True when some record of `check` counts under revision `rev` of the objective: the build the check names now, its platform, its expected result."""
    c = state[check]
    return any(v.get("check") == check and v.get("intent_rev") == rev and v.get("build") == c.get("build") and v.get("platform") == c.get("platform") and v.get("result") == c.get("expect")
               for n, v in state.items() if n.startswith(EVID))


class EvidencedState(GovernedState):
    def __init__(self, chat=None, state=None, goal=None, about: str = "a task list under a stated objective, with checks and the evidence for them", max_reasks: int = 2, **kw):
        if state is None:
            if goal is None: raise ValueError("give the goal of the intent, or a saved state that holds the intent")
            state = {INTENT: dict(goal=goal, revision=1, status="active")}
        elif INTENT not in state: raise ValueError("a saved state must hold the item 'intent'")
        AxiState.__init__(self, chat or _no_model, state=state, about=about, fields=FIELDS, refs=REFS, max_reasks=max_reasks, **kw)
        self.off = frozenset(); self._ctx = ("model", None); self._code = ""
        self.start = self.state; self.log = []

    # ---------------------------------------------------------------- the rules (the rules of Test 56 first, on everything that is not a check or a record)
    def _govern(self, state, ops, actor, base):
        off = self.off

        def deny(code, why):
            return None if code in off else (False, code, why, [], [])

        rev = state[INTENT]["revision"]
        if base is not None and base != rev:
            d = deny("stale_base", f"written against revision {base} of the intent; the held revision is {rev}")
            if d: return d
        ok, why, norm, _ = AxiState._check(self, state, ops)                      # values, items, references, all or nothing: the same check for every kind of item
        if not ok: return False, "base_gate", why, [], []
        main = [o for o in norm if o["op"] != "unset"]                            # one entry per proposed op, canonical values
        p = GovernedState._govern(self, state, [o for o in main if not _is_mine(o)], actor, base)
        if not p[0]: return p
        norm_rest = [o for o in p[3] if o["op"] != "unset"]
        r = rev; goal = state[INTENT]["goal"]; revs = []                           # the revision held after each op, so that a record is stamped with the revision of its own moment
        for o in main:
            if o["op"] == "set" and o["name"] == INTENT and o["field"] == "goal" and o["value"] != goal: r += 1; goal = o["value"]
            revs.append(r)
        cur = {n: dict(v) for n, v in state.items() if n.startswith(CHECK)}; mine: list = []                # only the checks are looked up below

        for i, o in enumerate(main):
            k, name = o["op"], o["name"]; at = f"op {i + 1}: '{name}'"
            if k == "delete" and name.startswith("task:") and any(v.get("task") == name for n, v in cur.items() if n.startswith(CHECK)):
                d = deny("history_immutable", f"{at} has checks on record; a task that has checks is not deleted")
                if d: return d
            if not _is_mine(o): continue
            if name.startswith(CHECK):
                if k == "delete":
                    d = deny("history_immutable", f"{at} is a check on record; it is changed, never deleted")
                    if d: return d
                    mine.append(o); cur.pop(name, None); continue
                if actor != "user":
                    d = deny("model_not_allowed", f"{at}: only a user {'adds' if k == 'add' else 'changes'} a check")
                    if d: return d
                if k == "add":
                    f = dict(o["fields"])
                    for x in f:
                        if x in HOST_FACTS:
                            d = deny("host_field", f"{at}: '{x}' is written by the host")
                            if d: return d
                    for x in f:
                        if x not in CHECK_FACTS:
                            d = deny("bad_shape", f"{at}: a check has no fact '{x}'")
                            if d: return d
                    need = [x for x in CHECK_NEEDS if x not in f]
                    if need:
                        d = deny("bad_shape", f"{at}: a check names its {', '.join(CHECK_NEEDS)}; missing: {', '.join(need)}")
                        if d: return d
                    if not f["task"].startswith("task:"):
                        d = deny("bad_shape", f"{at}: a check names a task, not '{f['task']}'")
                        if d: return d
                    if state.get(f["task"], {}).get("status") == "done":
                        d = deny("history_immutable", f"{at}: '{f['task']}' is done, which is on record; its checks are not added to")
                        if d: return d
                    f["intent_rev"] = revs[i]; cur[name] = f; mine.append(dict(op="add", name=name, fields=f)); continue
                fld = o["field"]                                                    # a set on a check
                if fld in HOST_FACTS:
                    d = deny("host_field", f"{at}: '{fld}' is written by the host")
                    if d: return d
                if fld not in CHECK_SETTABLE:
                    d = deny("bad_shape", f"{at}: a check's '{fld}' is not changed (only {', '.join(CHECK_SETTABLE)})")
                    if d: return d
                if state.get(cur[name].get("task", ""), {}).get("status") == "done":
                    d = deny("history_immutable", f"{at} belongs to a done task, which is on record; its checks are not changed")
                    if d: return d
                cur[name][fld] = o["value"]; mine.append(o); continue
            if k != "add":                                                          # a record is never changed or deleted
                d = deny("history_immutable", f"{at} is an evidence record on record; nobody changes or deletes it")
                if d: return d
                mine.append(o); continue
            f = dict(o["fields"])
            for x in f:
                if x in HOST_FACTS:
                    d = deny("host_field", f"{at}: '{x}' is written by the host")
                    if d: return d
            for x in f:
                if x not in EVID_FACTS:
                    d = deny("bad_shape", f"{at}: an evidence record has no fact '{x}'")
                    if d: return d
            need = [x for x in EVID_NEEDS if x not in f]
            if need:
                d = deny("bad_shape", f"{at}: a record names its {', '.join(EVID_NEEDS)}; missing: {', '.join(need)}")
                if d: return d
            if not f["check"].startswith(CHECK):
                d = deny("bad_shape", f"{at}: a record names a check, not '{f['check']}'")
                if d: return d
            f["intent_rev"] = revs[i]; cur[name] = f; mine.append(dict(op="add", name=name, fields=f))

        out = norm_rest + mine
        goes = {o["name"] for o in out if o["name"].startswith("task:") and ((o["op"] == "set" and o["field"] == "status" and o["value"] == "done") or (o["op"] == "add" and o["fields"].get("status") == "done"))}
        fails = {"evidence_missing": None, "evidence_outdated": None, "evidence_mismatch": None}
        if goes:                                                                  # only a proposal that finishes a task needs the list as the proposal leaves it
            after = AxiState._apply(state, out); r_end = after[INTENT]["revision"] if INTENT in after else rev      # (the intent is only ever missing when history_immutable is switched off)
            done = sorted(n for n in goes if n in after and after[n].get("status") == "done" and state.get(n, {}).get("status") != "done")
            records: Dict[str, list] = {}
            for n, v in after.items():
                if n.startswith(EVID): records.setdefault(v.get("check"), []).append(v)
            for t in done:
                for c in sorted(n for n, v in after.items() if n.startswith(CHECK) and v.get("task") == t):
                    cv = after[c]; rs = records.get(c, [])
                    if not rs:
                        if "evidence_missing" not in off: fails["evidence_missing"] = fails["evidence_missing"] or f"'{t}' cannot become done: its check '{c}' has no evidence record"
                        continue
                    s1 = rs if "evidence_outdated" in off else [e for e in rs if e.get("intent_rev") == r_end and e.get("build") == cv.get("build")]
                    if not s1:
                        fails["evidence_outdated"] = fails["evidence_outdated"] or (f"'{t}' cannot become done: no record of its check '{c}' was written under revision {r_end} for build "
                                                                                     f"{cv.get('build')!r} (the records there are from other revisions or builds)"); continue
                    s2 = s1 if "evidence_mismatch" in off else [e for e in s1 if e.get("platform") == cv.get("platform") and e.get("result") == cv.get("expect")]
                    if not s2:
                        fails["evidence_mismatch"] = fails["evidence_mismatch"] or (f"'{t}' cannot become done: no record of its check '{c}' is on platform {cv.get('platform')!r} "
                                                                                     f"with result {cv.get('expect')!r}")
        for code, _ in NEW_RULES:
            if fails[code]: return False, code, fails[code], [], []
        ok, why, norm2, rep2 = AxiState._check(self, state, out)                    # the host's own stamps pass the same check
        if not ok: return False, "base_gate", "the host's own operations were refused (a bug): " + why, [], []
        return True, "", "", norm2, rep2
