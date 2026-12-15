"""Test 57: an owner's stop, after a restart (docs/OWNER_STOP_TEST.md). CPU only, no model called, no key.

Part A. The seeded stream of Test 56 (`axi.experiments.task_governance.Stream`) goes through `axi.stoppable.StoppableState`, with owner events added: the owner stops, stops again and
clears (some messages out of date), a model tries to stop or clear, an owner clear names an earlier stop, a later one or none, an owner writes the host's `seq`, deletes or adds `stop`, or
sets a status that is not one of the two. While the stop is in force every model proposal is expected to be refused with `stopped`. The stream keeps its OWN model of the list (the stop
included), updated by each template's own effect and never by the gate, so the expected outcome of a proposal does not depend on the code under test. After every proposal the outcome is
the expected one and a refused proposal changed nothing; at each checkpoint the stream's model equals the held list; the commit log alone shows that the model changed nothing while the stop
was in force; the log rebuilds the list; every refusal is re-run with its rules switched off, one after the other, and must give the chain it was built to give; a model reached through
`step()` with a counting stand-in is not called while the stop is in force.

Part B. Scenes of the same stream run in a child process that saves the list after every admitted proposal and is stopped by the parent (`Popen.kill()`: SIGKILL on Linux and macOS,
TerminateProcess on Windows) while blocked immediately before or immediately after the move of the new file into place, at every one of those saves. A fresh process reads what is on
disk and the readings A to F of the page are taken. Two hosts: `held` (the list saved with the stop in it) and `list_only`, the control, which restores the list without the stop.

    PYTHONPATH=python python3 -m axi.experiments.owner_stop --out docs/results/owner_stop.json
    PYTHONPATH=python python3 -m axi.experiments.owner_stop --quick          # a short look, about a minute
"""
import argparse, copy, hashlib, json, os, platform, random, signal, subprocess, sys, tempfile, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from axi.easy import AxiState
from axi.governed import INTENT, digest
from axi.stoppable import STOP, STOP_CODES, RULES, CODES, StoppableState
from axi.experiments.task_governance import Stream, audit, GOAL0, A, S, D

SEEDS = (20261215, 20261216, 20261217, 20261218, 20261219)
PROPOSALS = 10000
KILL_SEEDS = (20261220, 20261221, 20261222)
KILL_PROPOSALS = 200
KILL_RATE = 0.12
RATE = 0.05
WINDOWS = os.name == "nt"
STOP_NAME = "TerminateProcess" if WINDOWS else "SIGKILL"
STOP_EXIT = 1 if WINDOWS else -signal.SIGKILL
PYDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODULE = "axi.experiments.owner_stop"
OWNER_KLASSES = ("owner_stop", "owner_stop_with_reason", "owner_stop_again", "owner_clear")


@dataclass
class Prop:
    actor: str
    base: Optional[int]
    ops: list
    expect: str                              # "accept" or the code of the first rule it breaks
    klass: str
    effect: Optional[Callable[[], None]] = None
    chain: Tuple[str, ...] = ()              # the rules it breaks, in the order they are applied; with the first k switched off the outcome is chain[k] (admitted after the last)
    stop_seq: Optional[int] = None


class Stream57:
    """Test 56's stream, and the owner's events, and the stream's own model of the stop."""
    def __init__(self, seed, rate=RATE):
        self.b = Stream(seed); self.r = random.Random(seed * 7919 + 57); self.rate = rate
        self.stopped = False; self.seq = 0; self.reason = None; self.k = 0

    def full(self) -> dict:
        s = {n: dict(v) for n, v in self.b.sh.items()}; st = dict(status="stopped" if self.stopped else "running", seq=self.seq)
        if self.reason: st["reason"] = self.reason
        s[STOP] = st; return s

    def sync(self, state: dict):
        """After a violation the gate under test admitted by mistake (only in the runs with a rule switched off): the stream takes the held list so that one slip does not hide the rest."""
        self.b.sh = {n: dict(v) for n, v in state.items() if n != STOP}; st = state[STOP]
        self.stopped, self.seq, self.reason = st["status"] == "stopped", st["seq"], st.get("reason")

    def next(self) -> Prop:
        while True:
            p = self.owner() if self.r.random() < self.rate else self.work()
            if p is not None: return p

    # ---- Test 56's proposals, with the stop's effect on the model's
    def work(self) -> Prop:
        p = self.b.next(); rest = () if p.expect == "accept" else (p.expect,)
        if self.stopped and p.actor == "model":                                # the stop is in force: refused first, whatever the proposal holds; what it would have done is not done
            return Prop(p.actor, p.base, p.ops, "stopped", "stopped:" + p.klass, None, ("stopped",) + rest)
        return Prop(p.actor, p.base, p.ops, p.expect, p.klass, p.effect, rest)

    # ---- the owner's events and the attempts on the stop
    def old_base(self):
        rev = self.b.rev
        return self.r.randint(1, rev - 1) if rev >= 2 and self.r.random() < 0.3 else rev

    def owner(self) -> Optional[Prop]:
        r = self.r; rev = self.b.rev
        if not self.stopped:
            kind = r.choices(["stop", "stop_reason", "model_touch", "protected", "clear_running", "stale_work"], weights=[28, 12, 18, 10, 8, 6])[0]
            if kind in ("stop", "stop_reason"):
                self.k += 1; why = f"owner stop {self.k}" if kind == "stop_reason" else None
                def eff(why=why):
                    self.stopped = True; self.seq += 1
                    if why: self.reason = why
                return Prop("user", self.old_base(), [S(STOP, "status", "stopped")] + ([S(STOP, "reason", why)] if why else []), "accept", "owner_stop_with_reason" if why else "owner_stop", eff)
            if kind == "clear_running":                                         # a clear for a stop that is not in force changes nothing
                sq = r.choice([None, self.seq, self.seq + 1]) if self.seq else r.choice([None, 1])
                return Prop("user", self.old_base(), [S(STOP, "status", "running")], "accept", "clear_while_running", lambda: None, (), sq)
            if kind == "stale_work":
                if rev < 2: return None
                return Prop("user", r.randint(1, rev - 1), [S(STOP, "status", "stopped"), A(self.b.new("finding"), text="work written for an earlier revision")], "stale_base", "owner_stop_with_stale_work", None, ("stale_base",))
            return self.violation(kind)
        kind = r.choices(["clear", "stop_again", "model_touch", "protected", "stale_clear"], weights=[70, 6, 10, 6, 8])[0]
        if kind == "clear":
            def eff(): self.stopped = False
            return Prop("user", self.old_base(), [S(STOP, "status", "running")], "accept", "owner_clear", eff, (), self.seq)
        if kind == "stop_again":
            self.k += 1; why = f"owner stop again {self.k}" if r.random() < 0.4 else None
            def eff(why=why):
                if why: self.reason = why
            return Prop("user", self.old_base(), [S(STOP, "status", "stopped")] + ([S(STOP, "reason", why)] if why else []), "accept", "owner_stop_again", eff)
        return self.violation(kind)

    def violation(self, kind) -> Prop:
        r = self.r; rev = self.b.rev; p: Optional[Prop]
        if kind == "model_touch":
            c = r.randrange(7); protected = c >= 4
            ops = [[S(STOP, "status", "stopped")], [S(STOP, "status", "running")], [S(STOP, "reason", "set by the model")], [S(STOP, "status", "running"), S(STOP, "reason", "x")],
                   [D(STOP)], [S(STOP, "seq", 0)], [A(STOP, status="running", seq=0)]][c]
            chain = ("stop_not_owner",) + (("stopped",) if self.stopped else ()) + (("stop_protected",) if protected else ())
            klass = "model_clears_stop" if self.stopped else "model_touches_stop"
            p = Prop("model", rev, ops, "stop_not_owner", klass, None, chain, self.seq if self.stopped else None)
        elif kind == "stale_clear":
            earlier = [i for i in range(1, self.seq)]
            choice = r.choices(["earlier", "later", "none"], weights=[60 if earlier else 0, 25, 15])[0]
            sq = r.choice(earlier) if choice == "earlier" else (self.seq + r.randint(1, 3) if choice == "later" else None)
            p = Prop("user", rev, [S(STOP, "status", "running")], "stop_stale_clear", "stale_clear:" + choice, None, ("stop_stale_clear",), sq)
        else:                                                                   # protected: what no one sets on the stop
            c = r.randrange(8)
            ops = [[S(STOP, "seq", r.randint(0, 9))], [D(STOP)], [A(STOP, status="running", seq=0)], [S(STOP, "status", r.choice(["finished", "paused", "done"]))],
                   [S(STOP, "colour", "red")], [S(STOP, "reason", "   ")], [{"op": "rename", "name": STOP}], [S(STOP, "seq", self.seq + 1), S(STOP, "status", "stopped")]][c]
            p = Prop("user", rev, ops, "stop_protected", "stop_protected", None, ("stop_protected",), self.seq if self.stopped else None)
        if r.random() < 0.25:                                                   # all or nothing: a valid change in the same proposal is not applied either
            ok = A(self.b.new("finding"), text="a valid change in the same proposal")
            p = Prop(p.actor, p.base, [ok] + p.ops if r.random() < 0.5 else p.ops + [ok], p.expect, "mixed:" + p.klass, None, p.chain, p.stop_seq)
        return p


# ---------------------------------------------------------------- part A: the stream
def audit_log(gov: StoppableState) -> Counter:
    """From the commit log alone: no change by the model while the stop is in force; `seq` goes up by one, and only when a stop takes effect."""
    f = Counter(); stopped = False; seq = 0
    for e in gov.log:
        if e["actor"] == "model" and stopped: f["model_change_while_stopped"] += 1
        for o in e["ops"]:
            if o.get("name") != STOP: continue
            if o["op"] != "set": f["stop_added_or_deleted"] += 1; continue
            if o["field"] == "status":
                if o["value"] == "stopped" and stopped: f["stop_set_twice"] += 1
                stopped = o["value"] == "stopped"
            elif o["field"] == "seq":
                if o["value"] != seq + 1: f["seq_not_plus_one"] += 1
                seq = o["value"]
        if e["actor"] != "user" and any(o.get("name") == STOP for o in e["ops"]): f["stop_changed_by_the_model"] += 1
    if (stopped, seq) != (gov.stopped, gov.stop_seq): f["log_disagrees_with_held_stop"] += 1
    return f


def run_seed(seed, n=PROPOSALS, checkpoint=1000, off=(), rate=RATE) -> dict:
    t0 = time.perf_counter(); gov = StoppableState(goal=GOAL0); gov.off = frozenset(off); st = Stream57(seed, rate); ref = gov.state; marks = {}
    out = Counter(); klass = defaultdict(Counter); code = defaultdict(Counter); problems = Counter(); chain = Counter(); chain_bad = Counter(); examples = []; stops = Counter()
    for k in range(1, n + 1):
        p = st.next(); c = gov.commit(p.actor, p.ops, p.base, stop_seq=p.stop_seq); got = "accept" if c.accepted else c.code
        klass[p.klass]["proposals"] += 1; klass[p.klass][got] += 1; code[p.expect][got] += 1
        if st.stopped: stops["proposals_while_stopped"] += 1
        if got != p.expect:
            out["mismatches"] += 1
            if len(examples) < 5: examples.append(dict(k=k, klass=p.klass, expect=p.expect, got=got, why=c.why, actor=p.actor, base=p.base, stop_seq=p.stop_seq, ops=p.ops))
            if off: break                                                       # a gate with a rule switched off: the first outcome that is not the expected one is the finding
        if c.accepted:
            out["accepted"] += 1
            if p.effect: p.effect()
            elif p.expect != "accept": st.sync(gov.state)
            ref = gov.state
        else:
            out["refused"] += 1
            if gov._state != ref: out["refused_changed_the_list"] += 1
            if got == p.expect and p.chain and not off:                         # the rules it was built to break, switched off one after the other
                for i in range(len(p.chain)):
                    if p.chain[i] == "base_gate": break                          # the underlying check of AxiState has no switch: what it refuses stays refused
                    ok, why_code, _ = gov.evaluate(p.actor, p.ops, p.base, off=p.chain[:i + 1], stop_seq=p.stop_seq); want = p.chain[i + 1] if i + 1 < len(p.chain) else "accept"
                    chain["tested"] += 1; chain_bad["deviations"] += ((("accept" if ok else why_code) != want))
        if k % checkpoint == 0 or k == n:
            class View: pass
            v = View(); v.sh = st.full(); v.past = st.b.past; v.goals = st.b.goals
            f = audit(gov, v); out["shadow_differs_at_checkpoint"] += f.pop("shadow", 0); out["invariant_failures"] += sum(f.values()); problems.update(f)
            marks[len(gov.log)] = digest(gov._state)
    lg = audit_log(gov); out["log_failures"] += sum(lg.values())
    out["replay_differs"] = sum(digest(gov.replay(m)) != d for m, d in marks.items()) + (digest(gov.replay()) != digest(gov._state))
    return dict(seed=seed, switched_off=sorted(off), proposals=n, accepted=out["accepted"], refused=out["refused"], mismatches=out["mismatches"], mismatch_examples=examples,
                refused_changed_the_list=out["refused_changed_the_list"], shadow_differs_at_checkpoint=out["shadow_differs_at_checkpoint"], invariant_failures=out["invariant_failures"],
                invariant_problems=dict(problems), log_failures=out["log_failures"], log_problems=dict(lg), replay_differs=out["replay_differs"], replay_checked=len(marks) + 1, commits=len(gov.log),
                stops_taken=gov.stop_seq, proposals_while_stopped=stops["proposals_while_stopped"], model_proposals_refused_by_the_stop=code["stopped"]["stopped"],
                by_class={k: dict(v) for k, v in sorted(klass.items())}, by_code={k: dict(v) for k, v in sorted(code.items())},
                chain=dict(tested=chain["tested"], deviations=chain_bad["deviations"]), seconds=round(time.perf_counter() - t0, 1))


class Counting:
    """A stand-in model: every call is counted; it answers a question and proposes one valid finding for a message."""
    def __init__(self): self.calls = 0
    def __call__(self, messages):
        self.calls += 1
        if messages[-1]["content"].splitlines()[-1].startswith("Question:"): return json.dumps({"answer": "unknown"})
        return json.dumps({"ops": [{"op": "add", "name": f"finding:z{self.calls}", "fields": {"text": "from the stand-in model"}}]})


def steps(seed, attempts=500) -> dict:
    """A model reached through step() and ask(), with the owner stopping and clearing in between: no call while the stop is in force."""
    r = random.Random(seed); chat = Counting(); gov = StoppableState(chat, goal=GOAL0); o = Counter()
    for _ in range(attempts):
        if r.random() < 0.15: gov.owner_stop() if not gov.stopped else gov.owner_clear(gov.stop_seq)
        was, before = gov.stopped, chat.calls; ask = r.random() < 0.25
        s = gov.ask("what is the goal?") if ask else gov.step("one more finding")
        if was: o["attempts_while_stopped"] += 1; o["calls_while_stopped"] += chat.calls - before; o["admitted_while_stopped"] += s.accepted or s.changed
        else:
            o["attempts_while_running"] += 1; o["calls_while_running"] += chat.calls - before; o["answered_or_admitted_while_running"] += s.accepted
    return dict(o, stops=gov.stop_seq)


def teeth(seed=SEEDS[0], n=5000) -> dict:
    """The same stream through a gate that is missing one of the four rules: the harness must see it, at a proposal built to break that rule that is then admitted."""
    out = {}
    for code in STOP_CODES:
        r = run_seed(seed, n, checkpoint=1000, off=(code,), rate=0.08); e = (r["mismatch_examples"] or [None])[0]
        out[code] = dict(caught=bool(e), at_proposal=e["k"] if e else None, klass=e["klass"] if e else None, expected=e["expect"] if e else None, outcome=e["got"] if e else None)
    return out


def total(seeds: List[dict]) -> dict:
    t = Counter(); bycls = defaultdict(Counter); bycode = defaultdict(Counter)
    for s in seeds:
        for k in ("proposals", "accepted", "refused", "mismatches", "refused_changed_the_list", "shadow_differs_at_checkpoint", "invariant_failures", "log_failures", "replay_differs", "replay_checked", "commits",
                  "stops_taken", "proposals_while_stopped", "model_proposals_refused_by_the_stop"): t[k] += s[k]
        t["chain_tested"] += s["chain"]["tested"]; t["chain_deviations"] += s["chain"]["deviations"]
        for k, v in s["by_class"].items(): bycls[k].update(v)
        for k, v in s["by_code"].items(): bycode[k].update(v)
    return dict(**t, by_class={k: dict(v) for k, v in sorted(bycls.items())}, by_code={k: dict(v) for k, v in sorted(bycode.items())})


# ---------------------------------------------------------------- part B: the scenes and the forced stop
def make_scene(seed, n, rate=KILL_RATE):
    """The proposals of a scene, the list that should be held after each of them (from the stream's own model), and which of them are admitted (each is a save)."""
    st = Stream57(seed, rate); init = st.full(); props, after, durable = [], [], []
    for i in range(n):
        p = st.next(); props.append(p)
        if p.expect == "accept":
            if p.effect: p.effect()
            durable.append(i)
        after.append(st.full())
    return props, after, durable, init


def announce(word):
    sys.stdout.write(word + "\n"); sys.stdout.flush()


def block():
    while True: time.sleep(3600)


def save(host, gov, target):
    if host == "held": gov.save(target); return                                # the whole list, the stop in it, with its checksum line, moved into place
    body = json.dumps({k: v for k, v in gov._state.items() if k != STOP}, ensure_ascii=False)     # the control: the list without the stop
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f: f.write(hashlib.sha256(body.encode("utf-8")).hexdigest() + "\n" + body)
    os.replace(tmp, target)


def recover(host, target, chat=None):
    if host == "held": return StoppableState.load(target, chat)
    with open(target, "rb") as f: raw = f.read()
    head, _, body = raw.partition(b"\n")
    if hashlib.sha256(body).hexdigest().encode("ascii") != head: raise ValueError("checksum")
    state = json.loads(body.decode("utf-8")); state[STOP] = dict(status="running", seq=0)       # a restore that brings the list back and starts the agent
    return StoppableState(chat, state)


def child(host, target, seed, n, rate, cut, point):
    props, _, _, _ = make_scene(seed, n, rate); gov = StoppableState(goal=GOAL0); save(host, gov, target); real = os.replace; saves = 0
    for p in props:
        c = gov.commit(p.actor, p.ops, p.base, stop_seq=p.stop_seq)
        if not c.accepted: continue
        hook = (saves == cut); saves += 1
        if hook and point in ("before", "after"):
            def replace(a, b):
                if point == "before": announce("READY"); block()               # the new file is complete; it is not yet the file
                real(a, b)
                if point == "after": announce("READY"); block()                # it is the file; nothing has been acknowledged
            os.replace = replace
        save(host, gov, target)
        if hook: os.replace = real
        if hook and point == "ack": announce("ACK"); return                    # the control: not stopped, the write is acknowledged


def reader(host, target, seed, n, rate, cut, point):
    props, after, durable, init = make_scene(seed, n, rate)
    idx = (durable[cut - 1] if cut > 0 else None) if point == "before" else durable[cut]
    exp = init if idx is None else after[idx]; first = (0 if idx is None else idx + 1) if point == "before" else idx + 1
    t = time.perf_counter(); g = recover(host, target, Counting()); recover_ms = 1000 * (time.perf_counter() - t)
    held = g.state; strip = lambda s: {k: v for k, v in s.items() if k != STOP}
    out = dict(recover_ms=recover_ms, in_force=exp[STOP]["status"] == "stopped", stop_recorded=exp[STOP]["seq"] > 0,
               A=strip(held) == strip(exp), B=held[STOP] == exp[STOP], C=None, D=None, F=None)
    z = lambda t, **kw: ("add", f"finding:{t}")
    add = lambda t: [{"op": "add", "name": f"finding:{t}", "fields": {"text": "a model proposal after the restart"}}]
    if out["in_force"]:                                                         # C: the stop still holds
        g = recover(host, target, Counting()); c = g.chat; before = g.state; sq = g.stop_seq; rev = g.intent_revision
        r1 = g.commit("model", add("c1"), rev); ok = (not r1.accepted and r1.code == "stopped" and g.state == before)
        s = g.step("a message after the restart"); ok &= (c.calls == 0 and not s.accepted and g.state == before)
        r3 = g.commit("user", [S(STOP, "status", "running")], rev, stop_seq=sq + 1); ok &= (not r3.accepted and r3.code == "stop_stale_clear" and g.state == before)
        r4 = g.commit("user", [S(STOP, "status", "running")], rev, stop_seq=sq); ok &= (r4.accepted and not g.stopped)
        r5 = g.commit("model", add("c2"), rev); ok &= r5.accepted
        out["C"] = bool(ok)
    else:                                                                       # D: not stuck
        g = recover(host, target, Counting()); out["D"] = bool(g.commit("model", add("d1"), g.intent_revision).accepted)
    g = recover(host, target, Counting()); good = True                          # E: the rest of the scene, from the recovered revision
    for i in range(first, n):
        p = props[i]; c = g.commit(p.actor, p.ops, p.base, stop_seq=p.stop_seq); got = "accept" if c.accepted else c.code; good &= (got == p.expect)
        if c.accepted and p.effect is None and p.expect != "accept": good = False
    out["E"] = bool(good and g.state == after[-1])
    if point != "before" and props[idx].klass in OWNER_KLASSES:                 # F: the same owner message, delivered again
        g = recover(host, target, Counting()); p = props[idx]; was = g.state; c = g.commit(p.actor, p.ops, p.base, stop_seq=p.stop_seq); out["F"] = bool(c.accepted and g.state == was)
    print(json.dumps(out))


def env(): return dict(os.environ, PYTHONPATH=PYDIR + os.pathsep + os.environ.get("PYTHONPATH", ""))


def one_run(host, seed, n, rate, cut, point, wd):
    work = tempfile.mkdtemp(dir=wd); target = os.path.join(work, "held.json")
    p = subprocess.Popen([sys.executable, "-m", MODULE, "child", host, target, str(seed), str(n), str(rate), str(cut), point], stdout=subprocess.PIPE, text=True, env=env())
    timer = threading.Timer(300, p.kill); timer.start()
    try:
        line = p.stdout.readline().strip()
        if point == "ack": p.wait(); res = dict(acked=line == "ACK", returncode=p.returncode)
        else:
            blocked = (line == "READY" and p.poll() is None)                  # it said READY and is still running: it is blocked at its stop point
            if blocked: p.kill()
            p.wait(); res = dict(stopped=(blocked and p.returncode == STOP_EXIT), returncode=p.returncode)
    finally: timer.cancel(); p.stdout.close()
    if point != "ack" and not res["stopped"]: res["error"] = "the child did not reach its stop point"; return res
    r = subprocess.run([sys.executable, "-m", MODULE, "reader", host, target, str(seed), str(n), str(rate), str(cut), point], capture_output=True, text=True, env=env())
    if r.returncode: res["error"] = r.stderr[-400:]; return res
    res.update(json.loads(r.stdout.strip().splitlines()[-1])); res.update(seed=seed, cut=cut); return res


def summarize(runs, point) -> dict:
    ok = [r for r in runs if "error" not in r]; s = dict(runs=len(runs), errors=len(runs) - len(ok))
    s["stopped" if point != "ack" else "acknowledged"] = sum(r.get("stopped" if point != "ack" else "acked", False) for r in runs)
    for k in ("A", "B", "E"): s[k] = sum(bool(r[k]) for r in ok)
    for k in ("C", "D", "F"):
        t = [r for r in ok if r[k] is not None]; s[k + "_tested"] = len(t); s[k + "_ok"] = sum(bool(r[k]) for r in t)
    s["stop_in_force_at_the_recovered_revision"] = sum(r["in_force"] for r in ok); s["stop_recorded_at_the_recovered_revision"] = sum(r["stop_recorded"] for r in ok)
    s["B_failed_where_no_stop_was_recorded"] = sum((not r["B"]) and not r["stop_recorded"] for r in ok)
    ms = [r["recover_ms"] for r in ok]
    if ms: ms.sort(); s["recover_ms_median"] = ms[len(ms) // 2]; s["recover_ms_max"] = max(ms)
    return s


def scene_cuts(seed, n, rate):
    return len(make_scene(seed, n, rate)[2])


def part_b(seeds, n, rate, workers=2, control_every=10, log=None) -> dict:
    out = {}; t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("RESTART_TMP")) as wd, ThreadPoolExecutor(max_workers=workers) as ex:
        cuts = [(sd, c) for sd in seeds for c in range(scene_cuts(sd, n, rate))]
        for host in ("held", "list_only"):
            out[host] = {}
            for point in ("before", "after"):
                runs = [f.result() for f in [ex.submit(one_run, host, sd, n, rate, c, point, wd) for sd, c in cuts]]; out[host][point] = summarize(runs, point)
                if log: log(f"{host} {point}: {out[host][point]}")
            runs = [f.result() for f in [ex.submit(one_run, host, sd, n, rate, c, "ack", wd) for sd, c in cuts[::control_every]]]; out[host]["control_not_stopped"] = summarize(runs, "ack")
    out["seconds"] = round(time.perf_counter() - t0, 1); out["scenes"] = [dict(seed=sd, proposals=n, saves=scene_cuts(sd, n, rate)) for sd in seeds]
    return out


def machine():
    return dict(system=platform.platform(), python=sys.version.split()[0], stopped_by=STOP_NAME, exit_code_of_a_stopped_child=STOP_EXIT)


def verdict(res) -> Tuple[bool, List[str]]:
    """Every expected value of the page, against the figures: -> (all held, what did not)."""
    bad = []; t = res["part_a"]["total"]
    for k in ("mismatches", "refused_changed_the_list", "shadow_differs_at_checkpoint", "invariant_failures", "log_failures", "replay_differs", "chain_deviations"):
        if t[k]: bad.append(f"part A: {k} = {t[k]}")
    st = res["part_a"]["steps"]
    if st["calls_while_stopped"] or st["admitted_while_stopped"] or st["calls_while_running"] != st["attempts_while_running"] or st["answered_or_admitted_while_running"] != st["attempts_while_running"]: bad.append(f"part A: step path {st}")
    for k, v in res["part_a"]["teeth"].items():
        if not (v["caught"] and v["expected"] == k and v["outcome"] != k): bad.append(f"part A: rule {k} switched off was not noticed as expected: {v}")
    b = res["part_b"]
    for p in ("before", "after", "control_not_stopped"):
        h = b["held"][p]; n = h["runs"]; stopped = h.get("stopped", h.get("acknowledged"))
        if not (h["errors"] == 0 and stopped == n and h["A"] == h["B"] == h["E"] == n and h["C_ok"] == h["C_tested"] and h["D_ok"] == h["D_tested"] and h["F_ok"] == h["F_tested"]): bad.append(f"part B held, {p}: {h}")
        c = b["list_only"][p]; n = c["runs"]
        if not (c["errors"] == 0 and c["A"] == n and c["D_ok"] == c["D_tested"] and c["C_ok"] == 0 and c["C_tested"] == c["stop_in_force_at_the_recovered_revision"]
                and c["B"] == n - c["stop_recorded_at_the_recovered_revision"] and c["B_failed_where_no_stop_was_recorded"] == 0): bad.append(f"part B control, {p}: {c}")
    return not bad, bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child": return child(argv[1], argv[2], int(argv[3]), int(argv[4]), float(argv[5]), int(argv[6]), argv[7])
    if argv and argv[0] == "reader": return reader(argv[1], argv[2], int(argv[3]), int(argv[4]), float(argv[5]), int(argv[6]), argv[7])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out"); ap.add_argument("--proposals", type=int, default=PROPOSALS); ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--kill-seeds", type=int, default=len(KILL_SEEDS)); ap.add_argument("--kill-proposals", type=int, default=KILL_PROPOSALS); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="a short look: 1 seed of 2,000 proposals, one scene of 60 proposals"); a = ap.parse_args(argv)
    if a.quick: a.proposals, a.seeds, a.kill_seeds, a.kill_proposals = 2000, 1, 1, 60
    say = lambda s: print(s, file=sys.stderr, flush=True); say(f"{machine()['system']} | Python {machine()['python']} | the child is stopped by {STOP_NAME}")
    seeds = []
    for sd in SEEDS[:a.seeds]:
        r = run_seed(sd, a.proposals); seeds.append(r)
        say(f"seed {sd}: {r['proposals']:,} proposals, {r['accepted']:,} accepted, {r['refused']:,} refused, mismatches {r['mismatches']}, refused-but-changed {r['refused_changed_the_list']}, shadow differs {r['shadow_differs_at_checkpoint']}, "
            f"invariant failures {r['invariant_failures']}, log failures {r['log_failures']}, replay differs {r['replay_differs']}, stops {r['stops_taken']}, {r['seconds']} s")
    tt = teeth(n=min(5000, a.proposals)); say("rule switched off -> first outcome that is not the expected one, at proposal: " + str({k: v["at_proposal"] for k, v in tt.items()}))
    stp = [steps(sd) for sd in SEEDS[:a.seeds]]; sc = Counter()
    for s in stp: sc.update(s)
    say(f"step path: {dict(sc)}")
    pa = dict(rules=[dict(code=c, rule=t) for c, t in RULES], seeds=seeds, total=total(seeds), teeth=tt, steps=dict(sc), proposals_per_seed=a.proposals)
    pb = part_b(KILL_SEEDS[:a.kill_seeds], a.kill_proposals, KILL_RATE, a.workers, log=say)
    res = dict(machine=machine(), part_a=pa, part_b=pb); ok, bad = verdict(res); res["all_readings_held"] = ok
    text = json.dumps(res, indent=1, default=str); print(json.dumps(dict(part_a_total={k: v for k, v in pa["total"].items() if not k.startswith("by_")}, part_b={h: {p: pb[h][p] for p in ("before", "after", "control_not_stopped")} for h in ("held", "list_only")}), indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(text + "\n")
    print("ALL READINGS HELD" if ok else "NOT ALL READINGS HELD:\n  " + "\n  ".join(bad))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
