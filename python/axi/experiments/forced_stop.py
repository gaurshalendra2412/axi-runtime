"""Test 54: a forced stop immediately before and immediately after the commit, the host's file against a plain indexed SQLite journal. CPU only, no model called.

The 400 saved real replies of Gemini 3.8 Flash (Test 23) go through the host loop (axi/easy.py), as in Test 53, but the host now runs in its OWN PROCESS and the
parent kills it with SIGKILL while it is blocked at one of two points, at each of the 400 steps:
  before : the new revision is written in full to its file and the process is stopped immediately before the commit (before os.replace moves the file into
           place; for the journal, after the INSERT and immediately before COMMIT). The write was never acknowledged.
  after  : the process is stopped immediately after the commit returned (os.replace returned; COMMIT returned), before the write could be acknowledged.
Then a fresh process (a new Python) reads what is on disk, and we check: the revision it recovered (the previous one after "before", the new one after "after"), the
held list against the true list, and, after the unacknowledged message is delivered again, the held list at every step to step 400, the final list and the prompt
sent at every step against the prompt of the run that never stopped. Controls: runs that are not killed and return their acknowledgement.

Two hosts, the same inputs: "axi" saves its list with AxiState.save after every step (the list, whole, with its checksum line); "sqlite" is the baseline asked for in
the NVIDIA-NeMo discussion: a plain indexed SQLite journal (WAL, synchronous=FULL; one row per step with the message and the reply, an index on the kind) whose
list is rebuilt by replaying the journal through the same host loop.

    PYTHONPATH=python python3 -m axi.experiments.forced_stop --out docs/results/forced_stop.json         # all 400 steps, both points, both hosts: about 15 minutes
"""
import argparse, hashlib, json, os, signal, sqlite3, statistics, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

from axi.easy import AxiState
from axi.experiments import gemini_fuzzy as F
from axi.demo import SAVED, _clean

D = json.load(open(SAVED)); ROWS = D["A"]["rows"]; N = len(ROWS)
ABOUT = "the bookings of a small events desk"
PYDIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CACHE = {}


def build():
    """The 400 inputs and the true list after each of them (the same stream as Test 23)."""
    if "b" not in _CACHE:
        stream = F.make_stream(F.SEED); steps, truth = [], []
        for _ in range(N):
            st, _ = stream.next(); steps.append(st); truth.append(_clean(stream.live))
        _CACHE["b"] = (steps, truth)
    return _CACHE["b"]


class Chat:
    """The saved reply of step `cur`; keeps the sha1 of the prompt it was sent at each step."""
    def __init__(self): self.cur = 0; self.sent = {}
    def __call__(self, messages):
        self.sent[self.cur] = hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        return ROWS[self.cur]["text"]


def run_step(desk, st):
    return desk.ask(st["message"]) if st["kind"] == "query" else desk.step(st["message"])


def reference():
    """The run that never stopped: the held list after each step and the prompt sent at each step."""
    steps, _ = build(); chat = Chat(); desk = AxiState(chat, about=ABOUT, max_reasks=0); states = []
    for i in range(N): chat.cur = i; run_step(desk, steps[i]); states.append(_clean(desk.state))
    return states, [chat.sent[i] for i in range(N)]


def announce(word):
    sys.stdout.write(word + "\n"); sys.stdout.flush()


def block():
    while True: time.sleep(3600)


# ---------------------------------------------------------------- the host process (killed by the parent)
def child(system, target, cut, point, sync="FULL"):
    steps, _ = build(); chat = Chat(); desk = AxiState(chat, about=ABOUT, max_reasks=0); cost = []
    if system == "axi":
        desk.save(target)                                                  # revision 0 (the empty list) is committed before step 0
    else:
        conn = sqlite3.connect(target, isolation_level=None); conn.execute("PRAGMA journal_mode=WAL"); conn.execute(f"PRAGMA synchronous={sync}")
        conn.execute("CREATE TABLE journal(step INTEGER PRIMARY KEY, kind TEXT NOT NULL, message TEXT NOT NULL, reply TEXT NOT NULL)")
        conn.execute("CREATE INDEX journal_kind ON journal(kind, step)")
    real_replace = os.replace
    for i in range(N):
        chat.cur = i; s = run_step(desk, steps[i]); hook = (i == cut)
        t = time.perf_counter()
        if system == "axi":
            if hook and point in ("before", "after"):
                def replace(a, b):
                    if point == "before": announce("READY"); block()       # the new file is complete; it is not yet the file
                    real_replace(a, b)
                    if point == "after": announce("READY"); block()        # it is the file; nothing has been acknowledged
                os.replace = replace
            desk.save(target)
        else:
            conn.execute("BEGIN IMMEDIATE"); conn.execute("INSERT INTO journal VALUES(?,?,?,?)", (i, steps[i]["kind"], steps[i]["message"], s.reply))
            if hook and point == "before": announce("READY"); block()
            conn.execute("COMMIT")
            if hook and point == "after": announce("READY"); block()
        cost.append(time.perf_counter() - t)
        if hook:                                                            # the control: not killed, the write is acknowledged
            out = dict(steps=i + 1, write_ms_mean=1000 * statistics.mean(cost), write_ms_max=1000 * max(cost))
            if system == "axi": out["bytes"] = os.path.getsize(target)
            else:
                out["wal_bytes"] = os.path.getsize(target + "-wal") if os.path.exists(target + "-wal") else 0
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)"); conn.close(); out["bytes"] = os.path.getsize(target)
            announce("ACK " + json.dumps(out)); return


# ---------------------------------------------------------------- the fresh process that reads what is on disk
def recover(system, target, chat):
    """What a restarted host does. axi: load the file. sqlite: read the journal and replay it through the same host loop (a question never changes the list, so only the messages are replayed).
    -> (the host holding the recovered list, the journal rows or None)."""
    if system == "axi": return AxiState.load(target, chat, about=ABOUT, max_reasks=0), None
    conn = sqlite3.connect(target); rows = conn.execute("SELECT step, kind, message, reply FROM journal ORDER BY step").fetchall(); conn.close()
    cur = {"r": ""}; desk = AxiState(lambda m: cur["r"], about=ABOUT, max_reasks=0)
    for _, kind, message, reply in rows:
        if kind != "query": cur["r"] = reply; desk.step(message)
    desk.chat = chat
    return desk, rows


def reader(system, target, cut, point):
    steps, truth = build(); ref_states, ref_prompts = reference()
    before = truth[cut - 1] if cut > 0 else {}; after = truth[cut]
    new_revision = point in ("after", "ack"); expected = after if new_revision else before; rows_expected = cut + 1 if new_revision else cut
    t = time.perf_counter(); desk, rows = recover(system, target, Chat()); recover_ms = 1000 * (time.perf_counter() - t)
    got = _clean(desk.state)
    out = dict(recover_ms=recover_ms, step_changed_the_list=(before != after),
               recovered_expected=(got == expected) and (rows is None or [r[0] for r in rows] == list(range(rows_expected))))

    def resume(first, redelivered):
        """Continue to step 400 from a fresh copy of what was recovered, delivering the message of step `first` next.
        -> (held list true at every step, prompts from `first` on equal to the uninterrupted run's [the redelivered step's own prompt is reported apart], final list the same, that step's prompt the same)."""
        ch = Chat(); d, _ = recover(system, target, ch); ok = same = True; first_same = None
        for i in range(first, N):
            ch.cur = i; run_step(d, steps[i]); ok &= (_clean(d.state) == truth[i])
            if i == first: first_same = (ch.sent[i] == ref_prompts[i])
            if i != first or not redelivered: same &= (ch.sent[i] == ref_prompts[i])
        return ok, same, _clean(d.state) == ref_states[-1], first_same

    if point == "before":                                                   # the write was not acknowledged and is not on disk: deliver the message again
        ok, same, final, fp = resume(cut, False)
        out.update(held_true_to_the_end=ok, prompts_same_to_the_end=same, final_same=final, redelivered_prompt_same=fp)
    elif point == "after":                                                  # the write is on disk but was not acknowledged: deliver the message again to the list that holds it
        ok, same, final, fp = resume(cut, True)
        out.update(held_true_to_the_end=ok, prompts_same_after_redelivery=same, final_same=final, redelivered_prompt_same=fp)
        if cut + 1 < N: ok2, same2, final2, _ = resume(cut + 1, False)     # the other reading: the host learned that the write was committed and goes on
        else: ok2, same2, final2 = True, True, got == ref_states[-1]
        out.update(no_redelivery_held_true_to_the_end=ok2, no_redelivery_prompts_same=same2, no_redelivery_final_same=final2)
    else:                                                                   # the control: the write was acknowledged
        if cut + 1 < N: ok, same, final, _ = resume(cut + 1, False)
        else: ok, same, final = True, True, got == ref_states[-1]
        out.update(held_true_to_the_end=ok, prompts_same_to_the_end=same, final_same=final)
    print(json.dumps(out))


# ---------------------------------------------------------------- the parent
def env(): return dict(os.environ, PYTHONPATH=PYDIR + os.pathsep + os.environ.get("PYTHONPATH", ""))


def one_run(system, cut, point, wd, sync="FULL"):
    work = tempfile.mkdtemp(dir=wd); target = os.path.join(work, "held.json" if system == "axi" else "journal.db")
    p = subprocess.Popen([sys.executable, "-m", "axi.experiments.forced_stop", "child", system, target, str(cut), point, sync], stdout=subprocess.PIPE, text=True, env=env())
    timer = threading.Timer(300, p.kill); timer.start()
    try:
        line = p.stdout.readline().strip()
        if point == "ack": p.wait(); res = dict(acked=line.startswith("ACK"), returncode=p.returncode, **(json.loads(line[4:]) if line.startswith("ACK") else {}))
        else:
            if line == "READY": os.kill(p.pid, signal.SIGKILL)
            p.wait(); res = dict(killed=(p.returncode == -signal.SIGKILL), returncode=p.returncode, tmp_left=os.path.exists(target + ".tmp"))
    finally: timer.cancel()
    if point != "ack" and not res["killed"]: res["error"] = "the child did not reach its stop point"; return res
    r = subprocess.run([sys.executable, "-m", "axi.experiments.forced_stop", "reader", system, target, str(cut), point], capture_output=True, text=True, env=env())
    if r.returncode: res["error"] = r.stderr[-400:]; return res
    res.update(json.loads(r.stdout.strip().splitlines()[-1])); res["cut"] = cut; return res


def summarize(runs, point):
    ok = [r for r in runs if "error" not in r]; n = len(runs)
    s = dict(runs=n, errors=n - len(ok), recovered_the_expected_revision=sum(r["recovered_expected"] for r in ok), steps_where_the_step_changed_the_list=sum(r["step_changed_the_list"] for r in ok),
             final_same_as_uninterrupted=sum(r["final_same"] for r in ok))
    if point == "after":
        s.update(held_true_at_every_step_after_redelivery=sum(r["held_true_to_the_end"] for r in ok), prompts_same_after_redelivery=sum(r["prompts_same_after_redelivery"] for r in ok),
                 redelivered_prompt_same=sum(bool(r["redelivered_prompt_same"]) for r in ok), no_redelivery_held_true=sum(r["no_redelivery_held_true_to_the_end"] for r in ok),
                 no_redelivery_prompts_same=sum(r["no_redelivery_prompts_same"] for r in ok), no_redelivery_final_same=sum(r["no_redelivery_final_same"] for r in ok))
    else:
        s.update(held_true_at_every_step_to_the_end=sum(r["held_true_to_the_end"] for r in ok), prompts_same_at_every_step_to_the_end=sum(r["prompts_same_to_the_end"] for r in ok))
    if point == "before": s["orphan_tmp_file_left_unread"] = sum(r.get("tmp_left", False) for r in ok)
    if point != "ack": s["killed_by_sigkill"] = sum(r.get("killed", False) for r in runs)
    else: s["acknowledged"] = sum(r.get("acked", False) for r in runs)
    ms = [r["recover_ms"] for r in ok]
    if ms: s["recover_ms_median"] = statistics.median(ms); s["recover_ms_max"] = max(ms)
    late = [r["recover_ms"] for r in ok if r["cut"] >= N - 20]
    if late: s["recover_ms_median_last_20_steps"] = statistics.median(late)
    return s


def cut_points(every):
    cs = list(range(0, N, every)); return cs + ([N - 1] if cs[-1] != N - 1 else [])


def measure(every=1, control_every=20, workers=2, log=None):
    out = {}; t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("RESTART_TMP")) as wd, ThreadPoolExecutor(max_workers=workers) as ex:
        for system in ("axi", "sqlite"):
            out[system] = {}
            for point in ("before", "after"):
                futs = [ex.submit(one_run, system, c, point, wd) for c in cut_points(every)]
                runs = [f.result() for f in futs]; out[system][point] = summarize(runs, point)
                if log: log(f"{system} {point}: {out[system][point]}")
            runs = [f.result() for f in [ex.submit(one_run, system, c, "ack", wd) for c in cut_points(control_every)]]
            out[system]["control_not_killed"] = summarize(runs, "ack")
            last = [r for r in runs if r.get("cut") == N - 1]
            if last: out[system]["whole_run_of_400_steps"] = {k: last[0][k] for k in ("write_ms_mean", "write_ms_max", "bytes") + (("wal_bytes",) if system == "sqlite" else ())}
        for sync in ("OFF",):                                              # the same journal with no fsync, for a like-for-like reading of the write cost against AxiState.save
            r = one_run("sqlite", N - 1, "ack", wd, sync); out["sqlite"]["whole_run_of_400_steps_synchronous_" + sync.lower()] = {k: r[k] for k in ("write_ms_mean", "write_ms_max", "bytes", "wal_bytes")}
    out["seconds"] = time.perf_counter() - t0
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child": return child(argv[1], argv[2], int(argv[3]), argv[4], argv[5] if len(argv) > 5 else "FULL")
    if argv and argv[0] == "reader": return reader(argv[1], argv[2], int(argv[3]), argv[4])
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--every", type=int, default=1); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args(argv)
    out = measure(a.every, workers=a.workers, log=lambda s: print(s, file=sys.stderr, flush=True)); text = json.dumps(out, indent=1, default=str); print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(text + "\n")


if __name__ == "__main__":
    main()
