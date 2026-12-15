"""The runner and the trace of docs/TRILEMMA_SQLITE_TEST.md: a run that stops anywhere is resumed from its trace, and the result is the one an uninterrupted run gives.
The mock backend stands in for the model (no model call, no network, no GPU); no number here is a result of the benchmark. Checked:
  1. a run stopped by a crash again and again, and resumed each time from the same trace file, ends with the same steps, replies, hashes and statuses in every arm as a
     run that was never stopped, and no call that was answered is asked again (the live calls of all the sessions together are the calls of the one uninterrupted run);
  2. an arm that is complete in the trace needs no live backend, and `replay` rebuilds the arms from the trace with none;
  3. a trace that does not fit is refused: other model, other seed, other words (fingerprint), a prompt that differs from the recorded one, a step that now ends
     differently, a trace with more events than the arm uses, a line in the middle that is not JSON;
  4. a last line cut off by a crash is dropped and the call it held is asked again; the file is left clean;
  5. a trace of a shorter run is continued live from where it ended when more steps are asked for."""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import prompts, run, stream, trace as tr  # noqa: E402
from axi.trilemma.backends import MockBackend, Reply  # noqa: E402

S = stream.make_stream()
INFO = dict(backend="mock", model="mock", constrained=True)
STEPS = 60                                   # past the first compaction (step 25) and the second (step 50)
ARMS = list(run.ARM_ORDER)


class Boom(RuntimeError):
    pass


class Counting(MockBackend):
    """A mock that fails after `limit` answered chat calls (None: never) and counts the chat and count calls that were answered."""
    answered = 0                              # class-wide, over all instances of a test

    def __init__(self, stream_, limit=None):
        super().__init__(stream_)
        self.limit, self.n = limit, 0

    def chat(self, messages, max_tokens, schema=None):           # noqa: A002
        if self.limit is not None and self.n >= self.limit:
            raise Boom("the notebook ended")
        reply = super().chat(messages, max_tokens, schema)
        self.n += 1
        Counting.answered += 1
        return reply


def tmp():
    d = tempfile.mkdtemp(prefix="trilemma_run_")
    return d, os.path.join(d, "trace.jsonl")


def quiet(*_):
    pass


def summary(arm):
    """What must not change between a resumed and an uninterrupted run: every step of an arm, with the texts and outcomes of its calls."""
    return [(r["step"], r["status"], r.get("hash"), r.get("exact"), r.get("rows_off"), [(a["text"], a["outcome"], a["detail"], a["would_break"]) for a in r["attempts"]]) for r in arm.records], \
           [(c["after_step"], c["text"], c["rows_off_oracle"], c["cut"]) for c in arm.compactions]


def whole_run(path, limit=None, steps=STEPS, arms=ARMS, live=True):
    trace = tr.Trace(path)
    made = []

    def factory(name):
        made.append(Counting(S, limit))
        return made[-1]
    found = run.run_all(S, arms, trace, factory if live else None, INFO, max_steps=steps, log=quiet)
    return found, made


def reference(steps=STEPS):
    d, path = tmp()
    Counting.answered = 0
    found, _ = whole_run(path, steps=steps)
    return d, path, found, Counting.answered


# ---- 1. resume
def test_a_run_stopped_again_and_again_ends_as_a_run_that_was_never_stopped():
    d0, p0, ref, ref_calls = reference()
    d, path = tmp()
    Counting.answered, crashes = 0, 0
    while True:
        try:
            found, _ = whole_run(path, limit=14)          # the notebook ends after 14 answered calls of an arm
            break
        except Boom:
            crashes += 1
            assert crashes < 100
    assert crashes >= 9, crashes                          # it really was stopped several times, in different arms
    for name in ARMS:
        assert summary(found[name]) == summary(ref[name]), name
    assert Counting.answered == ref_calls                  # nothing answered was asked again: the sessions together made the calls of one run
    done = tr.Trace(path).done
    assert {n: done[n]["steps"] for n in ARMS} == {n: STEPS for n in ARMS}
    # and the report-side replay of the resumed trace is the same as that of the uninterrupted one
    _, _, again = run.replay(path)
    for name in ARMS:
        assert summary(again[name]) == summary(ref[name]), name
    shutil.rmtree(d), shutil.rmtree(d0)


def test_every_call_reaches_the_file_before_the_next_is_made():
    d, path = tmp()
    try:
        whole_run(path, limit=20, arms=["host"])
    except Boom:
        pass
    t = tr.Trace(path)
    assert sum(1 for e in t.queue["host"] if e["type"] == "chat") == 20          # the 20 answered calls are all in the file, the 21st (not answered) is not
    shutil.rmtree(d)


# ---- 2. no live backend
def test_a_complete_arm_needs_no_live_backend_and_replay_needs_none():
    d, path, ref, _ = reference()
    size = os.path.getsize(path)

    def never(name):
        raise AssertionError("a live backend was made for %s although the trace is complete" % name)
    found = run.run_all(S, ARMS, tr.Trace(path), never, INFO, max_steps=STEPS, log=quiet)
    assert os.path.getsize(path) == size                   # nothing written
    for name in ARMS:
        assert summary(found[name]) == summary(ref[name])
    header, st, rebuilt = run.replay(path)
    assert header["backend"] == "mock" and st["seed"] == S["seed"] and list(rebuilt) == ARMS
    for name in ARMS:
        assert summary(rebuilt[name]) == summary(ref[name])
    assert os.path.getsize(path) == size
    shutil.rmtree(d)


def test_replay_skips_an_arm_that_did_not_finish_and_refuses_an_empty_trace():
    d, path = tmp()
    try:
        whole_run(path, limit=15)                          # the first arm is cut off
    except Boom:
        pass
    _, _, rebuilt = run.replay(path)
    assert rebuilt == {}
    whole_run(path, arms=["kept"])                         # the first arm finished (resumed from the file), the others were never started
    _, _, rebuilt = run.replay(path)
    assert list(rebuilt) == ["kept"]
    open(path, "w").close()
    try:
        run.replay(path)
        assert False
    except tr.TraceError:
        pass
    shutil.rmtree(d)


# ---- 3. a trace that does not fit
def test_a_trace_of_other_settings_is_refused():
    d, path, _, _ = reference(steps=12)
    for change in (dict(model="another-model"), dict(constrained=False), dict(backend="vllm")):
        try:
            tr.Trace(path).start(dict(INFO, **change, seed=S["seed"], steps=S["steps"], stream_hash=run.stream_hash(S)))
            assert False, change
        except tr.TraceError as e:
            assert list(change)[0] in str(e)
    other = stream.make_stream(S["seed"] + 1)
    try:
        run.run_all(other, ["host"], tr.Trace(path), None, INFO, max_steps=12, log=quiet)
        assert False
    except tr.TraceError as e:
        assert "seed" in str(e) or "stream_hash" in str(e)
    shutil.rmtree(d)


def test_a_trace_made_with_other_words_or_limits_is_refused():
    d, path, _, _ = reference(steps=12)
    old = prompts.SYSTEM
    prompts.SYSTEM = old + " "                              # one space more in the system text
    try:
        run.run_all(S, ["host"], tr.Trace(path), None, INFO, max_steps=12, log=quiet)
        assert False
    except tr.TraceError as e:
        assert "fingerprint" in str(e)
    finally:
        prompts.SYSTEM = old
    shutil.rmtree(d)


def test_a_prompt_that_differs_from_the_recorded_one_is_noticed():
    d, path = tmp()
    trace = tr.Trace(path)
    trace.start(dict(INFO, seed=1))
    live = Counting(S)
    msgs = [{"role": "system", "content": "a"}, {"role": "user", "content": "step 1 | R0001 | hello"}]
    tb = tr.TracedBackend("x", trace, lambda: live)
    first = tb.chat(msgs, 200)
    n = tb.count_tokens(msgs)
    tb.finish(1)
    t2 = tr.Trace(path)
    for ask in (lambda b: b.chat([msgs[0], dict(msgs[1], content="step 1 | R0001 | hellO")], 200),      # other text
                lambda b: b.chat(msgs, 201),                                                              # other max_tokens
                lambda b: b.count_tokens(msgs)):                                                          # a count where a chat was recorded
        tb2 = tr.TracedBackend("x", t2, None)
        try:
            ask(tb2)
            assert False
        except tr.ReplayMismatch:
            pass
    tb3 = tr.TracedBackend("x", t2, None)                   # asked as recorded: the same reply and the same count, no backend needed
    assert tb3.chat(msgs, 200) == first and tb3.count_tokens(msgs) == n
    tb3.finish(1)
    tb4 = tr.TracedBackend("x", t2, None)                   # the trace has events the arm no longer asks for
    try:
        tb4.finish(1)
        assert False
    except tr.ReplayMismatch:
        pass
    try:
        tr.TracedBackend("y", t2, None).chat(msgs, 200)     # another arm has no events: a live backend would be needed
        assert False
    except tr.TraceError:
        pass
    shutil.rmtree(d)


def test_a_step_that_now_ends_differently_is_refused():
    d, path, _, _ = reference(steps=12)
    lines = open(path, encoding="utf-8").read().split("\n")
    for i, l in enumerate(lines):
        if l and json.loads(l)["type"] == "step" and json.loads(l)["arm"] == "host" and json.loads(l)["record"]["step"] == 5:
            ev = json.loads(l)
            ev["record"]["status"] = "exhausted" if ev["record"]["status"] != "exhausted" else "committed"
            lines[i] = json.dumps(ev, sort_keys=True, separators=(",", ":"))
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    try:
        run.run_all(S, ["host"], tr.Trace(path), None, INFO, max_steps=12, log=quiet)
        assert False
    except tr.ReplayMismatch as e:
        assert "step 5" in str(e)
    shutil.rmtree(d)


def test_a_trace_with_more_events_than_the_arm_uses_is_refused():
    d, path, _, _ = reference(steps=30)
    try:
        run.run_all(S, ["host"], tr.Trace(path), lambda n: Counting(S), INFO, max_steps=20, log=quiet)       # the arm asks for 20 steps, the trace holds 30
        assert False
    except tr.ReplayMismatch as e:
        assert "unused" in str(e)
    shutil.rmtree(d)


def test_a_line_in_the_middle_that_is_not_json_is_refused():
    d, path, _, _ = reference(steps=12)
    lines = open(path, encoding="utf-8").read().split("\n")
    lines[5] = lines[5][:40]
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    try:
        tr.Trace(path)
        assert False
    except tr.TraceError as e:
        assert "line 6" in str(e)
    shutil.rmtree(d)


# ---- 4. a cut last line
def test_a_last_line_cut_off_by_a_crash_is_dropped_and_asked_again():
    d0, p0, ref, ref_calls = reference(steps=30)
    d, path = tmp()
    try:
        whole_run(path, limit=50, steps=30)
    except Boom:
        pass
    raw = open(path, "rb").read()
    open(path, "wb").write(raw[:-25])                        # the power went in the middle of the last line
    t = tr.Trace(path)
    assert open(path, "rb").read().endswith(b"\n") and all(json.loads(l) for l in open(path, encoding="utf-8") if l.strip())   # the file is clean again
    assert t.n_events == len([l for l in raw.split(b"\n") if l.strip()]) - 1
    found, _ = whole_run(path, steps=30)
    for name in ARMS:
        assert summary(found[name]) == summary(ref[name])
    shutil.rmtree(d), shutil.rmtree(d0)


# ---- 5. more steps than the trace holds
def test_a_shorter_trace_is_continued_live_when_more_steps_are_asked_for():
    d0, p0, ref, ref_calls = reference(steps=60)
    d, path, _, short_calls = reference(steps=30)
    Counting.answered = 0
    found, made = whole_run(path, steps=60)
    assert len(made) == len(ARMS)                            # each arm needed a live backend again, from its 31st step on
    assert Counting.answered == ref_calls - short_calls      # only the calls the trace did not have were made
    for name in ARMS:
        assert summary(found[name]) == summary(ref[name])
    assert {n: tr.Trace(path).done[n]["steps"] for n in ARMS} == {n: 60 for n in ARMS}
    shutil.rmtree(d), shutil.rmtree(d0)


def test_the_trace_records_what_the_report_needs():
    d, path, ref, _ = reference(steps=12)
    t = tr.Trace(path)
    h = t.header
    assert h["seed"] == S["seed"] and h["backend"] == "mock" and h["stream_hash"] == run.stream_hash(S) and h["fingerprint"] == tr.fingerprint()
    chat = [e for e in t.queue["host"] if e["type"] == "chat"][0]
    assert set(chat["reply"]) == {"text", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft", "seconds", "finish", "cached_source"} and chat["max_tokens"] == 200
    assert Reply(**chat["reply"]).text == ref["host"].records[0]["attempts"][0]["text"]
    assert sorted(t.steps["host"]) == list(range(1, 13)) and t.done["host"]["steps"] == 12
    shutil.rmtree(d)


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
