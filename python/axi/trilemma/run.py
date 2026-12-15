"""The runner of docs/TRILEMMA_SQLITE_TEST.md: the three arms, one after the other, on one stream, with every call written to a trace as it happens.

`run_all(...)` runs the arms named, in order. It can be stopped at any moment (the notebook ends, a request fails, the machine goes) and started again with the same
trace file: each arm is run again from step 1 against what the trace already holds (see trace.py), so nothing already answered is asked again, and the arm goes on live
from the first call the trace does not have. An arm that is complete in the trace is not run live at all, so no server is started for it. `replay(...)` is the same with
no live backend: it rebuilds the arms from a finished trace, which is how the report is made.
"""
import time

from . import arms as arms_mod
from .stream import make_stream, stream_hash
from .trace import ReplayMismatch, Trace, TracedBackend, TraceError

ARM_ORDER = ("kept", "compacted", "host")


def _on_step(trace, name, recorded, tb, log, total, t0):
    def on_step(arm, rec):
        old = recorded.get(rec["step"])
        if old is None:
            trace.append(dict(type="step", arm=name, record=rec))
            recorded[rec["step"]] = rec
        elif (old.get("hash"), old["status"], len(old["attempts"])) != (rec.get("hash"), rec["status"], len(rec["attempts"])):
            raise ReplayMismatch("arm %r step %d: the step now ends differently from the one in the trace" % (name, rec["step"]))
        if tb.live is not None and rec["step"] % 10 == 0:
            done = rec["step"]
            used = time.time() - t0
            log("[%s] step %d of %d, %d s so far, about %d s to go" % (name, done, total, used, used / done * (total - done)))
    return on_step


def run_all(stream, arm_names, trace, live_factory, info, max_steps=None, log=print):
    """Run (or resume, or replay when `live_factory` is None) the arms. `live_factory(arm_name)` makes the live backend of an arm the first time the arm needs it
    and the backend's `close()` is called when the arm ends. Returns {arm name: Arm}."""
    trace.start(dict(info, seed=stream["seed"], steps=stream["steps"], stream_hash=stream_hash(stream)))
    out = {}
    for name in arm_names:
        factory = None if live_factory is None else (lambda n=name: live_factory(n))
        tb = TracedBackend(name, trace, factory)
        arm = arms_mod.ARMS[name](tb, stream)
        total = max_steps or len(stream["items"])
        done = trace.done.get(name)
        if live_factory is None:
            if not done:
                log("[%s] not in the trace" % name)
                continue
            total = done["steps"]
        if tb.replayed:
            log("[%s] %d recorded events in the trace%s" % (name, tb.replayed, "; going on live" if not done or done["steps"] < total else ""))
        arm.run(on_step=_on_step(trace, name, trace.steps.setdefault(name, {}), tb, log, total, time.time()), upto=total)
        tb.finish(len(arm.records))
        out[name] = arm
    return out


def replay(trace_path):
    """Rebuild the arms of a finished (or partly finished) trace without any model: -> (header, stream, {arm name: Arm})."""
    trace = Trace(trace_path)
    if trace.header is None:
        raise TraceError("%s holds no run" % trace_path)
    h = trace.header
    stream = make_stream(h["seed"], h["steps"])
    if stream_hash(stream) != h["stream_hash"]:
        raise TraceError("the stream rebuilt from the seed is not the one in the trace (the stream code changed)")
    info = {k: v for k, v in h.items() if k not in ("type", "version", "fingerprint", "seed", "steps", "stream_hash")}
    found = run_all(stream, [a for a in ARM_ORDER if a in trace.done], trace, None, info, log=lambda *_: None)
    return h, stream, found
