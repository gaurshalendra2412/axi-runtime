"""The trace of a run: one JSON line per event, written as it happens, enough to rebuild every arm's records without the model.

  header     once: seed, stream hash, backend (vllm or mock), model, whether the grammar was sent to the engine, a fingerprint of the words and limits the code uses
  count      a prompt-token count the arm asked for before a call (prompt hash, value)
  chat       one reply of the backend (prompt hash, max_tokens, the whole Reply: text, token counts, cached tokens, first-token time, seconds, finish)
  step       a step's record, once the step has ended (also readable by eye)
  arm_done   an arm ran to the end of its steps (steps, the engine's own counters at that point)

The arms are deterministic given the replies of the backend. So a run that stops anywhere is resumed by running the arm again from step 1 against the recorded events:
`TracedBackend` hands the recorded `count` and `chat` events back in order, checking that the arm asks for exactly the prompt it asked for then (hash), and only
when the recorded events are used up does it call the live backend and record what comes back. A trace that does not fit the code (the words changed, another seed)
is refused with the differences. The report is made the same way, with no live backend at all.
"""
import hashlib
import json
import os
from collections import deque
from dataclasses import asdict

from . import arms, prompts
from .backends import Backend, Reply
from .parse import reply_schema

VERSION = 1


class TraceError(RuntimeError):
    pass


class ReplayMismatch(TraceError):
    pass


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def phash(messages, max_tokens=None):
    return sha(json.dumps([messages, max_tokens], sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def fingerprint():
    """What the arms ask the model with, and the limits they run under: a trace made with other words or limits cannot be resumed or replayed."""
    return dict(
        system=sha(prompts.SYSTEM), compact=sha(prompts.COMPACT_PROMPT), wrapper=sha(prompts.SUMMARY_WRAPPER), schema=sha(json.dumps(reply_schema(), sort_keys=True)),
        ctx_limit=arms.CTX_LIMIT, max_new=arms.MAX_NEW, retries=arms.RETRIES, compact_every=arms.COMPACT_EVERY, keep_turns=arms.KEEP_TURNS,
        compact_max_new=arms.COMPACT_MAX_NEW)


class Trace:
    def __init__(self, path):
        self.path = path
        self.header = None
        self.queue = {}        # arm -> list of count/chat events not yet used
        self.steps = {}        # arm -> {step: record}
        self.done = {}         # arm -> last arm_done event
        self.n_events = 0
        if os.path.exists(path):
            self._read()

    def _read(self):
        with open(self.path, "rb") as f:
            lines = [l for l in f.read().split(b"\n") if l.strip()]
        kept = []
        for i, line in enumerate(lines):
            try:
                ev = json.loads(line.decode("utf-8"))
            except ValueError:
                if i == len(lines) - 1:            # a last line cut off by a crash is dropped: the call it held is asked again
                    break
                raise TraceError("%s: line %d is not JSON" % (self.path, i + 1))
            kept.append(line)
            self._take(ev)
        if len(kept) != len(lines):
            with open(self.path, "wb") as f:
                f.write(b"\n".join(kept) + b"\n")

    def _take(self, ev):
        t = ev["type"]
        if t == "header":
            self.header = ev
        elif t in ("count", "chat"):
            self.queue.setdefault(ev["arm"], []).append(ev)
        elif t == "step":
            self.steps.setdefault(ev["arm"], {})[ev["record"]["step"]] = ev["record"]
        elif t == "arm_done":
            self.done[ev["arm"]] = ev
        self.n_events += 1

    def append(self, ev):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def start(self, info):
        """Write the header of a new trace, or check that an existing trace was made by this code, this seed and this model."""
        want = dict(info, type="header", version=VERSION, fingerprint=fingerprint())
        if self.header is None:
            self.header = want
            self.append(want)
            return
        diff = [k for k in sorted(want) if k not in ("started", "engine") and want.get(k) != self.header.get(k)]
        if diff:
            raise TraceError("%s was made with other settings and cannot be resumed or replayed; differing: %s\n  trace: %s\n  now:   %s" % (
                self.path, ", ".join(diff), {k: self.header.get(k) for k in diff}, {k: want.get(k) for k in diff}))


class TracedBackend(Backend):
    """What an arm talks to: recorded events first, in order, then the live backend (made by `live_factory()` the first time it is needed)."""

    def __init__(self, arm, trace, live_factory=None):
        self.arm, self.trace, self.live_factory, self.live = arm, trace, live_factory, None
        self.pending = deque(trace.queue.get(arm, []))
        self.replayed = len(self.pending)

    def _live(self):
        if self.live is None:
            if self.live_factory is None:
                raise TraceError("the trace of arm %r ends before the arm does (%d events replayed); a live backend is needed to go on" % (self.arm, self.replayed))
            self.live = self.live_factory()
        return self.live

    def _next(self, kind, ph):
        ev = self.pending.popleft()
        if ev["type"] != kind or ev["phash"] != ph:
            raise ReplayMismatch("arm %r, recorded event %d: the arm now asks for a %s of another prompt than the one recorded (the code, the stream or the words changed)" % (
                self.arm, self.replayed - len(self.pending), kind))
        return ev

    def count_tokens(self, messages):
        ph = phash(messages)
        if self.pending:
            return self._next("count", ph)["value"]
        value = self._live().count_tokens(messages)
        self.trace.append(dict(type="count", arm=self.arm, phash=ph, value=value))
        return value

    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        ph = phash(messages, max_tokens)
        if self.pending:
            return Reply(**self._next("chat", ph)["reply"])
        reply = self._live().chat(messages, max_tokens, schema)
        self.trace.append(dict(type="chat", arm=self.arm, phash=ph, max_tokens=max_tokens, reply=asdict(reply)))
        return reply

    def finish(self, steps):
        """Called when the arm has run its steps: every recorded event must have been used; the live backend (if there was one) is closed."""
        if self.pending:
            raise ReplayMismatch("arm %r finished with %d recorded events unused" % (self.arm, len(self.pending)))
        used_live, stats = self.live is not None, {}
        if used_live:
            stats = self.live.engine_stats() if hasattr(self.live, "engine_stats") else {}
            self.live.close()
            self.live = None
        prior = self.trace.done.get(self.arm)
        if used_live or not (prior and prior["steps"] == steps):
            ev = dict(type="arm_done", arm=self.arm, steps=steps, engine=stats)
            self.trace.append(ev)
            self.trace.done[self.arm] = ev
        return self.trace.done[self.arm]
