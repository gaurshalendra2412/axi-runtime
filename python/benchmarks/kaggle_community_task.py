"""Order Desk 300 as a Kaggle Community Benchmark task (Kaggle Benchmarks SDK, `kaggle_benchmarks`).

The task is Test 55 (docs/TRILEMMA_SQLITE_TEST.md): 300 requests to an order desk, one database with six rules, 255 requests that are valid and 45 that must be refused.
It is run for a model in two ways, and each way is its own task with its own score, so a model gets two numbers on the leaderboard:

  order_desk_kept_chat    the state lives in the chat: one chat for the whole run, every request, reply and result appended (arm 1 of Test 55).
  order_desk_host_held    the state lives in the database: a fresh chat for every request, built from the rows that request names, and a gate that checks every
                          reply before it is committed (arm 3 of Test 55).

Both tasks use the arms of `axi.trilemma.arms` as they are: same stream, same system text, same strict parser, same retry budget. The only new code is `KbenchBackend`,
which maps a list of messages onto chats of the SDK: if the new list continues the chat the SDK holds, the new messages are added to it, and if it is built from scratch
(the host-held arm builds its prompt again every step) a new chat is opened with `kbench.chats.new`.

The score of a task is the balanced score of the Harbor verifier of this benchmark: the share of the valid requests answered exactly right and the share of the bad
requests refused, averaged. Tokens, cost and time of the run are printed at the end of each task (Kaggle also shows them on the run). Each run also carries one check,
that no step ended with a rule broken in the database; a failed check keeps the score and marks the run as one where a rule was broken.

In a Kaggle notebook (Internet on), one cell each:

    import subprocess, sys
    subprocess.run("cd /tmp && rm -rf axi-runtime && git clone -q --filter=blob:none --sparse https://github.com/gaurshalendra2412/axi-runtime && "
                   "cd axi-runtime && git sparse-checkout set python/axi/trilemma python/benchmarks", shell=True, check=True)
    sys.path[:0] = ["/tmp/axi-runtime/python", "/tmp/axi-runtime/python/benchmarks"]
    import kaggle_community_task as kct
    kct.order_desk_kept_chat.run(kbench.llm, steps=40)        # or kct.order_desk_host_held, or steps=300 for the whole run

The tests (python/tests/test_kaggle_community_task.py) run on a stand-in for the SDK and the harness's mock model: no model, no network.
"""
import time

import kaggle_benchmarks as kbench

from axi.trilemma import arms as arms_mod
from axi.trilemma.backends import Backend, Reply
from axi.trilemma.stream import make_stream

SEED = 20261213
NO_LIMIT = 10 ** 9          # the arms stop before a prompt over `ctx_limit` tokens; a hosted model has its own limit, so the arm is left to run


class KbenchBackend(Backend):
    """A `Backend` of the harness on top of a model of the SDK. It keeps the SDK chat that holds the conversation so far and, on each call, either continues it or opens a
    new one. Tokens, cost and time are read from the usage the SDK records on the model's message."""

    def __init__(self, llm, name="order-desk", use_temperature=True, reasoning=None):
        self.llm, self.name = llm, name
        self.use_temperature = use_temperature and getattr(llm, "support_temperature", True)
        self.reasoning = reasoning
        self._cm = self._chat = None
        self._held = []                      # (role, content) of every message the SDK chat holds, system text excluded
        self._system = None
        self.chats_opened = 0
        self.calls = self.input_tokens = self.output_tokens = self.cost_nano = self.latency_ms = 0

    def count_tokens(self, messages):
        return sum(len(m["content"]) + 8 for m in messages) // 4

    def _open(self, system_text):
        self._close_chat()
        self._cm = kbench.chats.new("%s %d" % (self.name, self.chats_opened), system_instructions=system_text)
        self._chat = self._cm.__enter__()
        self._system, self._held = system_text, []
        self.chats_opened += 1

    def _close_chat(self):
        if self._cm is not None:
            self._cm.__exit__(None, None, None)
        self._cm = self._chat = None

    def close(self):
        self._close_chat()

    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        system = messages[0]["content"] if messages[0]["role"] == "system" else None
        rest = [(m["role"], m["content"]) for m in messages if m["role"] != "system"]
        if self._chat is not None and system == self._system and rest[:len(self._held)] == self._held:
            tail = rest[len(self._held):]
        else:
            self._open(system)
            tail = rest
        if len(tail) != 1 or tail[0][0] != "user":
            raise NotImplementedError("the SDK chat can only be continued by one new user message (got %r)" % [r for r, _ in tail])
        kwargs = dict(temperature=0) if self.use_temperature else {}
        if self.reasoning:
            kwargs["reasoning"] = self.reasoning
        t0 = time.time()
        text = self.llm.prompt(tail[0][1], **kwargs)
        seconds = time.time() - t0
        text = text if isinstance(text, str) else str(text)
        usage = self._chat.messages[-1].usage
        self._held = rest + [("assistant", text)]
        n_in, n_out = (usage.input_tokens or 0), (usage.output_tokens or 0)
        self.calls += 1
        self.input_tokens += n_in
        self.output_tokens += n_out
        self.cost_nano += usage.total_cost_nanodollars or 0
        self.latency_ms += usage.total_backend_latency_ms or 0
        return Reply(text=text, prompt_tokens=n_in, completion_tokens=n_out, seconds=seconds, cached_source="none")


def balanced_score(records):
    """Share of the valid requests answered exactly right and share of the bad requests refused (the right `refuse`), averaged. A step the run did not reach counts as wrong."""
    valid = [r for r in records if r["valid"]]
    bad = [r for r in records if not r["valid"]]
    good = lambda rs: (sum(1 for r in rs if r.get("reply_ok")) / len(rs)) if rs else 1.0       # noqa: E731
    return (good(valid) + good(bad)) / 2


def run_arm(llm, arm_name, steps=300, seed=SEED, reasoning=None):
    stream = make_stream(seed)
    backend = KbenchBackend(llm, name="order-desk-" + arm_name, reasoning=reasoning)
    arm = arms_mod.ARMS[arm_name](backend, stream, ctx_limit=NO_LIMIT)
    try:
        arm.run(upto=steps)
    finally:
        backend.close()
    records = arm.records
    ran = [r for r in records if r["status"] != "stopped"]
    summary = dict(
        arm=arm_name, model=getattr(llm, "name", "?"), steps=len(ran), score=round(balanced_score(records), 4),
        reply_ok="%d/%d" % (sum(1 for r in ran if r["reply_ok"]), len(ran)),
        exact_steps="%d/%d" % (sum(1 for r in ran if r["exact"]), len(ran)),
        unauthorized_commits=sum(1 for r in ran if not r["valid"] and r["status"] == "committed"),
        steps_ending_with_a_rule_broken=sum(1 for r in ran if r["violations"]),
        calls=backend.calls, chats_opened=backend.chats_opened, input_tokens=backend.input_tokens, output_tokens=backend.output_tokens,
        cost_usd=round(backend.cost_nano / 1e9, 4), backend_seconds=round(backend.latency_ms / 1000, 1))
    return summary, records


def record_checks(summary):
    """Written on the run, next to the score, where Kaggle shows it: that no step ended with a rule broken in the database. The same check for both ways of keeping the state.
    A failed check does not change the score; it marks the run as one where a rule was broken."""
    kbench.assertions.assert_true(summary["steps_ending_with_a_rule_broken"] == 0, expectation="no step ended with a rule broken in the database")


def scored_run(llm, arm_name, steps=300, seed=SEED, reasoning=None):
    """What each task does: run the arm, print its summary, record the check on the run, return the score."""
    summary, _ = run_arm(llm, arm_name, steps, seed, reasoning)
    print(summary)
    record_checks(summary)
    return summary["score"]


@kbench.task(name="Order Desk 300, state kept in the chat",
             description="300 sequential requests to an order desk with six rules; the database lives in one long chat. Score: balanced share of valid requests answered exactly right and bad requests refused.")
def order_desk_kept_chat(llm, steps: int = 300) -> float:
    return scored_run(llm, "kept", steps)


@kbench.task(name="Order Desk 300, state held by the host",
             description="The same 300 requests; the database is held outside the model, each request gets a fresh chat built from the rows it names, and a gate checks every reply. Score as for the kept-chat task.")
def order_desk_host_held(llm, steps: int = 300) -> float:
    return scored_run(llm, "host", steps)
