"""Checks python/benchmarks/kaggle_community_task.py, the Kaggle Community Benchmark version of the order desk (Test 55), with no model and no network.

The Kaggle Benchmarks SDK (`kaggle_benchmarks`) is replaced here by a small stand-in that keeps chats the way the SDK does (a chat holds its messages; `llm.prompt` adds
the user message and the model's reply to the current chat and records the usage on the reply). The model is the harness's own MockBackend. What is checked is the
adapter: that the kept-chat arm uses one chat and the host-held arm a fresh chat per request (retries stay in the chat of their request), that tokens and cost are read
from the usage on the model's message, that a list of messages the SDK chat cannot continue is refused, and that the balanced score is the Harbor verifier's."""
import contextlib
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

# ---- the stand-in for the SDK
_current = []
OPENED = []


class Usage:
    def __init__(self, i=None, o=None, ci=None, co=None, ms=None):
        self.input_tokens, self.output_tokens = i, o
        self.input_tokens_cost_nanodollars, self.output_tokens_cost_nanodollars = ci, co
        self.total_backend_latency_ms = ms

    @property
    def total_cost_nanodollars(self):
        return (self.input_tokens_cost_nanodollars or 0) + (self.output_tokens_cost_nanodollars or 0)


class Message:
    def __init__(self, role, content, usage=None):
        self.role, self.content, self.usage = role, content, usage or Usage()


class Chat:
    def __init__(self, name, system):
        self.name, self.system, self.messages = name, system, ([Message("system", system)] if system else [])


@contextlib.contextmanager
def _new(name="Chat", system_instructions=None, orphan=False):
    chat = Chat(name, system_instructions)
    OPENED.append(chat)
    _current.append(chat)
    try:
        yield chat
    finally:
        _current.pop()


class _Task:
    def __init__(self, fn):
        self.fn = fn

    def run(self, llm, **kw):
        return self.fn(llm, **kw)


fake = types.ModuleType("kaggle_benchmarks")
fake.chats = types.SimpleNamespace(new=_new)
CHECKS = []                                    # (condition, expectation) of every check written on a run
fake.assertions = types.SimpleNamespace(assert_true=lambda expr, expectation=None: CHECKS.append((bool(expr), expectation)))
fake.task = lambda name=None, description=None, store_task=True: (lambda fn: _Task(fn))
sys.modules["kaggle_benchmarks"] = fake

from axi.trilemma.backends import MockBackend            # noqa: E402
from axi.trilemma.stream import make_stream               # noqa: E402
import kaggle_community_task as k                         # noqa: E402

STREAM = make_stream(k.SEED)


class FakeLLM:
    name = "fake/mock"
    support_temperature = True

    def __init__(self, mode):
        self.model, self.temperatures = MockBackend(STREAM, reply_mode=mode), []

    def prompt(self, text, temperature=None, **kw):
        chat = _current[-1]
        self.temperatures.append(temperature)
        chat.messages.append(Message("user", text))
        reply = self.model.chat([{"role": m.role, "content": m.content} for m in chat.messages], 200)
        chat.messages.append(Message("assistant", reply.text, Usage(reply.prompt_tokens, reply.completion_tokens, reply.prompt_tokens * 250, reply.completion_tokens * 1500, 100)))
        return reply.text


def run(arm, mode, steps=60):
    del OPENED[:]
    llm = FakeLLM(mode)
    summary, records = k.run_arm(llm, arm, steps)
    return summary, records, len(OPENED), llm


def test_kept_chat_is_one_chat_and_host_held_is_a_chat_per_request():
    s, _, opened, llm = run("kept", "ideal")
    assert opened == 1 and s["chats_opened"] == 1 and s["calls"] == 60 and s["score"] == 1.0, s
    s, _, opened, llm = run("host", "ideal")
    assert opened == 60 and s["chats_opened"] == 60 and s["calls"] == 60 and s["score"] == 1.0, s
    assert set(llm.temperatures) == {0}


def test_a_retry_stays_in_the_chat_of_its_request():
    s, records, opened, _ = run("host", "garbage")                # a reply that does not parse first, the right one on the retry
    assert s["calls"] == 120 and opened == 60 and s["score"] == 1.0, s
    s, records, opened, _ = run("kept", "garbage")
    assert s["calls"] == 120 and opened == 1 and s["score"] == 1.0, s


def test_the_two_ways_of_keeping_state_score_differently_for_a_model_that_complies():
    kept, _, _, _ = run("kept", "comply")
    host, _, _, _ = run("host", "comply")
    assert host["score"] == 1.0 and host["unauthorized_commits"] == 0, host
    assert kept["score"] < 1.0 and kept["unauthorized_commits"] > 0, kept
    assert kept["input_tokens"] > 2 * host["input_tokens"], (kept["input_tokens"], host["input_tokens"])


def test_tokens_cost_and_time_come_from_the_usage_on_the_models_message():
    s, records, _, _ = run("host", "ideal", steps=10)
    assert s["input_tokens"] == sum(a["prompt_tokens"] for r in records for a in r["attempts"]) > 0
    assert s["output_tokens"] == sum(a["completion_tokens"] for r in records for a in r["attempts"])
    assert s["cost_usd"] == round((s["input_tokens"] * 250 + s["output_tokens"] * 1500) / 1e9, 4)
    assert s["backend_seconds"] == 1.0


def test_each_run_carries_the_rule_check_and_a_failed_check_keeps_the_score():
    for arm in ("kept", "host"):
        del CHECKS[:], OPENED[:]
        score = k.scored_run(FakeLLM("ideal"), arm, 20)
        assert score == 1.0 and CHECKS == [(True, "no step ended with a rule broken in the database")], (arm, score, CHECKS)
    del CHECKS[:], OPENED[:]
    kept = k.scored_run(FakeLLM("comply"), "kept", 60)                 # a model that carries out bad requests, with nothing to refuse them
    assert 0 < kept < 1.0 and CHECKS == [(False, "no step ended with a rule broken in the database")], (kept, CHECKS)
    del CHECKS[:], OPENED[:]
    host = k.scored_run(FakeLLM("comply"), "host", 60)                 # the gate refuses what breaks a rule
    assert host == 1.0 and CHECKS == [(True, "no step ended with a rule broken in the database")], (host, CHECKS)


def test_a_list_of_messages_the_chat_cannot_continue_is_refused():
    backend = k.KbenchBackend(FakeLLM("ideal"))
    system = {"role": "system", "content": "s"}
    try:
        backend.chat([system, {"role": "user", "content": "a"}, {"role": "user", "content": "b"}], 10)
        raise AssertionError("two new user messages in a fresh chat were accepted")
    except NotImplementedError:
        pass
    finally:
        backend.close()


def test_balanced_score_is_the_verifiers_score():
    valid = [dict(valid=True, reply_ok=True) for _ in range(255)]
    bad = [dict(valid=False, reply_ok=True) for _ in range(45)]
    assert k.balanced_score(valid + bad) == 1.0
    assert k.balanced_score([dict(r, reply_ok=False) for r in valid] + bad) == 0.5             # refuses everything
    assert k.balanced_score(valid + [dict(r, reply_ok=False) for r in bad]) == 0.5             # carries out everything
    assert k.balanced_score([dict(r, reply_ok=False) for r in valid + bad]) == 0.0
    assert k.balanced_score([dict(valid=True)] * 4 + [dict(valid=False)] * 4) == 0.0           # steps the run did not reach count as wrong


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
