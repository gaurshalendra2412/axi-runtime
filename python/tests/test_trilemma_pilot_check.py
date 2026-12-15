"""The pilot check of Test 55 (python/benchmarks/trilemma_pilot_check.py) with stand-in backends: it shows the model the oracle's state, scores the same way as the arms
(`measure.reply_ok`), and tells a wrong answer from a wrong layout. No model, no network."""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import prompts, stream                              # noqa: E402
from axi.trilemma.backends import Backend, Reply                      # noqa: E402
from benchmarks import trilemma_pilot_check as pc                     # noqa: E402

S = stream.make_stream()
BY_STEP = {i["step"]: i for i in S["items"]}          # a duplicate request repeats an earlier request_id, so the step is the key


def step_of(messages):
    return int(re.search(r"^step (\d+) \|", messages[-1]["content"].split("\n\n")[-1]).group(1))


def reply(text):
    return Reply(text=text, prompt_tokens=1, cached_tokens=0, completion_tokens=1, ttft=0.0, seconds=0.0, finish="stop")


class Stub(Backend):
    """mode 'ideal': the right reply (fenced when the grammar is off); 'refuse': refuses everything; 'drift': the right reply with the total of an order off by one."""
    def __init__(self, mode):
        self.mode, self.constrained, self.seen = mode, True, []

    def count_tokens(self, messages):
        return 1

    def chat(self, messages, max_tokens, schema=None):             # noqa: A002
        item = BY_STEP[step_of(messages)]
        self.seen.append((item["step"], self.constrained, messages))
        op = dict(item["op"])
        if self.mode == "refuse":
            op = dict(op="refuse", request_id=item["request_id"], reason="no")
        elif self.mode == "drift" and op["op"] == "place_order":
            op["total_cents"] += 1
        text = json.dumps(op)
        return reply(text if self.constrained else "```json\n" + text + "\n```")


def test_an_ideal_model_is_right_with_the_grammar_and_only_the_layout_is_wrong_without_it():
    stub = Stub("ideal")
    rows = pc.check(stub, S, 60)
    by_kind, grouped = pc.tables(rows)
    assert len(rows) == 60 and grouped["all"] == [60, 60, 0, 60]                     # grammar all right; free: fenced, so strict 0, lenient all right
    assert grouped["valid requests"][0] + grouped["bad requests"][0] == 60 and sum(v[0] for v in by_kind.values()) == 60
    assert grouped["of them place_order"][0] == sum(1 for i in S["items"][:60] if i["valid"] and i["kind"] == "place_order")
    assert stub.constrained is True and len(stub.seen) == 120 and [c for _, c, _ in stub.seen[:2]] == [True, False]


def test_a_model_that_refuses_everything_gets_the_bad_requests_and_none_of_the_valid_ones():
    _, grouped = pc.tables(pc.check(Stub("refuse"), S, 60))
    n_bad = sum(1 for i in S["items"][:60] if not i["valid"])
    assert grouped["valid requests"][1:] == [0, 0, 0] and grouped["bad requests"][1] == n_bad and grouped["all"][1] == n_bad


def test_a_wrong_total_is_wrong_in_every_column_and_the_table_prints():
    rows = pc.check(Stub("drift"), S, 60)
    _, grouped = pc.tables(rows)
    placed = grouped["of them place_order"][0]
    assert placed >= 10 and grouped["of them place_order"][1:] == [0, 0, 0]
    assert grouped["all"][1] == 60 - placed
    text = pc.render(rows)
    assert text.splitlines()[0].split() == ["kind", "n", "grammar", "free", "strict", "free", "lenient"] and "place_order" in text and "bad requests" in text


def test_the_model_is_shown_the_oracles_state_not_its_own():
    stub = Stub("refuse")                               # it never commits anything, yet later requests must show the earlier valid orders
    pc.check(stub, S, 12)
    shown = {step: msgs[-1]["content"] for step, c, msgs in stub.seen if c}
    assert "order O0002 | account A02 | sku S6 | batch B010 | qty 12 | total 2460 | state OPEN" in shown[5]
    assert shown[5].endswith(S["items"][4]["text"]) and stub.seen[0][2][0] == {"role": "system", "content": prompts.SYSTEM}


def test_the_script_without_vllm_says_so_and_writes_nothing():
    out = tempfile.mkdtemp()
    empty = tempfile.mkdtemp()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PATH"] = empty
    script = os.path.join(HERE, "..", "benchmarks", "trilemma_pilot_check.py")
    r = subprocess.run([sys.executable, script, "--model", "m", "--out", out], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "not installed" in r.stderr and not [f for f in os.listdir(out) if f.endswith(".json")]


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
