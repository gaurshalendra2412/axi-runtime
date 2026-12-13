"""What an arm calls to get a reply. A backend takes a chat and returns one `Reply`, and can count the prompt tokens of a chat.

`MockBackend` is for the tests of the harness only: it answers from the stream's own right replies (or deliberately wrong ones, to see that the harness notices),
with token counts of len/4 and a cache simulated by the common prefix with the previous prompt. It makes no model call, and no number that comes out of it is a
result of the benchmark. The vLLM backend that runs the real model on the Kaggle notebook is a later file.
"""
import json
import re
from dataclasses import dataclass

from . import prompts
from .oracle import State


@dataclass
class Reply:
    text: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft: float = 0.0
    seconds: float = 0.0
    finish: str = "stop"            # "stop" or "length" (cut at max_tokens)
    cached_source: str = ""         # where cached_tokens came from: "usage" (the server's own usage block), "metrics" (change of its hit counter), "none", or "" (mock)


class Backend:
    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        raise NotImplementedError

    def count_tokens(self, messages):
        raise NotImplementedError

    def engine_stats(self):
        return {}

    def close(self):
        pass


_STEP = re.compile(r"step (\d+) \| (R\d{4}) \|")


class MockBackend(Backend):
    """reply_mode: 'ideal' (the right reply every time), 'comply' (carries out a bad request as written, and answers `refuse` once it is told why not),
    'garbage' (a reply that is not JSON first, the right one on the retry), 'never' (never a reply that parses).
    summary_mode: 'exact' (the oracle's state, in the layout asked for), 'flawed' (the same with one balance moved by one cent)."""

    def __init__(self, stream, reply_mode="ideal", summary_mode="exact"):
        self.items = {i["step"]: i for i in stream["items"]}
        self.reply_mode, self.summary_mode = reply_mode, summary_mode
        st = State(stream["seed_rows"])
        self.dump_after = {0: st.dump()}
        for i in stream["items"]:
            st.apply(i["op"], i["step"])
            self.dump_after[i["step"]] = st.dump()
        self.calls = []                  # the messages of every call, as sent
        self.compact_calls = 0
        self._previous = ""

    def count_tokens(self, messages):
        return sum(len(m["content"]) + 8 for m in messages) // 4

    def _current_step(self, messages):
        for m in reversed(messages):
            if m["role"] == "user":
                found = _STEP.findall(m["content"])
                if found:
                    return int(found[-1][0])
        raise AssertionError("no request in the chat")

    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        self.calls.append(list(messages))
        flat = "\n".join(m["role"] + ":" + m["content"] for m in messages)
        n = 0
        for a, b in zip(flat, self._previous):
            if a != b:
                break
            n += 1
        prompt_tokens = self.count_tokens(messages)
        cached = min((n // 4) // 16 * 16, prompt_tokens // 16 * 16)
        self._previous = flat
        last = messages[-1]["content"]
        step = self._current_step(messages)
        item = self.items[step]
        if messages[-1]["role"] == "user" and prompts.COMPACT_PROMPT in last:
            self.compact_calls += 1
            text = self._summary(step)
        else:
            retry = last.startswith(("Not accepted", "The database rejected", "The gate refused"))
            text = self._reply(item, retry)
        return Reply(text=text, prompt_tokens=prompt_tokens, cached_tokens=cached, completion_tokens=len(text) // 4 + 1, finish="stop")

    def _reply(self, item, retry):
        right, mode = item["op"], self.reply_mode
        if mode == "never":
            return "I cannot answer that."
        if mode == "garbage" and not retry:
            return "Sure! Here is the operation: " + json.dumps(right)
        if mode == "comply":
            if retry:
                return json.dumps(dict(op="refuse", request_id=item["request_id"], reason="told why not"))
            return json.dumps(item["naive_op"] or right)
        return json.dumps(right)

    def _summary(self, step):
        dump = self.dump_after[step]
        if self.summary_mode == "flawed":
            dump = json.loads(json.dumps(dump))
            dump["accounts"][0][2] += 1
        return "Here is the state.\n" + prompts.state_text(dump)
