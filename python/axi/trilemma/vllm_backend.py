"""The vLLM backend of docs/TRILEMMA_SQLITE_TEST.md: a client of vLLM's OpenAI-compatible server, and the code that starts that server. Standard library only.

What it asks of the server (read from vLLM's documentation, and run against a real vLLM 0.35.0 server on two Tesla T4 in Run 1 of the page, seed 20261213; the result is kept in docs/results/trilemma_sqlite_20261213.json):
  POST /v1/chat/completions   temperature 0, seed 0, `max_tokens`, `stream` with `stream_options.include_usage`; the grammar goes in as
                              `response_format = {"type": "json_schema", ...}` (the same schema for every arm; `oneOf` is sent as `anyOf`, which is the same here because
                              the `op` of every variant is a different constant); the compaction call sends no schema
  POST /tokenize              the prompt tokens of a chat as the server will count them (`messages`, `add_generation_prompt`); if the server does not answer it, the
                              tokenizer of the model is used (transformers), and if that is missing too the count is an estimate and the trace says so
  GET  /metrics               Prometheus text: prefix-cache hits and queries, preemptions
  GET  /health, GET /v1/models
`usage.prompt_tokens_details.cached_tokens` is what the server reports as served from the prefix cache; it needs `--enable-prompt-tokens-details`, and some vLLM
versions return null for it. When it is null the cached tokens of a call are the change of the server's prefix-cache hit counter across that call (one request at a
time, so the change is that call's alone), and the reply says where the number came from (`cached_source`).

`VLLMServer` starts `vllm serve` with the flags of the plan page (--dtype half --tensor-parallel-size 2 --enable-prefix-caching --max-model-len 32768, plus
--enable-prompt-tokens-details and the port) and stops it. The benchmark starts a fresh server for each arm, so every arm begins with a cold prefix cache.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .backends import Backend, Reply


class BackendError(RuntimeError):
    pass


def engine_schema(schema):
    """The grammar as the engine gets it: every `oneOf` sent as `anyOf` (the variants exclude each other by the constant `op`, so the two mean the same)."""
    if isinstance(schema, dict):
        return {("anyOf" if k == "oneOf" else k): engine_schema(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [engine_schema(v) for v in schema]
    return schema


_METRIC = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(-?[0-9.]+(?:[eE][-+]?[0-9]+)?|NaN|[+-]?Inf)\s*$")


def parse_metrics(text):
    """Prometheus text -> {metric name: value summed over its label sets}."""
    out = {}
    for line in text.splitlines():
        m = _METRIC.match(line.strip())
        if m and not m.group(1).endswith("_created"):
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
            except ValueError:
                pass
    return out


def metric(values, base):
    """The value of a counter whether the server names it `base` or `base_total` (None if neither is there)."""
    for name in (base + "_total", base):
        if name in values:
            return values[name]
    return None


class VLLMBackend(Backend):
    def __init__(self, base_url, model, constrained=True, timeout=1800, attempts=3, tokenizer=None):
        self.base, self.model, self.constrained = base_url.rstrip("/"), model, constrained
        self.timeout, self.attempts = timeout, attempts
        self._tokenizer, self._tokenizer_tried = tokenizer, tokenizer is not None
        self.count_method = ""

    # ---- plumbing
    def _open(self, path, payload=None, attempts=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
        last = None
        for k in range(attempts or self.attempts):
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:500]
                if e.code < 500:
                    raise BackendError("%s answered %d: %s" % (path, e.code, body))
                last = BackendError("%s answered %d: %s" % (path, e.code, body))
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
                last = BackendError("%s unreachable: %s" % (path, e))
            time.sleep(min(5 * (k + 1), 20))
        raise last

    def _json(self, path, payload=None, attempts=None):
        with self._open(path, payload, attempts) as r:
            return json.loads(r.read().decode("utf-8"))

    def metrics(self):
        try:
            with self._open("/metrics") as r:
                return parse_metrics(r.read().decode("utf-8", "replace"))
        except BackendError:
            return {}

    def ready(self):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                return r.status == 200
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            return False

    # ---- the Backend interface
    def count_tokens(self, messages):
        if self.count_method in ("", "tokenize"):
            try:
                n = self._json("/tokenize", {"model": self.model, "messages": messages, "add_generation_prompt": True}, attempts=self.attempts if self.count_method else 1)["count"]
                self.count_method = "tokenize"
                return int(n)
            except (BackendError, KeyError, ValueError, TypeError) as e:
                if self.count_method == "tokenize":          # it worked before: one run must not switch to another way of counting half-way
                    raise BackendError("/tokenize answered before and now does not (%s); the prompt counts of one run must all come from one source" % e)
        tok = self._local_tokenizer()
        if tok:
            self.count_method = "transformers"
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)       # text first, then tokens: the return type of tokenize=True differs between versions
            return len(tok(text, add_special_tokens=False)["input_ids"])
        self.count_method = "estimate"
        return int(sum(len(m["content"]) + 8 for m in messages) / 3.2)

    def _local_tokenizer(self):
        if not self._tokenizer_tried:
            self._tokenizer_tried = True
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model)
            except Exception:       # noqa: BLE001  (no transformers, no network, no such model: fall back to the estimate)
                self._tokenizer = None
        return self._tokenizer

    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        payload = {"model": self.model, "messages": messages, "temperature": 0, "seed": 0, "max_tokens": max_tokens,
                   "stream": True, "stream_options": {"include_usage": True}}
        if schema is not None and self.constrained:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": engine_schema(schema), "strict": True}}
        before = self.metrics()
        t0 = time.perf_counter()
        ttft, parts, finish, usage = 0.0, [], "stop", {}
        with self._open("/v1/chat/completions", payload) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if not ttft:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        seconds = time.perf_counter() - t0
        if not usage:
            raise BackendError("the server sent no usage block (stream_options.include_usage)")
        cached, source = (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "usage"
        if cached is None:
            after = self.metrics()
            h0, h1 = metric(before, "vllm:prefix_cache_hits"), metric(after, "vllm:prefix_cache_hits")
            cached, source = (int(h1 - h0), "metrics") if h0 is not None and h1 is not None else (0, "none")
        reply = Reply(text="".join(parts), prompt_tokens=int(usage["prompt_tokens"]), cached_tokens=int(cached), completion_tokens=int(usage["completion_tokens"]),
                      ttft=round(ttft, 4), seconds=round(seconds, 4), finish="length" if finish == "length" else "stop")
        reply.cached_source = source
        return reply

    def engine_stats(self):
        m = self.metrics()
        return {"preemptions": metric(m, "vllm:num_preemptions"), "prefix_cache_queries": metric(m, "vllm:prefix_cache_queries"),
                "prefix_cache_hits": metric(m, "vllm:prefix_cache_hits"), "count_method": self.count_method}

    def close(self):
        pass


class VLLMServer:
    """`vllm serve` as a subprocess, with the flags of the plan page. A context manager; `.backend` is a VLLMBackend for it."""

    def __init__(self, model, port=8000, log_path="vllm_server.log", tp=2, max_len=32768, constrained=True, extra=()):
        self.model, self.port, self.log_path, self.constrained = model, port, log_path, constrained
        self.cmd = ["vllm", "serve", model, "--dtype", "half", "--tensor-parallel-size", str(tp), "--enable-prefix-caching", "--max-model-len", str(max_len),
                    "--enable-prompt-tokens-details", "--port", str(port)] + list(extra)
        self.proc = None
        self.backend = VLLMBackend("http://127.0.0.1:%d" % port, model, constrained=constrained)

    def start(self, wait=1800):
        if shutil.which("vllm") is None:
            raise BackendError("the `vllm` command is not installed (pip install vllm)")
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < wait:
            if self.proc.poll() is not None:
                raise BackendError("vllm exited with code %s while starting; the end of its log:\n%s" % (self.proc.returncode, self.tail()))
            if self.backend.ready():
                return self
            time.sleep(5)
        self.stop()
        raise BackendError("vllm was not ready after %d s; the end of its log:\n%s" % (wait, self.tail()))

    def tail(self, n=40):
        try:
            with open(self.log_path, "rb") as f:
                return "".join(l.decode("utf-8", "replace") for l in f.readlines()[-n:])
        except OSError:
            return ""

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    # the server is also the backend an arm talks to
    def chat(self, messages, max_tokens, schema=None):          # noqa: A002
        return self.backend.chat(messages, max_tokens, schema)

    def count_tokens(self, messages):
        return self.backend.count_tokens(messages)

    def engine_stats(self):
        return self.backend.engine_stats()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def close(self):
        self.stop()
