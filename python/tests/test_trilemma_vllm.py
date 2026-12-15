"""The vLLM backend of docs/TRILEMMA_SQLITE_TEST.md, checked against a FAKE server on this machine: a small HTTP server in this file that speaks the parts of vLLM's
OpenAI-compatible API the backend uses (as read from vLLM's documentation). No vLLM, no model, no GPU and no outside network is involved, and the fake proves only that the
client does what the documentation says it should: whether a real vLLM answers as documented is shown by the first run on the Kaggle notebook (the smoke run), not here.
Checked:
  1. the request: temperature 0, seed 0, max_tokens, streaming with usage, the grammar as a `json_schema` `response_format` with every `oneOf` sent as `anyOf` (nothing else
     changed), no grammar for the compaction call or when the grammar is switched off;
  2. the reply: text assembled from the stream, usage, first-token time, finish reason (`length` kept), a missing usage block is an error;
  3. cached tokens: the server's usage figure when it gives one, the change of the server's prefix-cache hit counter across the call when it gives null, 0 with the source
     "none" when it has neither;
  4. errors: a 5xx is tried again (and the error is raised when it keeps failing), a 4xx is not tried again and carries the server's words;
  5. token counts: the server's /tokenize; the model's tokenizer if there is none; an estimate if there is neither; the way of counting is never changed half-way;
  6. /metrics parsing and the engine counters kept at the end of an arm;
  7. `VLLMServer`: the command line with the flags of the plan page, started and stopped (a fake `vllm` program on the PATH), a clear error when the program is missing or
     exits, and the backend it hands to an arm."""
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import vllm_backend as vb  # noqa: E402
from axi.trilemma.backends import Reply  # noqa: E402
from axi.trilemma.parse import reply_schema  # noqa: E402

MSGS = [{"role": "system", "content": "rules"}, {"role": "user", "content": "step 1 | R0001 | hello"}]


class Fake:
    """The behaviour of the fake server for one test; `seen` is what it was asked."""

    def __init__(self, **kw):
        self.cached = 48                 # usage.prompt_tokens_details.cached_tokens (None: null; "absent": no details block)
        self.hits_per_call = 32          # how far the /metrics hit counter moves in a chat call
        self.metrics_ok = True
        self.tokenize = "ok"             # ok, 404, 500, then (ok once, then 503)
        self.fail_chat = []              # statuses to answer with before the first good chat answer
        self.usage = True
        self.finish = "stop"
        self.pieces = ["{\"op\":", "\"refuse\"", "}"]
        self.hits, self.queries, self.preempt = 100, 400, 3
        self.seen = []
        self.tokenize_calls = 0
        self.__dict__.update(kw)


def serve(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            fake.seen.append(("GET", self.path, None))
            if self.path == "/health":
                self._send(200, "")
            elif self.path == "/v1/models":
                self._send(200, {"data": [{"id": "fake-model"}]})
            elif self.path == "/metrics":
                if not fake.metrics_ok:
                    return self._send(404, "no")
                self._send(200, "# HELP vllm:prefix_cache_hits_total x\n# TYPE vllm:prefix_cache_hits_total counter\n"
                                'vllm:prefix_cache_hits_total{engine="0",model_name="fake-model"} %d.0\n'
                                'vllm:prefix_cache_hits_created{engine="0",model_name="fake-model"} 1.7e9\n'
                                'vllm:prefix_cache_queries_total{engine="0",model_name="fake-model"} %d.0\n'
                                'vllm:num_preemptions_total{engine="0",model_name="fake-model"} %d.0\n' % (fake.hits, fake.queries, fake.preempt), "text/plain")
            else:
                self._send(404, "unknown")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
            fake.seen.append(("POST", self.path, body))
            if self.path == "/tokenize":
                fake.tokenize_calls += 1
                mode = fake.tokenize
                if mode == "404" or (mode == "then503" and fake.tokenize_calls > 1):
                    return self._send(404 if mode == "404" else 503, "no tokenize")
                if mode == "500":
                    return self._send(500, "broken")
                return self._send(200, {"count": 77, "tokens": [1] * 77, "max_model_len": 32768})
            if self.path != "/v1/chat/completions":
                return self._send(404, "unknown")
            if fake.fail_chat:
                code = fake.fail_chat.pop(0)
                return self._send(code, {"error": {"message": "the fake says %d" % code}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            out = lambda obj: self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n") or self.wfile.flush()
            out({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
            time.sleep(0.05)
            for p in fake.pieces:
                out({"choices": [{"delta": {"content": p}, "finish_reason": None}]})
            out({"choices": [{"delta": {}, "finish_reason": fake.finish}]})
            if fake.usage:
                usage = {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129}
                if fake.cached != "absent":
                    usage["prompt_tokens_details"] = {"cached_tokens": fake.cached}
                out({"choices": [], "usage": usage})
            fake.hits += fake.hits_per_call
            out(b"[DONE]")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1]


class fast:
    """No waiting between tries inside the backend."""

    def __enter__(self):
        self.old = vb.time.sleep
        vb.time.sleep = lambda s: None

    def __exit__(self, *a):
        vb.time.sleep = self.old


def backend(fake, **kw):
    srv, url = serve(fake)
    b = vb.VLLMBackend(url, "fake-model", **kw)
    b._srv = srv
    return b


def chats(fake):
    return [body for m, path, body in fake.seen if path == "/v1/chat/completions"]


# ---- 1. the request
def test_the_request_has_the_sampling_the_stream_and_the_grammar_the_plan_page_names():
    fake = Fake()
    b = backend(fake)
    schema = reply_schema()
    b.chat(MSGS, 200, schema)
    (req,) = chats(fake)
    assert (req["temperature"], req["seed"], req["max_tokens"], req["stream"], req["model"]) == (0, 0, 200, True, "fake-model")
    assert req["stream_options"] == {"include_usage": True} and req["messages"] == MSGS
    rf = req["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True and rf["json_schema"]["name"]
    sent = json.dumps(rf["json_schema"]["schema"], sort_keys=True)
    assert "oneOf" not in sent and "anyOf" in sent
    assert sent == json.dumps(json.loads(json.dumps(schema, sort_keys=True).replace('"oneOf"', '"anyOf"')), sort_keys=True)     # nothing else was changed
    assert "oneOf" in json.dumps(schema)                                                         # and the arms' own schema was not changed in place
    b.chat(MSGS, 6000, None)                                                                     # the compaction call: free text
    assert "response_format" not in chats(fake)[1] and chats(fake)[1]["max_tokens"] == 6000


def test_the_grammar_is_not_sent_when_it_is_switched_off():
    fake = Fake()
    b = backend(fake, constrained=False)
    b.chat(MSGS, 200, reply_schema())
    assert "response_format" not in chats(fake)[0]


def test_engine_schema_changes_only_one_of_to_any_of():
    s = {"oneOf": [{"type": "object", "properties": {"op": {"const": "a"}, "x": {"oneOf": [{"type": "integer"}, {"type": "null"}]}}}], "other": [1, {"oneOf": []}]}
    before = json.dumps(s, sort_keys=True)
    out = vb.engine_schema(s)
    assert json.dumps(s, sort_keys=True) == before
    assert json.dumps(out, sort_keys=True) == before.replace("oneOf", "anyOf")
    real = reply_schema()
    assert json.dumps(vb.engine_schema(real), sort_keys=True) == json.dumps(real, sort_keys=True).replace("oneOf", "anyOf")


# ---- 2. the reply
def test_the_reply_is_assembled_from_the_stream():
    fake = Fake(finish="stop")
    b = backend(fake)
    r = b.chat(MSGS, 200, reply_schema())
    assert isinstance(r, Reply) and r.text == '{"op":"refuse"}' and r.finish == "stop"
    assert (r.prompt_tokens, r.completion_tokens, r.cached_tokens, r.cached_source) == (120, 9, 48, "usage")
    assert 0.04 < r.ttft <= r.seconds < 5                                                 # the first token came after the fake's pause, before the end
    cut = backend(Fake(finish="length")).chat(MSGS, 5, None)
    assert cut.finish == "length"
    odd = backend(Fake(finish="tool_calls")).chat(MSGS, 5, None)
    assert odd.finish == "stop"
    try:
        backend(Fake(usage=False)).chat(MSGS, 200, None)
        assert False
    except vb.BackendError as e:
        assert "usage" in str(e)


# ---- 3. cached tokens
def test_cached_tokens_come_from_usage_then_from_the_hit_counter_then_are_zero_and_say_so():
    fake = Fake(cached=64)
    r = backend(fake).chat(MSGS, 200, None)
    assert (r.cached_tokens, r.cached_source) == (64, "usage")
    fake = Fake(cached=None, hits_per_call=32)
    r = backend(fake).chat(MSGS, 200, None)
    assert (r.cached_tokens, r.cached_source) == (32, "metrics")                          # the change of the hit counter across this one call
    fake = Fake(cached="absent", hits_per_call=48)
    r = backend(fake).chat(MSGS, 200, None)
    assert (r.cached_tokens, r.cached_source) == (48, "metrics")
    b = backend(fake)
    a, c = b.chat(MSGS, 200, None), b.chat(MSGS, 200, None)
    assert a.cached_tokens == c.cached_tokens == 48                                        # each call counts its own change, not the total since the start
    fake = Fake(cached=None, metrics_ok=False)
    r = backend(fake).chat(MSGS, 200, None)
    assert (r.cached_tokens, r.cached_source) == (0, "none")
    fake = Fake(cached=0)
    r = backend(fake).chat(MSGS, 200, None)
    assert (r.cached_tokens, r.cached_source) == (0, "usage")                              # a real 0 is not "missing"


# ---- 4. errors
def test_a_server_error_is_tried_again_and_a_client_error_is_not():
    with fast():
        fake = Fake(fail_chat=[503, 500])
        r = backend(fake).chat(MSGS, 200, None)
        assert r.text and len([1 for m, p, b in fake.seen if p == "/v1/chat/completions"]) == 3
        fake = Fake(fail_chat=[503, 503, 503, 503])
        try:
            backend(fake).chat(MSGS, 200, None)
            assert False
        except vb.BackendError as e:
            assert "503" in str(e) and len([1 for m, p, b in fake.seen if p == "/v1/chat/completions"]) == 3
        fake = Fake(fail_chat=[400, 200])
        try:
            backend(fake).chat(MSGS, 200, None)
            assert False
        except vb.BackendError as e:
            assert "400" in str(e) and "the fake says 400" in str(e) and len([1 for m, p, b in fake.seen if p == "/v1/chat/completions"]) == 1
        dead = vb.VLLMBackend("http://127.0.0.1:9", "fake-model", attempts=2)                # nothing listens there
        try:
            dead.chat(MSGS, 200, None)
            assert False
        except vb.BackendError as e:
            assert "unreachable" in str(e)
        assert dead.ready() is False and dead.metrics() == {}


# ---- 5. token counts
class Tok:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        return "".join("<%s>%s" % (m["role"], m["content"]) for m in messages) + "<assistant>"

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": list(range(len(text.split("<")) - 1))}


def test_prompt_tokens_are_counted_by_the_server_then_by_the_models_tokenizer_then_estimated():
    fake = Fake()
    b = backend(fake)
    assert b.count_tokens(MSGS) == 77 and b.count_method == "tokenize"
    req = [body for m, p, body in fake.seen if p == "/tokenize"][0]
    assert req["messages"] == MSGS and req["add_generation_prompt"] is True and req["model"] == "fake-model"
    fake = Fake(tokenize="404")
    b = backend(fake, tokenizer=Tok())
    assert b.count_tokens(MSGS) == 3 and b.count_method == "transformers"                  # <system>, <user>, <assistant>
    assert b.count_tokens(MSGS) == 3 and fake.tokenize_calls == 1                          # decided once, not asked again
    b = backend(Fake(tokenize="404"))
    b._tokenizer, b._tokenizer_tried = None, True                                          # no tokenizer to be had
    n = b.count_tokens(MSGS)
    assert b.count_method == "estimate" and n == int((len("rules") + 8 + len("step 1 | R0001 | hello") + 8) / 3.2)


def test_the_way_of_counting_is_never_changed_half_way_through_a_run():
    with fast():
        fake = Fake(tokenize="then503")
        b = backend(fake, tokenizer=Tok())
        assert b.count_tokens(MSGS) == 77
        try:
            b.count_tokens(MSGS)                                                           # /tokenize answered once and now does not
            assert False
        except vb.BackendError as e:
            assert "one source" in str(e)
        assert b.count_method == "tokenize"


# ---- 6. metrics
def test_prometheus_text_is_read_and_the_engine_counters_are_kept():
    text = ("# HELP a b\n# TYPE a counter\n"
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 12.0\n'
            'vllm:prefix_cache_hits_total{engine="1",model_name="m"} 8.0\n'
            'vllm:prefix_cache_hits_created{engine="0"} 1.7e9\n'
            "vllm:num_preemptions 5\n"
            "vllm:weird 1e3\nvllm:nan NaN\nbroken line here\n")
    m = vb.parse_metrics(text)
    assert m["vllm:prefix_cache_hits_total"] == 20.0 and "vllm:prefix_cache_hits_created" not in m and m["vllm:weird"] == 1000.0 and m["vllm:nan"] != m["vllm:nan"]
    assert vb.metric(m, "vllm:prefix_cache_hits") == 20.0 and vb.metric(m, "vllm:num_preemptions") == 5 and vb.metric(m, "vllm:absent") is None
    fake = Fake()
    b = backend(fake)
    b.count_tokens(MSGS)
    assert b.engine_stats() == {"preemptions": 3.0, "prefix_cache_queries": 400.0, "prefix_cache_hits": 100.0, "count_method": "tokenize"}
    assert backend(Fake(metrics_ok=False)).engine_stats()["preemptions"] is None


# ---- 7. the server process
def fake_vllm(directory, exit_code=None):
    """A `vllm` program for the PATH: records its arguments, then serves /health on the port it was given (or exits with a code)."""
    script = os.path.join(directory, "vllm")
    with open(script, "w") as f:
        f.write("#!%s\n" % sys.executable)
        f.write("import json, sys\n")
        f.write("open(%r, 'w').write(json.dumps(sys.argv[1:]))\n" % os.path.join(directory, "argv.json"))
        if exit_code is not None:
            f.write("print('the fake vllm: no such model, giving up'); sys.exit(%d)\n" % exit_code)
        else:
            f.write("from http.server import BaseHTTPRequestHandler, HTTPServer\n"
                    "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                    "class H(BaseHTTPRequestHandler):\n"
                    "    def log_message(self, *a): pass\n"
                    "    def do_GET(self):\n"
                    "        self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()\n"
                    "HTTPServer(('127.0.0.1', port), H).serve_forever()\n")
    os.chmod(script, os.stat(script).st_mode | stat.S_IEXEC)
    return script


def free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_the_server_command_has_the_flags_of_the_plan_page():
    srv = vb.VLLMServer("Qwen/Qwen2.5-14B-Instruct-AWQ", port=8123, log_path="x.log")
    assert srv.cmd == ["vllm", "serve", "Qwen/Qwen2.5-14B-Instruct-AWQ", "--dtype", "half", "--tensor-parallel-size", "2", "--enable-prefix-caching", "--max-model-len", "32768",
                       "--enable-prompt-tokens-details", "--port", "8123"]
    page = open(os.path.join(HERE, "..", "..", "docs", "TRILEMMA_SQLITE_TEST.md"), encoding="utf-8").read()
    assert "`--dtype half --tensor-parallel-size 2 --enable-prefix-caching --max-model-len 32768`" in page
    assert vb.VLLMServer("m", tp=1, max_len=1000, extra=["--x"]).cmd[-1] == "--x"
    assert srv.backend.base == "http://127.0.0.1:8123" and srv.backend.model == "Qwen/Qwen2.5-14B-Instruct-AWQ" and srv.backend.constrained is True
    assert vb.VLLMServer("m", constrained=False).backend.constrained is False


def test_the_server_is_started_waited_for_and_stopped_and_its_errors_are_clear():
    d = tempfile.mkdtemp(prefix="trilemma_vllm_")
    old_path = os.environ["PATH"]
    try:
        fake_vllm(d)
        os.environ["PATH"] = d + os.pathsep + old_path
        port = free_port()
        srv = vb.VLLMServer("fake/model", port=port, log_path=os.path.join(d, "server.log"), tp=2)
        real_sleep = time.sleep
        vb.time.sleep = lambda s: real_sleep(0.1)
        try:
            with srv as running:
                assert running is srv and srv.proc.poll() is None and srv.backend.ready() is True
                argv = json.load(open(os.path.join(d, "argv.json")))
                assert argv == srv.cmd[1:] and argv[:2] == ["serve", "fake/model"] and "--enable-prefix-caching" in argv and argv[argv.index("--port") + 1] == str(port)
                proc = srv.proc
            assert proc.poll() is not None and srv.proc is None and srv.backend.ready() is False          # stopped when the block ended
            srv.stop()                                                                                    # stopping twice is harmless
            fake_vllm(d, exit_code=3)
            bad = vb.VLLMServer("fake/model", port=free_port(), log_path=os.path.join(d, "bad.log"))
            try:
                bad.start()
                assert False
            except vb.BackendError as e:
                assert "exited with code 3" in str(e) and "giving up" in str(e)
            slow = vb.VLLMServer("fake/model", port=free_port(), log_path=os.path.join(d, "slow.log"))
            fake_vllm(d)
            slow.backend.ready = lambda: False
            try:
                slow.start(wait=0.5)
                assert False
            except vb.BackendError as e:
                assert "not ready" in str(e) and slow.proc is None
        finally:
            vb.time.sleep = real_sleep
        empty = os.path.join(d, "empty")
        os.mkdir(empty)
        os.environ["PATH"] = empty                                                                        # a PATH with no vllm in it
        try:
            vb.VLLMServer("m", log_path=os.path.join(d, "none.log")).start()
            assert False
        except vb.BackendError as e:
            assert "pip install vllm" in str(e)
    finally:
        os.environ["PATH"] = old_path
        shutil.rmtree(d)


def test_the_server_object_is_the_backend_an_arm_talks_to():
    fake = Fake()
    srv, url = serve(fake)
    s = vb.VLLMServer("fake-model", port=int(url.rsplit(":", 1)[1]))
    r = s.chat(MSGS, 200, reply_schema())
    assert r.text and s.count_tokens(MSGS) == 77 and s.engine_stats()["preemptions"] == 3.0
    s.close()                                                                                             # no process was started: closing is harmless


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
