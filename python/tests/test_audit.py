"""axi.audit against fake API servers on this machine: no model, no network, no key. The proxy must pass every call on as it came, read the usage numbers of the three big providers (streamed or not),
tell a kept chat from a prompt that is rebuilt, and keep neither message text nor key in anything it prints or saves."""
import contextlib
import gzip
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import audit as A  # noqa: E402

KEY = "sk-test-NOT-A-REAL-KEY-12345"
SECRET = "the-meeting-is-in-room-SECRET-42"


class Upstream:
    """A fake API. `fn(rec)` gets {method, path, headers (lower-case names), body} and returns (status, [(header, value)], [chunk, ...]); a chunk may also be a callable that runs between writes."""

    def __init__(self, fn):
        self.seen = []; outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a): pass

            def _go(self):
                n = int(self.headers.get("Content-Length") or 0)
                if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                    body = b""
                    while True:
                        size = int(self.rfile.readline().strip() or b"0", 16)
                        if size == 0:
                            self.rfile.readline(); break
                        body += self.rfile.read(size); self.rfile.readline()
                else:
                    body = self.rfile.read(n) if n else b""
                rec = dict(method=self.command, path=self.path, headers={k.lower(): v for k, v in self.headers.items()}, body=body); outer.seen.append(rec)
                status, headers, chunks = fn(rec)
                self.send_response(status)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Connection", "close"); self.end_headers()
                for c in chunks:
                    if callable(c):
                        c(); continue
                    self.wfile.write(c); self.wfile.flush()
                self.close_connection = True

            do_GET = do_POST = _go

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H); self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


@contextlib.contextmanager
def proxy(fn, **meter_kw):
    up = Upstream(fn); meter = A.Meter(quiet=meter_kw.pop("quiet", True), **meter_kw); srv, meter = A.serve(up.url, port=0, meter=meter)
    try:
        yield srv.server_address[1], up, meter
    finally:
        srv.shutdown(); srv.server_close(); up.close()


def call(port, method, path, body=None, headers=None, timeout=10, **kw):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout); c.request(method, path, body=body, headers=headers or {}, **kw); r = c.getresponse(); data = r.read(); h = {k.lower(): v for k, v in r.getheaders()}; c.close()
    return r.status, h, data


def j(x):
    return json.dumps(x).encode()


def snap(meter, wait=5.0):
    """The meter's calls once every call has its status: the proxy records a call's numbers just after it has sent the reply, so a test that reads at once would race it."""
    end = time.time() + wait
    while True:
        calls = meter.snapshot()
        if (calls and all(c["status"] is not None for c in calls)) or time.time() > end:
            return calls
        time.sleep(0.02)


def wait_for(pred, wait=5.0):
    end = time.time() + wait
    while not pred() and time.time() < end:
        time.sleep(0.02)


def openai_reply(prompt, cached=0, completion=7, text="ok"):
    return 200, [("Content-Type", "application/json")], [j({"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "prompt_tokens_details": {"cached_tokens": cached}}})]


def echo_openai(rec):
    body = json.loads(rec["body"]) if rec["body"] else {}
    return openai_reply(len(json.dumps(body.get("messages", []))) // 4)


def canon(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ------------------------------------------------------------------ passing calls on

def test_a_call_is_passed_on_as_it_came_and_the_reply_comes_back_as_it_was_sent():
    reply = [b'{"choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":12,"completion_tokens":3}}']
    with proxy(lambda rec: (200, [("Content-Type", "application/json"), ("X-Request-Id", "abc-123")], reply)) as (port, up, meter):
        body = j({"model": "m", "messages": [{"role": "user", "content": SECRET}], "temperature": 0.3})
        status, h, data = call(port, "POST", "/v1/chat/completions?api-version=2024-06-01", body, {"Authorization": "Bearer " + KEY, "Content-Type": "application/json", "X-Custom": "yes", "Accept-Encoding": "gzip"})
        seen = up.seen[0]
        assert status == 200 and data == reply[0] and h["x-request-id"] == "abc-123" and h["content-type"] == "application/json"
        assert seen["body"] == body and seen["method"] == "POST" and seen["path"] == "/v1/chat/completions?api-version=2024-06-01"
        assert seen["headers"]["authorization"] == "Bearer " + KEY and seen["headers"]["x-custom"] == "yes" and seen["headers"]["content-type"] == "application/json"
        assert seen["headers"]["accept-encoding"] == "identity"                                      # the one request header that is changed, so the usage numbers can be read
        assert seen["headers"]["host"] == up.url.split("//")[1]                                      # the upstream's own host, not the proxy's
        c = snap(meter)[0]; assert (c["prompt"], c["cached"], c["completion"], c["status"]) == (12, 0, 3, 200)


def test_a_body_sent_in_chunks_arrives_whole_and_a_get_route_is_passed_on_and_counted_apart():
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [j({"data": []})] if rec["method"] == "GET" else openai_reply(5)[2])) as (port, up, meter):
        payload = j({"model": "m", "messages": [{"role": "user", "content": "hello"}]})
        status, _, _ = call(port, "POST", "/v1/chat/completions", iter([payload[:10], payload[10:]]), {"Content-Type": "application/json"}, encode_chunked=True)
        assert status == 200 and up.seen[0]["body"] == payload
        status, _, data = call(port, "GET", "/v1/models"); assert status == 200 and json.loads(data) == {"data": []}
        s = A.summarize(snap(meter)); assert s["chat_calls"] == 1 and s["other_calls"] == 1


def test_an_error_from_the_upstream_comes_back_unchanged_and_is_counted_as_failed():
    err = j({"error": {"message": "rate limited", "type": "rate_limit"}})
    with proxy(lambda rec: (429, [("Content-Type", "application/json"), ("Retry-After", "7")], [err])) as (port, up, meter):
        status, h, data = call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": [{"role": "user", "content": "x"}]}), {"Content-Type": "application/json"})
        assert status == 429 and data == err and h["retry-after"] == "7"
        s = A.summarize(snap(meter)); assert s["failed"] == 1 and s["with_usage"] == 0 and s["chat_calls"] == 1


def test_an_unreachable_upstream_gets_a_plain_502_that_says_where_it_tried():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); dead = sk.getsockname()[1]
    meter = A.Meter(quiet=True); srv, _ = A.serve(f"http://127.0.0.1:{dead}", port=0, meter=meter)
    try:
        status, _, data = call(srv.server_address[1], "POST", "/v1/chat/completions", j({"model": "m", "messages": [{"role": "user", "content": "x"}]}), {"Content-Type": "application/json"})
        msg = json.loads(data)["error"]["message"]; assert status == 502 and f"127.0.0.1:{dead}" in msg and "could not reach" in msg
        assert snap(meter)[0]["status"] == 502
    finally:
        srv.shutdown(); srv.server_close()


def test_a_gzipped_reply_is_passed_on_byte_for_byte_and_its_usage_is_still_read():
    raw = j({"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 32}}}); z = gzip.compress(raw)
    with proxy(lambda rec: (200, [("Content-Type", "application/json"), ("Content-Encoding", "gzip"), ("Content-Length", str(len(z)))], [z])) as (port, up, meter):
        status, h, data = call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": [{"role": "user", "content": "x"}]}), {"Content-Type": "application/json"})
        assert status == 200 and data == z and h["content-encoding"] == "gzip"
        c = snap(meter)[0]; assert (c["prompt"], c["cached"]) == (40, 32)


# ------------------------------------------------------------------ streams

def test_a_stream_flows_through_as_it_is_produced_and_the_usage_in_its_last_event_is_read():
    release = threading.Event(); e1 = b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'; e2 = b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
    e3 = b'data: {"choices":[],"usage":{"prompt_tokens":90,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":64}}}\n\n'; end = b"data: [DONE]\n\n"
    with proxy(lambda rec: (200, [("Content-Type", "text/event-stream")], [e1, lambda: release.wait(5), e2, e3, end])) as (port, up, meter):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("POST", "/v1/chat/completions", body=j({"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]}), headers={"Content-Type": "application/json"})
        r = c.getresponse(); first = r.read1(4096)
        assert first == e1                                                                           # arrived while the upstream was still holding the rest back
        release.set(); rest = r.read(); c.close()
        assert rest == e2 + e3 + end
        got = snap(meter)[0]
        for _ in range(50):
            if got["prompt"] is not None: break
            time.sleep(0.05); got = snap(meter)[0]
        assert (got["prompt"], got["cached"], got["completion"], got["stream"]) == (90, 64, 4, True)


def test_a_stream_without_usage_says_so_and_the_report_names_the_fix():
    ev = [b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b"data: [DONE]\n\n"]
    with proxy(lambda rec: (200, [("Content-Type", "text/event-stream")], ev)) as (port, up, meter):
        call(port, "POST", "/v1/chat/completions", j({"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]}), {"Content-Type": "application/json"})
        lines = []; A.render(A.summarize(snap(meter)), out=lines.append); text = "\n".join(lines)
        assert "no usage numbers" in text.lower() or "carried no usage numbers" in text; assert "include_usage" in text


# ------------------------------------------------------------------ the three providers' usage shapes

def test_anthropic_usage_counts_cache_reads_and_writes_in_the_prompt_streamed_or_not():
    plain = j({"content": [{"type": "text", "text": "x"}], "usage": {"input_tokens": 20, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 80, "output_tokens": 11}})
    sse = [b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":500,"cache_creation_input_tokens":0,"output_tokens":1}}}\n\n',
           b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":42}}\n\n', b'event: message_stop\ndata: {"type":"message_stop"}\n\n']
    body = j({"model": "claude", "max_tokens": 50, "system": "be brief", "messages": [{"role": "user", "content": "x"}]})
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [plain])) as (port, up, meter):
        call(port, "POST", "/v1/messages", body, {"x-api-key": KEY, "anthropic-version": "2023-06-01"})
        c = snap(meter)[0]; assert (c["prompt"], c["cached"], c["completion"]) == (1000, 900, 11)
        assert up.seen[0]["headers"]["x-api-key"] == KEY and up.seen[0]["headers"]["anthropic-version"] == "2023-06-01"
    with proxy(lambda rec: (200, [("Content-Type", "text/event-stream")], sse)) as (port, up, meter):
        call(port, "POST", "/v1/messages", j({"model": "claude", "stream": True, "max_tokens": 50, "messages": [{"role": "user", "content": "x"}]}), {})
        c = snap(meter)[0]; assert (c["prompt"], c["cached"], c["completion"]) == (530, 500, 42)


def test_gemini_usage_is_read_from_a_whole_reply_and_from_a_streamed_array():
    one = {"candidates": [], "usageMetadata": {"promptTokenCount": 700, "cachedContentTokenCount": 640, "candidatesTokenCount": 20, "thoughtsTokenCount": 30}}
    body = j({"contents": [{"role": "user", "parts": [{"text": "x"}]}], "systemInstruction": {"parts": [{"text": "be brief"}]}})
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [j(one)])) as (port, up, meter):
        call(port, "POST", "/v1beta/models/gemini-x:generateContent", body, {"x-goog-api-key": KEY})
        c = snap(meter)[0]; assert (c["prompt"], c["cached"], c["completion"], c["items"]) == (700, 640, 50, 2)
    arr = j([{"candidates": [], "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 3}}, {"candidates": [], "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 25}}])
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [arr[:40], arr[40:]])) as (port, up, meter):
        call(port, "POST", "/v1beta/models/gemini-x:streamGenerateContent", body, {})
        c = snap(meter)[0]; assert (c["prompt"], c["completion"]) == (700, 25)


def test_ollama_lines_and_the_openai_responses_route_are_read_too():
    nd = [b'{"message":{"content":"a"},"done":false}\n', b'{"done":true,"prompt_eval_count":321,"eval_count":9}\n']
    with proxy(lambda rec: (200, [("Content-Type", "application/x-ndjson")], nd)) as (port, up, meter):
        call(port, "POST", "/api/chat", j({"model": "llama", "messages": [{"role": "user", "content": "x"}]}))
        c = snap(meter)[0]; assert (c["prompt"], c["completion"]) == (321, 9)
    rsp = j({"output": [], "usage": {"input_tokens": 400, "input_tokens_details": {"cached_tokens": 300}, "output_tokens": 15}})
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [rsp])) as (port, up, meter):
        call(port, "POST", "/v1/responses", j({"model": "m", "instructions": "be brief", "input": "hello"}))
        c = snap(meter)[0]; assert (c["prompt"], c["cached"], c["completion"], c["items"]) == (400, 300, 15, 2)


def test_an_embeddings_call_is_not_taken_for_a_chat():
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [j({"data": [], "usage": {"prompt_tokens": 8, "total_tokens": 8}})])) as (port, up, meter):
        call(port, "POST", "/v1/embeddings", j({"model": "e", "input": ["a", "b"]}))
        s = A.summarize(snap(meter)); assert s["chat_calls"] == 0 and s["other_calls"] == 1


# ------------------------------------------------------------------ threads, growth and re-sent history

def kept_chat(port, n, system="You keep an events desk.", first="Start the list.", extra=None):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": first}]; sent = []
    for i in range(n):
        call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": msgs}), {"Content-Type": "application/json"}); sent.append(list(msgs))
        msgs = msgs + [{"role": "assistant", "content": f"reply {i} " + "word " * 40}, {"role": "user", "content": f"turn {i} {extra or ''}" + "chatter " * 30}]
    return sent


def test_a_kept_chat_is_one_thread_whose_prompt_grows_and_whose_history_is_re_sent():
    with proxy(echo_openai) as (port, up, meter):
        sent = kept_chat(port, 8); s = A.summarize(snap(meter))
        assert s["threads"] == 1 and s["chat_calls"] == 8 and s["thread_rows"][0]["calls"] == 8
        row = s["thread_rows"][0]; assert row["growth"] > 50 and row["last_prompt"] > row["first_prompt"] * 4
        calls = snap(meter); assert calls[0]["resent_chars"] == 0
        for k in range(1, 8):                                                                         # the text identical in place to the previous request, counted independently here
            want = sum(len(canon(m)) for m in sent[k - 1]); total = sum(len(canon(m)) for m in sent[k])
            assert calls[k]["resent_chars"] == want and calls[k]["chars"] == total, k
        assert s["resent_share"] > 0.7 and s["median_growth"] > 50
        lines = []; A.render(s, out=lines.append); text = "\n".join(lines)
        assert "thread 1: 8 calls" in text and "at least" in text and "a call)" in text


def test_two_sessions_that_start_alike_and_are_interleaved_stay_two_threads():
    with proxy(echo_openai) as (port, up, meter):
        a = [{"role": "system", "content": "desk"}, {"role": "user", "content": "start"}]; b = list(a)
        for i in range(5):
            for name in ("a", "b"):
                m = a if name == "a" else b
                call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": m}))
                m += [{"role": "assistant", "content": f"{name}{i} " + "x " * 30}, {"role": "user", "content": f"{name} turn {i}"}]
        s = A.summarize(snap(meter)); assert s["threads"] == 2 and sorted(r["calls"] for r in s["thread_rows"]) == [5, 5]


def test_a_prompt_that_is_rebuilt_each_call_shows_no_growth_and_little_re_sent_text():
    with proxy(lambda rec: openai_reply(300)) as (port, up, meter):
        for i in range(8):
            call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": [{"role": "system", "content": "Hold this exact list."}, {"role": "user", "content": f"Current list: item {i}. Request: change {i}."}]}))
        s = A.summarize(snap(meter)); assert s["resent_share"] < 0.5 and s["median_growth"] is None and s["prompt"] == 2400
        lines = []; A.render(s, out=lines.append); assert "Prompt growth" not in "\n".join(lines)


def test_a_retry_after_a_failed_call_counts_as_fully_re_sent_and_a_repeat_after_a_good_answer_is_a_new_thread():
    codes = iter([429, 200, 200]); body = j({"model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 200}]})
    def fn(rec):
        code = next(codes)
        return (code, [("Content-Type", "application/json")], [j({"error": "slow down"})]) if code == 429 else openai_reply(50)
    with proxy(fn) as (port, up, meter):
        for _ in range(3):
            call(port, "POST", "/v1/chat/completions", body)
        c = snap(meter)
        assert c[1]["thread"] == c[0]["thread"] and c[1]["resent_chars"] == c[1]["chars"]               # call 2 retried the call that failed
        assert c[2]["thread"] != c[0]["thread"] and c[2]["resent_chars"] == 0                          # call 3 repeated a call that had been answered: another session that starts alike


# ------------------------------------------------------------------ the bill

def test_the_bill_splits_into_uncached_input_cached_reads_and_output_and_prices_the_re_sent_part():
    seq = iter([(1000, 0, 100), (2000, 1000, 100)])
    def fn(rec):
        p, c, o = next(seq); return openai_reply(p, c, o)[0], openai_reply(p, c, o)[1], openai_reply(p, c, o)[2]
    with proxy(fn, prices=dict(price_in=2.0, price_cached=0.2, price_out=10.0)) as (port, up, meter):
        m1 = [{"role": "system", "content": "s"}, {"role": "user", "content": "a" * 100}]; m2 = m1 + [{"role": "assistant", "content": "b" * 100}, {"role": "user", "content": "c" * 100}]
        call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": m1})); call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": m2}))
        s = A.summarize(snap(meter), meter.prices); b = s["bill"]
        assert abs(b["uncached_input"] - (1000 + 1000) * 2.0 / 1e6) < 1e-12 and abs(b["cached_reads"] - 1000 * 0.2 / 1e6) < 1e-12 and abs(b["output"] - 200 * 10.0 / 1e6) < 1e-12
        assert abs(b["total"] - (b["uncached_input"] + b["cached_reads"] + b["output"])) < 1e-12 and 0 < b["resent_input"] < b["uncached_input"] + b["cached_reads"]
        assert abs(s["cached"] / s["prompt"] - 1000 / 3000) < 1e-12
        lines = []; A.render(s, out=lines.append); text = "\n".join(lines); assert "Bill at the prices you gave" in text and "cached tokens priced like input" not in text
    s = A.summarize(snap(meter), dict(price_in=2.0, price_cached=None, price_out=10.0)); assert s["bill"]["cached_priced_like_input"] and abs(s["bill"]["cached_reads"] - 1000 * 2.0 / 1e6) < 1e-12


# ------------------------------------------------------------------ what it prints and saves

def test_the_live_line_names_the_growth_and_neither_text_nor_key_is_printed_or_saved():
    log = io.StringIO()
    with proxy(echo_openai, quiet=False, log=log) as (port, up, meter):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": SECRET}]
        for i in range(3):
            call(port, "POST", "/v1/chat/completions", j({"model": "m", "messages": msgs}), {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
            msgs = msgs + [{"role": "assistant", "content": "r" * 80}, {"role": "user", "content": SECRET + str(i)}]
        wait_for(lambda: "thread 1 call 3" in log.getvalue()); snap(meter); text = log.getvalue(); assert "thread 1 call 3" in text and "vs the previous call" in text and "of the request was in the previous one" in text
        dump = json.dumps(A.saved(meter, 12.0)); lines = []; A.render(A.summarize(snap(meter), None, 12.0), out=lines.append)
        for blob in (text, dump, "\n".join(lines), json.dumps(snap(meter))):
            assert KEY not in blob and SECRET not in blob and "Bearer" not in blob


def test_the_proxy_serves_its_own_report_and_health_routes_without_passing_them_on():
    with proxy(echo_openai) as (port, up, meter):
        kept_chat(port, 3); n = len(up.seen)
        status, h, data = call(port, "GET", "/axi-audit/report"); assert status == 200 and b"AXI audit: what your traffic shows (3 calls" in data
        status, h, data = call(port, "GET", "/axi-audit/report.json"); assert status == 200 and json.loads(data)["chat_calls"] == 3
        status, h, data = call(port, "GET", "/axi-audit/health"); assert status == 200 and data == b"ok\n"
        assert len(up.seen) == n


def test_the_command_runs_for_a_set_time_prints_the_report_and_saves_numbers_only(tmpdir=None):
    import tempfile
    up = Upstream(echo_openai)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    out = io.StringIO(); err = io.StringIO(); path = os.path.join(tempfile.mkdtemp(), "audit.json"); rc = []
    def run():
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc.append(A.main(["--upstream", up.url, "--port", str(port), "--minutes", "0.03", "--save", path, "--price-in", "1", "--price-out", "4"]))
    t = threading.Thread(target=run); t.start()
    for _ in range(100):
        try:
            if call(port, "GET", "/axi-audit/health")[0] == 200: break
        except OSError:
            time.sleep(0.05)
    kept_chat(port, 4, first=SECRET); t.join(15); up.close()
    assert rc == [0], (rc, err.getvalue()); text = out.getvalue()
    assert "AXI audit: what your traffic shows (4 calls" in text and "Bill at the prices you gave" in text and "Saved to" in text
    saved = open(path).read(); assert SECRET not in saved and KEY not in saved and json.loads(saved)["summary"]["chat_calls"] == 4 and "listening on" in err.getvalue()


def test_bad_arguments_are_refused_in_plain_words():
    def run(argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = A.main(argv)
        return rc, err.getvalue()
    rc, t = run(["--upstream", "api.openai.com"]); assert rc == 2 and "must look like" in t
    rc, t = run(["--upstream", "ftp://x"]); assert rc == 2 and "must look like" in t
    rc, t = run(["--upstream", "http://localhost:1", "--host", "0.0.0.0"]); assert rc == 2 and "--allow-remote" in t
    rc, t = run(["--upstream", "http://localhost:1", "--price-in", "1"]); assert rc == 2 and "together" in t
    rc, t = run(["--upstream", "http://localhost:1", "--price-cached", "1"]); assert rc == 2 and "together" in t
    rc, t = run(["--upstream", "http://localhost:1", "--price-in", "-1", "--price-out", "1"]); assert rc == 2 and "negative" in t
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); sk.listen(1); rc, t = run(["--upstream", "http://localhost:1", "--port", str(sk.getsockname()[1])]); assert rc == 2 and "cannot listen" in t


def test_a_token_counting_call_and_a_query_string_key_are_handled_without_being_taken_for_a_turn_or_printed():
    log = io.StringIO()
    with proxy(lambda rec: (200, [("Content-Type", "application/json")], [j({"input_tokens": 55})]), quiet=False, log=log) as (port, up, meter):
        call(port, "POST", "/v1/messages/count_tokens", j({"model": "c", "messages": [{"role": "user", "content": "x"}]}))
        call(port, "POST", "/v1beta/models/g:countTokens?key=" + KEY, j({"contents": [{"role": "user", "parts": [{"text": "x"}]}]}))
        s = A.summarize(snap(meter)); assert s["chat_calls"] == 0 and s["other_calls"] == 2
        assert up.seen[1]["path"].endswith("?key=" + KEY)                                              # the key reaches the upstream in the query string, as the client put it
        wait_for(lambda: log.getvalue().count("POST") == 2); dump = log.getvalue() + json.dumps(A.saved(meter, 1.0))
        assert KEY not in dump and "?key" not in dump                                                  # and the proxy neither prints nor saves the query string


def test_an_empty_report_says_what_to_do():
    lines = []; A.render(A.summarize([]), out=lines.append); assert "No call came through yet" in "\n".join(lines)


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        try:
            fn(); print("PASS", name)
        except Exception:
            bad += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(1 if bad else 0)
