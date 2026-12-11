"""axi.compare_live against a fake OpenAI-compatible server on this machine: no model, no network, no key. The fake answers every call with the stream's own ideal reply, except that it gets one early
message wrong in the kept-chat arm, so the two arms must come out different for the reason the command is meant to show."""
import io
import json
import os
import sys
import threading
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import compare_live as C  # noqa: E402
from axi.experiments import gemini_fuzzy as F  # noqa: E402

WRONG_STEP = 5


def serve(n, usage=True):
    s = F.make_stream(F.SEED); ideal = [s.next()[0]["ideal"] for _ in range(n)]; state = {"i": 0, "seen_auth": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); i = state["i"]; state["i"] += 1; state["seen_auth"].append(self.headers.get("Authorization"))
            step = i % n                                                              # the kept-chat arm runs first (calls 0..n-1), then AXI (n..2n-1)
            reply = json.dumps({"ops": [{"op": "delete", "name": "No Such Item"}]}) if (i < n and step == WRONG_STEP - 1) else ideal[step]
            out = {"choices": [{"message": {"content": reply}}]}
            if usage: out["usage"] = {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": len(reply) // 4, "prompt_tokens_details": {"cached_tokens": 0}}
            data = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", state


def serve_stateless():
    """A fake that answers by what the last message is, so any number of sessions may call it at once: a question gets `unknown`, anything else an empty list of changes."""
    state = {"n": 0}; lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock: state["n"] += 1
            last = body["messages"][-1]["content"]; reply = json.dumps({"answer": "unknown"}) if "Question:" in last else json.dumps({"ops": []})
            out = {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": len(reply) // 4}}
            data = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", state


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err): rc = C.main(argv)
    return rc, out.getvalue()


def test_both_arms_on_a_fake_endpoint(tmp_path):
    n = 12; srv, url, state = serve(n)
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", str(n), "--save", str(tmp_path / "r.json")])
    finally: srv.shutdown()
    assert rc == 0
    d = json.load(open(tmp_path / "r.json")); k, a = d["kept_chat"]["summary"], d["axi"]["summary"]
    assert a["steps"] == k["steps"] == n and a["exact"] == n                           # AXI holds the exact list at every step
    assert k["exact"] == WRONG_STEP - 1                                                # the kept chat is exact up to the one wrong reply and never again
    assert k["prompt_last"] > 3 * a["prompt_last"] and k["prompt_mean"] > a["prompt_mean"]
    assert not d["estimated"] and a["computed_per_exact"] and k["computed_per_exact"] > a["computed_per_exact"]
    assert "held list = true list" in text and f"{n} of {n}" in text and "server's own usage numbers" in text and "your own serving benchmark" in text
    assert state["i"] == 2 * n


def test_a_server_with_no_usage_numbers_gets_the_character_estimate_and_says_so():
    n = 6; srv, url, _ = serve(n, usage=False)
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", str(n)])
    finally: srv.shutdown()
    assert rc == 0 and "characters / 4" in text and "tokens the server reports as cached" not in text


def test_the_key_is_sent_but_never_printed_or_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TEST_KEY", "sk-test-NOT-A-REAL-KEY"); n = 4; srv, url, state = serve(n)
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", str(n), "--key-env", "MY_TEST_KEY", "--save", str(tmp_path / "r.json")])
    finally: srv.shutdown()
    assert rc == 0 and set(state["seen_auth"]) == {"Bearer sk-test-NOT-A-REAL-KEY"}
    assert "sk-test" not in text and "sk-test" not in open(tmp_path / "r.json").read()


def test_an_unreachable_endpoint_ends_with_a_plain_message_and_no_traceback():
    rc, text = run(["--base-url", "http://127.0.0.1:9/v1", "--model", "fake", "--steps", "3"])
    assert rc == 1 and "stopped before step 1" in text


def test_many_sessions_at_once_are_counted_and_timed(tmp_path):
    sessions, steps = 3, 25; srv, url, state = serve_stateless()
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", str(steps), "--sessions", str(sessions), "--save", str(tmp_path / "r.json")])
    finally: srv.shutdown()
    assert rc == 0 and f"in each of {sessions} sessions at once" in text and "call latency p50 / p95" in text and "exact steps per minute" in text
    d = json.load(open(tmp_path / "r.json")); k, a = d["kept_chat"], d["axi"]
    assert d["sessions"] == sessions and k["summary"]["sessions"] == a["summary"]["sessions"] == sessions
    assert k["summary"]["steps"] == a["summary"]["steps"] == sessions * steps and k["summary"]["calls"] == a["summary"]["calls"] == sessions * steps
    assert state["n"] == 2 * sessions * steps
    assert {r["session"] for r in k["rows"]} == {0, 1, 2} and all(r["sec"] >= 0 for r in a["rows"])
    assert a["summary"]["wall_seconds"] > 0 and a["summary"]["latency_p95"] >= a["summary"]["latency_p50"] >= 0
    assert k["summary"]["prompt_last"] > a["summary"]["prompt_last"]                              # each kept chat grew; each AXI prompt is rebuilt


def test_each_session_uses_its_own_stream():
    from axi.experiments import gemini_fuzzy as F
    a, b = F.make_stream(F.SEED), F.make_stream(F.SEED + 1)
    assert a.next()[0]["message"] != b.next()[0]["message"]


def test_the_guide_names_the_real_command_and_flags():
    doc = open(os.path.join(HERE, "..", "..", "docs", "RUN_ON_YOUR_ENDPOINT.md"), encoding="utf-8").read()
    assert "python3 -m axi.compare_live --base-url" in doc
    for flag in ("--base-url", "--model", "--key-env", "--steps", "--sessions", "--save"):
        assert flag in doc
    out = io.StringIO()
    with redirect_stdout(out):
        try: C.main(["--help"])
        except SystemExit: pass
    for flag in ("--base-url", "--model", "--key-env", "--steps", "--sessions", "--save", "--max-tokens", "--seed", "--timeout"):
        assert flag in out.getvalue()
