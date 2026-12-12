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
    assert "held list = true list" in text and f"{n} of {n}" in text and "server's own usage numbers" in text and "settings are yours" in text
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
    for flag in ("--base-url", "--model", "--key-env", "--steps", "--sessions", "--save", "--sweep", "--slo-p95", "--metrics"):
        assert flag in doc
    out = io.StringIO()
    with redirect_stdout(out):
        try: C.main(["--help"])
        except SystemExit: pass
    for flag in ("--base-url", "--model", "--key-env", "--steps", "--sessions", "--save", "--max-tokens", "--seed", "--timeout", "--sweep", "--slo-p95", "--metrics"):
        assert flag in out.getvalue()


# ---------------------------------------------------------------- latency target, sweep and the server's own gauges
METRICS_PAGE = """# HELP vllm:kv_cache_usage_perc KV-cache usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="fake"} {kv}
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="fake"} {waiting}
# TYPE vllm:kv_offload_cpu_cache_resident_perc gauge
vllm:kv_offload_cpu_cache_resident_perc{engine="0"} 0.25
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="fake"} {queries}
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="fake"} {hits}
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.1",engine="0"} 5
vllm:time_to_first_token_seconds_sum{engine="0"} 1.5
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{engine="0"} 999
"""


def serve_with_metrics():
    """The stateless fake plus a /metrics page that moves with the number of calls, and a record of what headers the page was asked with."""
    state = {"n": 0, "metric_gets": 0, "metric_auth": []}; lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, data, ctype):
            self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

        def do_GET(self):
            if self.path != "/metrics": self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            with lock: state["metric_gets"] += 1; state["metric_auth"].append(self.headers.get("Authorization")); n = state["n"]
            page = METRICS_PAGE.replace("{kv}", str(min(1.0, n / 100))).replace("{waiting}", "3" if n > 5 else "0").replace("{queries}", str(n * 100)).replace("{hits}", str(n * 60))
            self._send(page.encode(), "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock: state["n"] += 1
            last = body["messages"][-1]["content"]; reply = json.dumps({"answer": "unknown"}) if "Question:" in last else json.dumps({"ops": []})
            out = {"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": len(reply) // 4}}
            self._send(json.dumps(out).encode(), "application/json")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", state


def test_the_metrics_page_is_parsed_without_histograms_or_labels_getting_in_the_way():
    values, types = C.parse_metrics(METRICS_PAGE.replace("{kv}", "0.5").replace("{waiting}", "2").replace("{queries}", "10").replace("{hits}", "6") + "vllm:num_preemptions_total 4 1700000000000\n")
    assert values["vllm:kv_cache_usage_perc"] == [0.5] and values["vllm:num_requests_waiting"] == [2.0] and values["vllm:num_preemptions_total"] == [4.0]
    assert "vllm:time_to_first_token_seconds_bucket" not in values and "vllm:generation_tokens_total" not in values       # histogram parts and unrelated counters are left out
    assert types["vllm:prefix_cache_hits_total"] == "counter" and types["vllm:kv_cache_usage_perc"] == "gauge"
    assert C.metrics_url("https://host.example:8443/v1", "auto") == "https://host.example:8443/metrics" and C.metrics_url("http://x/v1", "off") is None
    assert C.metrics_url("http://x/v1", "http://y:9/m") == "http://y:9/m"


def test_the_servers_gauges_and_the_cache_hit_rate_are_read_during_each_arm_and_no_key_is_sent_to_the_page(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TEST_KEY", "sk-test-NOT-A-REAL-KEY"); srv, url, state = serve_with_metrics()
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", "12", "--sessions", "2", "--key-env", "MY_TEST_KEY", "--save", str(tmp_path / "r.json")])
    finally: srv.shutdown()
    assert rc == 0 and state["metric_gets"] >= 4 and set(state["metric_auth"]) == {None}                  # two reads per arm at least, and no Authorization header on any of them
    assert "vllm:kv_cache_usage_perc (highest)" in text and "vllm:num_requests_waiting (highest)" in text and "vllm:kv_offload_cpu_cache_resident_perc (highest)" in text
    assert "prefix-cache hit rate" in text and "0.600" in text and "time_to_first_token" not in text and "sk-test" not in text
    d = json.load(open(tmp_path / "r.json")); ks, as_ = d["kept_chat"]["server"], d["axi"]["server"]
    assert abs(ks["prefix_cache_hit_rate"] - 0.6) < 1e-9 and abs(as_["prefix_cache_hit_rate"] - 0.6) < 1e-9
    assert ks["counters_increase"]["vllm:prefix_cache_queries_total"] == 100 * 2 * 12 and ks["gauges_highest"]["vllm:kv_offload_cpu_cache_resident_perc"] == 0.25
    assert "sk-test" not in open(tmp_path / "r.json").read()


def test_a_server_without_a_metrics_page_says_so_and_metrics_off_skips_the_look():
    srv, url, state = serve_stateless()
    try:
        rc, text = run(["--base-url", url, "--model", "fake", "--steps", "6"])
        assert rc == 0 and "No Prometheus page was found" in text
    finally: srv.shutdown()
    srv, url, state = serve_with_metrics()
    try:
        rc, text = run(["--base-url", url, "--model", "fake", "--steps", "6", "--metrics", "off"])
        assert rc == 0 and state["metric_gets"] == 0 and "No Prometheus page" not in text and "highest" not in text
    finally: srv.shutdown()


def test_a_sweep_runs_both_arms_at_each_count_and_prints_a_row_for_each(tmp_path):
    steps = 10; srv, url, state = serve_stateless()
    try: rc, text = run(["--base-url", url, "--model", "fake", "--steps", str(steps), "--sweep", "1,3", "--slo-p95", "30", "--metrics", "off", "--save", str(tmp_path / "r.json")])
    finally: srv.shutdown()
    assert rc == 0 and "at several session counts" in text and "step p50 / p95 s" in text and "correct jobs/hour" in text
    assert "Largest session count whose step p95 stayed at or under 30 s" in text and "kept chat" in text and "AXI" in text
    assert state["n"] == 2 * (1 + 3) * steps
    d = json.load(open(tmp_path / "r.json"))
    assert d["sweep"] == [1, 3] and d["slo_p95"] == 30 and [r["sessions"] for r in d["runs"]] == [1, 3] and d["sessions"] == 3
    for r in d["runs"]:
        for arm in ("kept_chat", "axi"):
            s = r[arm]["summary"]; assert s["steps"] == r["sessions"] * steps and s["step_latency_p95"] >= s["step_latency_p50"] >= 0 and s["jobs_correct"] is not None and s["jobs_per_hour"] >= 0


def test_the_latency_target_names_the_largest_count_under_it_for_each_arm():
    def s(jobs, p95, exact=40): return dict(jobs_correct=jobs, exact=exact, steps=40, exact_per_minute=exact * 6.0, jobs_per_hour=jobs * 90.0, step_latency_p50=p95 / 2, step_latency_p95=p95)
    runs = [dict(sessions=8, kept_chat=s(8, 2.0), axi=s(8, 2.5)), dict(sessions=16, kept_chat=s(5, 9.0, 20), axi=s(16, 3.0)), dict(sessions=32, kept_chat=s(0, 30.0, 5), axi=s(32, 7.5))]
    lines = []; C.sweep_report(runs, 40, 8.0, out=lines.append); text = "\n".join(lines)
    assert "kept chat  8 sessions: 8 correct jobs" in text                                            # the kept chat's 16-session step p95 of 9 s is over the 8 s target
    assert "AXI        32 sessions: 32 correct jobs, 2,880.0 correct jobs per hour" in text
    lines = []; C.sweep_report(runs, 40, 1.0, out=lines.append); text = "\n".join(lines)
    assert text.count("no count in this sweep stayed under the target") == 2


def test_bad_sweep_and_target_arguments_are_refused_in_plain_words():
    for argv, word in ((["--sweep", "8,x"], "comma-separated"), (["--sweep", "0,4"], "between 1 and 512"), (["--sweep", "600"], "between 1 and 512"), (["--slo-p95", "5"], "needs --sweep"), (["--sweep", "2,4", "--slo-p95", "0"], "needs --sweep")):
        rc, text = run(["--base-url", "http://127.0.0.1:9/v1", "--model", "fake"] + argv)
        assert rc == 2 and word in text, (argv, text)
