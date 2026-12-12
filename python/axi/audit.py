"""A read-only meter between your agent and its LLM API: point the agent's base URL at it, work for ten minutes, read what your own traffic shows. Nothing is rewritten.

    python3 -m axi.audit --upstream https://api.openai.com --minutes 10                 # then give your agent the base URL http://127.0.0.1:8787/v1 instead of https://api.openai.com/v1
    python3 -m axi.audit --upstream http://localhost:8000 --price-in 0.15 --price-out 0.60 --price-cached 0.015    # a local vLLM or SGLang server; prices (dollars per million tokens) are yours
    python3 -m axi.audit --upstream https://generativelanguage.googleapis.com --save audit.json                       # Gemini, native or OpenAI-compatible route; Ctrl-C prints the report

Change only the start of your base URL: scheme and host become http://127.0.0.1:8787, the path your agent already uses stays (/v1, /v1beta/openai, /v1/messages ...). From a clone of the repository: `cd python` first.
Standard library only. AXI is a layer on the host side, for the company that runs the model (the architecture is Rajnish Choubey's); this script is the part of the repository that lets any developer look at the
traffic of an application they host before deciding anything.

What it does to a request: nothing to its content. The method, path, query, body and every header are passed to the upstream as received, except `Host` (the upstream's own) and `Accept-Encoding`, which is set to
`identity` so that the usage numbers in the reply can be read; the reply (status, headers, body, a stream chunk by chunk) goes back to your agent as the upstream sent it. Your key travels to the upstream you named
and nowhere else; the proxy never prints it and never writes it. It listens on 127.0.0.1 only (a bigger address needs --allow-remote, because it has no sign-in of its own).

What it reads, from the usage numbers the API itself returns (OpenAI chat and responses, Anthropic messages, Gemini, Ollama; streamed or not): prompt tokens, cached prompt tokens, reply tokens. From each request it keeps
only sizes and one comparison: which leading part of the request is identical to the previous request of the same thread (a thread is a series of calls whose messages start with the same text). Message text is not stored
and the saved file holds no text and no key.

What it prints: calls and routes; prompt, cached and reply tokens; the share of request text that was already in the previous call of its thread ("at least": only text identical in place to the previous request counts);
for each long thread the prompt's size at the first and last call and its growth a call; and, when you give prices, the bill split into uncached input, cached reads and output, and the part of the input bill that paid for
text sent in the previous call too. It does not say what any other design would cost on your job: the same job run both ways on your own endpoint is `python3 -m axi.compare_live` (docs/RUN_ON_YOUR_ENDPOINT.md)."""
import argparse
import gzip
import hashlib
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailers", "transfer-encoding", "upgrade"}
SKIP_REQUEST = HOP | {"host", "content-length", "accept-encoding", "expect"}


# ---------------------------------------------------------------- reading usage numbers

def _flatten(prefix, d, out):
    for k, v in d.items():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            out[prefix + k] = v
        elif isinstance(v, dict):
            _flatten(prefix + k + ".", v, out)


def usage_from_event(obj, raw):
    """Fold the usage numbers of one parsed JSON object (a whole reply or one stream event) into `raw`; later numbers replace earlier ones."""
    if not isinstance(obj, dict):
        return
    cands = [obj.get("usage"), obj.get("usageMetadata")]
    for key in ("message", "response"):
        if isinstance(obj.get(key), dict):
            cands.append(obj[key].get("usage"))
    for u in cands:
        if isinstance(u, dict):
            _flatten("", u, raw)
    if isinstance(obj.get("prompt_eval_count"), (int, float)):                       # Ollama's own route
        raw["prompt_eval_count"] = obj["prompt_eval_count"]; raw["eval_count"] = obj.get("eval_count", 0)


def normalize_usage(raw):
    """One shape for every provider: prompt tokens (cached ones included), the cached part, reply tokens. None when the reply carried no usage."""
    g = raw.get
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:           # Anthropic: input_tokens leaves out what came from, or went into, the cache
        cached = g("cache_read_input_tokens", 0); prompt = g("input_tokens", 0) + cached + g("cache_creation_input_tokens", 0); out = g("output_tokens", 0)
    elif "prompt_tokens" in raw:                                                          # OpenAI chat and the servers that copy it (vLLM, SGLang, Gemini's compatible route)
        prompt = raw["prompt_tokens"]; cached = g("prompt_tokens_details.cached_tokens", g("cached_tokens", 0)); out = g("completion_tokens", 0)
    elif "input_tokens" in raw:                                                           # OpenAI responses route
        prompt = raw["input_tokens"]; cached = g("input_tokens_details.cached_tokens", 0); out = g("output_tokens", 0)
    elif "promptTokenCount" in raw:                                                       # Gemini's own route
        prompt = raw["promptTokenCount"]; cached = g("cachedContentTokenCount", 0); out = g("candidatesTokenCount", 0) + g("thoughtsTokenCount", 0)
    elif "prompt_eval_count" in raw:
        prompt = raw["prompt_eval_count"]; cached = 0; out = g("eval_count", 0)
    else:
        return None
    return dict(prompt=int(prompt), cached=int(cached), completion=int(out))


class UsageReader:
    """Fed the reply body chunk by chunk (as it is passed on); gives the usage numbers at the end. A stream of events is read line by line as it flows; any other body is kept (up to 16 MB) and read at the end."""
    CAP = 16 << 20

    def __init__(self, content_type=""):
        self.sse = "event-stream" in (content_type or "").lower(); self.raw = {}; self.buf = b""; self.body = bytearray(); self.over = False

    def feed(self, chunk):
        if self.sse:
            self.buf += chunk; *lines, self.buf = self.buf.split(b"\n")
            for ln in lines:
                self._line(ln)
            if len(self.buf) > (4 << 20):
                self.buf = b""
        elif len(self.body) + len(chunk) <= self.CAP:
            self.body += chunk
        else:
            self.over = True

    def _line(self, ln):
        ln = ln.strip()
        if ln.startswith(b"data:"):
            payload = ln[5:].strip()
            if payload and payload != b"[DONE]":
                self._obj(payload)

    def _obj(self, payload):
        try:
            usage_from_event(json.loads(payload), self.raw)
        except ValueError:
            pass

    def finish(self):
        if self.sse:
            if self.buf:
                self._line(self.buf)
        elif self.body and not self.over:
            data = bytes(self.body)
            if data[:2] == b"\x1f\x8b":
                try:
                    data = gzip.decompress(data)
                except Exception:
                    return None
            try:
                obj = json.loads(data)
                for o in (obj if isinstance(obj, list) else [obj]):
                    usage_from_event(o, self.raw)
            except ValueError:
                for ln in data.splitlines():                                                    # one JSON object per line (Ollama), or an event stream without the right content type
                    ln = ln.strip()
                    self._line(ln) if ln.startswith(b"data:") else self._obj(ln)
        return normalize_usage(self.raw)


# ---------------------------------------------------------------- reading a request

def _canon(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def request_items(body, path=""):
    """The request as (items, first_user): items is an ordered list of (hash, length) for the system text, the tool definitions and each message; first_user is the index of the first user message.
    None when the body has no message list ("input" counts only on the responses route, so embeddings calls are left out)."""
    if not isinstance(body, dict):
        return None
    msgs = body.get("messages") or body.get("contents") or (body.get("input") if path.rstrip("/").endswith("/responses") else None)
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    if not isinstance(msgs, list) or not msgs:
        return None
    parts = []
    for k in ("system", "system_instruction", "systemInstruction", "instructions"):
        if body.get(k):
            parts.append(body[k]); break
    if body.get("tools"):
        parts.append(body["tools"])
    first_user = None
    for m in msgs:
        if first_user is None and isinstance(m, dict) and m.get("role") == "user":
            first_user = len(parts)
        parts.append(m)
    if first_user is None:
        first_user = min(len(parts) - 1, 1)
    items = []
    for p in parts:
        s = _canon(p); items.append((hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:16], len(s)))
    return items, first_user


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Thread:
    def __init__(self, tid, head):
        self.tid, self.head, self.calls, self.touch, self.last = tid, head, 0, 0, None


class Meter:
    """The record of every call. Thread-safe; holds sizes and numbers only."""

    def __init__(self, prices=None, quiet=False, log=None):
        self.calls, self.by_key, self.n_threads, self.lock, self.prices, self.quiet = [], {}, 0, threading.Lock(), prices, quiet
        self.last_prompt = {}
        self.log = log or sys.stderr; self.started = time.time(); self._tick = 0

    def begin(self, method, path, body):
        rec = dict(i=len(self.calls) + 1, t=time.time(), method=method, path=path, status=None, ms=None, stream=bool(isinstance(body, dict) and body.get("stream")),
                   model=(body.get("model") if isinstance(body, dict) else None), thread=None, n_in_thread=None, items=0, chars=0, resent_chars=0,
                   prompt=None, cached=None, completion=None, error=None)
        parsed = request_items(body, path) if method == "POST" and "counttokens" not in path.lower().replace("_", "") else None      # a call that only counts tokens is not a turn of a conversation
        with self.lock:
            self.calls.append(rec)
            if parsed:
                items, k = parsed; hashes = [h for h, _ in items]; key = tuple(hashes[:k + 1]); cands = self.by_key.setdefault(key, [])
                best, best_l = None, -1
                for th in cands:
                    l = _lcp(th.head, hashes)
                    # the request goes on from a thread's last one (it carries more), or repeats it after that one failed (a retry); an identical request after a good answer starts a thread of its own
                    retry = len(hashes) == l == len(th.head) and th.last is not None and th.last["status"] is not None and (th.last["status"] >= 400 or bool(th.last["error"]))
                    if (len(hashes) > l or retry) and (l > best_l or (l == best_l and th.touch < best.touch)):    # on a tie, the thread that has waited longest: sessions that start alike take turns
                        best, best_l = th, l
                if best is None:
                    self.n_threads += 1; best, best_l = Thread(self.n_threads, hashes), 0; cands.append(best)
                    if len(cands) > 512:
                        cands.pop(0)
                best.head = hashes; best.calls += 1; self._tick += 1; best.touch = self._tick; best.last = rec
                rec.update(thread=best.tid, n_in_thread=best.calls, items=len(items), chars=sum(n for _, n in items), resent_chars=sum(n for _, n in items[:best_l]))
        return rec

    def finish(self, rec, status, usage, ms, error=None):
        with self.lock:
            rec.update(status=status, ms=ms, error=error)
            if usage:
                rec.update(prompt=usage["prompt"], cached=usage["cached"], completion=usage["completion"])
            prev = self.last_prompt.get(rec["thread"]) if rec["thread"] else None
            if rec["thread"] and rec["prompt"] is not None:
                self.last_prompt[rec["thread"]] = rec["prompt"]
            line = None if self.quiet else self.call_line(rec, prev)
        if line:
            print(line, file=self.log, flush=True)

    def call_line(self, c, prev=None):
        when = time.strftime("%H:%M:%S", time.localtime(c["t"])); path = c["path"] if len(c["path"]) <= 44 else c["path"][:41] + "..."
        s = f"{when}  {c['method']} {path}  {c['status'] if c['status'] is not None else '---'}"
        if c["prompt"] is not None:
            s += f"  prompt {c['prompt']:,}" + (f" (cached {c['cached']:,})" if c["cached"] else "") + f"  reply {c['completion']:,}"
            if prev is not None:
                d = c["prompt"] - prev; s += f"  {'+' if d >= 0 else '-'}{abs(d):,} vs the previous call"
        elif c["items"]:
            s += "  (no usage numbers in the reply)"
        if c["thread"]:
            s += f"  thread {c['thread']} call {c['n_in_thread']}"
            if c["chars"] and c["n_in_thread"] > 1:
                s += f"  {100.0 * c['resent_chars'] / c['chars']:.0f} % of the request was in the previous one"
        if c["error"]:
            s += f"  [{c['error']}]"
        return s

    def snapshot(self):
        with self.lock:
            return [dict(c) for c in self.calls]


# ---------------------------------------------------------------- the report

def _cost(c, p):
    pin, pc, po = p["price_in"], p["price_cached"], p["price_out"]
    inp = ((c["prompt"] - c["cached"]) * pin + c["cached"] * pc) / 1e6
    return inp, c["completion"] * po / 1e6


def summarize(calls, prices=None, seconds=None):
    chat = [c for c in calls if c["items"]]; used = [c for c in chat if c["prompt"] is not None]
    other = [c for c in calls if not c["items"]]; failed = [c for c in calls if c["status"] is None or c["status"] >= 400]
    chars = sum(c["chars"] for c in chat); resent = sum(c["resent_chars"] for c in chat)
    s = dict(seconds=seconds, calls=len(calls), chat_calls=len(chat), other_calls=len(other), failed=len(failed), with_usage=len(used), without_usage=len(chat) - len(used),
             prompt=sum(c["prompt"] for c in used), cached=sum(c["cached"] for c in used), completion=sum(c["completion"] for c in used),
             resent_share=(resent / chars) if chars else None,
             resent_tokens=sum(c["prompt"] * c["resent_chars"] / c["chars"] for c in used if c["chars"]))
    threads = {}
    for c in chat:
        threads.setdefault(c["thread"], []).append(c)
    rows = []
    for tid, cs in threads.items():
        u = [c for c in cs if c["prompt"] is not None]
        rows.append(dict(thread=tid, calls=len(cs), first_prompt=u[0]["prompt"] if u else None, last_prompt=u[-1]["prompt"] if u else None, max_prompt=max((c["prompt"] for c in u), default=None),
                         growth=((u[-1]["prompt"] - u[0]["prompt"]) / (len(u) - 1)) if len(u) >= 2 else None,
                         last_resent_share=(cs[-1]["resent_chars"] / cs[-1]["chars"]) if cs[-1]["chars"] else None, usage_calls=len(u)))
    rows.sort(key=lambda r: (-r["calls"], r["thread"])); s["threads"] = len(rows); s["thread_rows"] = rows
    g = [r["growth"] for r in rows if r["growth"] is not None and r["usage_calls"] >= 3]
    s["median_growth"] = statistics.median(g) if g else None; s["growth_threads"] = len(g)
    if prices and used:
        pr = dict(price_in=prices["price_in"], price_cached=prices["price_cached"] if prices.get("price_cached") is not None else prices["price_in"], price_out=prices["price_out"])
        unc = sum((c["prompt"] - c["cached"]) * pr["price_in"] for c in used) / 1e6; cac = sum(c["cached"] * pr["price_cached"] for c in used) / 1e6; out = sum(c["completion"] * pr["price_out"] for c in used) / 1e6
        rs = 0.0
        for c in used:
            if c["chars"]:
                inp, _ = _cost(c, pr); rs += inp * c["resent_chars"] / c["chars"]
        s["bill"] = dict(prices=pr, cached_priced_like_input=prices.get("price_cached") is None, uncached_input=unc, cached_reads=cac, output=out, total=unc + cac + out, resent_input=rs)
    return s


def _usd(x):
    return f"${x:.4f}" if x >= 0.01 or x == 0 else f"${x:.6f}"


def render(s, out=print):
    mins = f", watched {s['seconds'] / 60:.1f} minutes" if s.get("seconds") else ""
    out(f"AXI audit: what your traffic shows ({s['calls']:,} calls{mins})")
    if not s["calls"]:
        out("  No call came through yet. Point your agent's base URL at this address and use it as usual."); return
    out(f"  Calls with a message list: {s['chat_calls']:,}; other routes: {s['other_calls']:,}; failed (status 400 or more, or no answer): {s['failed']:,}. Every call was passed on unchanged.")
    if s["chat_calls"] and not s["with_usage"]:
        out("  The replies carried no usage numbers, so tokens and cost are not shown. For a streamed OpenAI call add stream_options={\"include_usage\": true} to the request.")
    if s["with_usage"]:
        share = (100.0 * s["cached"] / s["prompt"]) if s["prompt"] else 0.0
        out(f"  Tokens, as the API counted them on {s['with_usage']:,} calls: prompt {s['prompt']:,} (of which cached {s['cached']:,}, {share:.1f} %), reply {s['completion']:,}."
            + (f" {s['without_usage']:,} calls gave no numbers." if s["without_usage"] else ""))
    if s["resent_share"] is not None:
        line = f"  History re-sent: at least {100.0 * s['resent_share']:.1f} % of the request text you sent was text that the previous call of its thread had already carried"
        out(line + (f" (about {s['resent_tokens']:,.0f} of the prompt tokens)." if s["with_usage"] else "."))
    rows = [r for r in s["thread_rows"] if r["calls"] >= 2]
    if rows:
        out(f"  Threads (calls whose messages start with the same text): {s['threads']:,}. The longest:")
        for r in rows[:5]:
            t = f"    thread {r['thread']}: {r['calls']:,} calls"
            if r["first_prompt"] is not None:
                t += f", prompt {r['first_prompt']:,} -> {r['last_prompt']:,} tokens"
                if r["growth"] is not None:
                    t += f" ({r['growth']:+,.0f} a call)"
            if r["last_resent_share"] is not None:
                t += f", {100.0 * r['last_resent_share']:.0f} % of the last request was in the one before"
            out(t)
        if s["median_growth"] is not None:
            out(f"  Prompt growth: a median of {s['median_growth']:+,.0f} tokens a call across the {s['growth_threads']:,} thread{'s' if s['growth_threads'] != 1 else ''} with 3 or more counted calls.")
    b = s.get("bill")
    if b:
        p = b["prices"]
        out(f"  Bill at the prices you gave (dollars per million tokens: input {p['price_in']:g}, cached {p['price_cached']:g}, output {p['price_out']:g}"
            + ("; cached tokens priced like input, give --price-cached to change that" if b["cached_priced_like_input"] else "") + "):")
        t = b["total"] or 1.0
        out(f"    uncached input {_usd(b['uncached_input'])} ({100 * b['uncached_input'] / t:.1f} %), cached reads {_usd(b['cached_reads'])} ({100 * b['cached_reads'] / t:.1f} %), output {_usd(b['output'])} ({100 * b['output'] / t:.1f} %), total {_usd(b['total'])}")
        out(f"    about {_usd(b['resent_input'])} of the input bill paid for text that was in the previous call of its thread too.")
    out("  This report measures your traffic only. The same job run both ways on your own endpoint, kept chat against state held on the host with the prompt rebuilt each step: python3 -m axi.compare_live (docs/RUN_ON_YOUR_ENDPOINT.md).")


def saved(meter, seconds):
    calls = meter.snapshot()
    for c in calls:
        c["t"] = round(c["t"], 3)
    return dict(summary=summarize(calls, meter.prices, seconds), calls=calls)


# ---------------------------------------------------------------- the proxy

def parse_upstream(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        raise ValueError("--upstream must look like https://api.openai.com or http://localhost:8000")
    return u.scheme, u.netloc, (u.path or "").rstrip("/")


def make_handler(scheme, netloc, meter, timeout):
    conn_class = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _body(self):
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                out = bytearray()
                while True:
                    n = int((self.rfile.readline().strip().split(b";")[0]) or b"0", 16)
                    if n == 0:
                        while self.rfile.readline().strip():
                            pass
                        return bytes(out)
                    out += self.rfile.read(n); self.rfile.readline()
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _text(self, code, text, ctype="text/plain; charset=utf-8"):
            data = text.encode(); self.send_response_only(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.send_header("Connection", "close"); self.end_headers()
            self.wfile.write(data); self.close_connection = True

        def _own(self):
            route = self.path.split("?")[0]
            if route == "/axi-audit/health":
                return self._text(200, "ok\n")
            calls = meter.snapshot(); s = summarize(calls, meter.prices, time.time() - meter.started)
            if route == "/axi-audit/report.json":
                return self._text(200, json.dumps(s), "application/json")
            lines = []; render(s, out=lines.append); self._text(200, "\n".join(lines) + "\n")

        def _go(self):
            self.close_connection = True
            if self.path.startswith("/axi-audit/"):
                return self._own()
            t0 = time.time(); body = self._body(); parsed = None
            if self.command == "POST" and body:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    parsed = None
            rec = meter.begin(self.command, self.path.split("?")[0], parsed)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in SKIP_REQUEST}
            headers["Host"] = netloc; headers["Accept-Encoding"] = "identity"
            if body or self.command in ("POST", "PUT", "PATCH"):
                headers["Content-Length"] = str(len(body))
            conn = conn_class(netloc, timeout=timeout)
            try:
                conn.request(self.command, self.path, body=body if (body or self.command in ("POST", "PUT", "PATCH")) else None, headers=headers)
                resp = conn.getresponse()
            except Exception as e:
                msg = f"axi-audit could not reach {scheme}://{netloc}: {type(e).__name__}: {e}"
                self._text(502, json.dumps({"error": {"message": msg, "type": "axi_audit_upstream_unreachable"}}), "application/json")
                meter.finish(rec, 502, None, round((time.time() - t0) * 1000), error="upstream unreachable"); conn.close(); return
            reader = UsageReader(resp.getheader("Content-Type")); err = None
            try:
                self.send_response_only(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Connection", "close"); self.end_headers()
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    reader.feed(chunk)
                    if self.command != "HEAD":
                        self.wfile.write(chunk); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                err = "your agent closed the connection"
            except Exception as e:
                err = f"upstream stopped mid-reply: {type(e).__name__}"
            finally:
                conn.close()
            meter.finish(rec, resp.status, reader.finish(), round((time.time() - t0) * 1000), error=err)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _go

    return H


def serve(upstream, host="127.0.0.1", port=8787, meter=None, timeout=600.0):
    """Start the proxy on a background thread. Returns (server, meter); `server.shutdown()` stops it."""
    scheme, netloc, _ = parse_upstream(upstream); meter = meter or Meter()
    srv = ThreadingHTTPServer((host, port), make_handler(scheme, netloc, meter, timeout)); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, meter


def main(argv=None):
    ap = argparse.ArgumentParser(prog="axi.audit", description="A read-only meter between your agent and its LLM API: it forwards every call unchanged and reports what the traffic shows.")
    ap.add_argument("--upstream", required=True, help="where calls go: https://api.openai.com, https://api.anthropic.com, https://generativelanguage.googleapis.com, http://localhost:8000 ... (scheme and host; your agent keeps its path)")
    ap.add_argument("--port", type=int, default=8787, help="port to listen on (default 8787)")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    ap.add_argument("--allow-remote", action="store_true", help="listen on an address other than this machine's own (the proxy has no sign-in of its own)")
    ap.add_argument("--minutes", type=float, default=0, help="stop and print the report after this many minutes (default: until Ctrl-C)")
    ap.add_argument("--report-every", type=float, default=0, help="also print the report every N seconds")
    ap.add_argument("--price-in", type=float, help="dollars per million uncached input tokens (with --price-out, switches the bill on)")
    ap.add_argument("--price-cached", type=float, help="dollars per million cached input tokens (default: the input price)")
    ap.add_argument("--price-out", type=float, help="dollars per million output tokens")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds to wait on the upstream (default 600)")
    ap.add_argument("--save", help="write every call's numbers (no text, no key) and the summary to this JSON file at the end")
    ap.add_argument("--quiet", action="store_true", help="no line per call")
    a = ap.parse_args(argv)
    try:
        scheme, netloc, path = parse_upstream(a.upstream)
    except ValueError as e:
        print(f"axi.audit: {e}", file=sys.stderr); return 2
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.allow_remote:
        print(f"axi.audit: {a.host} is not this machine's own address; the proxy forwards your key and has no sign-in of its own. Add --allow-remote if you mean it.", file=sys.stderr); return 2
    if (a.price_in is None) != (a.price_out is None) or (a.price_cached is not None and a.price_in is None):
        print("axi.audit: give --price-in and --price-out together (and --price-cached if your provider has a cached price).", file=sys.stderr); return 2
    if any(v is not None and v < 0 for v in (a.price_in, a.price_out, a.price_cached)) or a.minutes < 0 or a.report_every < 0:
        print("axi.audit: prices, --minutes and --report-every cannot be negative.", file=sys.stderr); return 2
    prices = dict(price_in=a.price_in, price_cached=a.price_cached, price_out=a.price_out) if a.price_in is not None else None
    meter = Meter(prices=prices, quiet=a.quiet)
    try:
        srv, _ = serve(a.upstream, a.host, a.port, meter, a.timeout)
    except OSError as e:
        print(f"axi.audit: cannot listen on {a.host}:{a.port} ({e.strerror or e}). Try --port with another number.", file=sys.stderr); return 2
    shown = f"http://{a.host}:{srv.server_address[1]}"
    print(f"AXI audit listening on {shown}, forwarding to {scheme}://{netloc}. Nothing in what is forwarded is changed.", file=sys.stderr)
    if path:
        print(f"  (using only {scheme}://{netloc} from --upstream; your agent's own path is passed along as it is)", file=sys.stderr)
    print(f"  Change the start of your agent's base URL (scheme and host) to {shown} and keep the rest: for example {scheme}://{netloc}/v1 becomes {shown}/v1.", file=sys.stderr)
    print(f"  Report: {'after ' + format(a.minutes, 'g') + ' minutes, or ' if a.minutes else ''}on Ctrl-C, or at any time from {shown}/axi-audit/report", file=sys.stderr)
    stop = threading.Event()
    if a.minutes:
        threading.Timer(a.minutes * 60, stop.set).start()
    if a.report_every:
        def loop():
            while not stop.wait(a.report_every):
                render(summarize(meter.snapshot(), prices, time.time() - meter.started)); print(flush=True)
        threading.Thread(target=loop, daemon=True).start()
    try:
        while not stop.wait(0.2):
            pass
    except KeyboardInterrupt:
        print(file=sys.stderr)
    srv.shutdown(); srv.server_close(); seconds = time.time() - meter.started
    render(summarize(meter.snapshot(), prices, seconds))
    if a.save:
        with open(a.save, "w") as f:
            json.dump(saved(meter, seconds), f, indent=1)
        print(f"  Saved to {a.save}: numbers and sizes only, no message text and no key.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
