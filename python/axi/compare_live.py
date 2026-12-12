"""The Test 23 job, both ways, on YOUR endpoint: the kept chat and AXI, the same stream of plain sentences, the same chatter, the same model, one command.

    python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <model id>                       # vLLM, SGLang, Ollama, LM Studio, any server with the OpenAI chat route
    python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <model id> --sessions 32          # 32 copies of the job at once, so the server's cache and queue gauges have a load to show
    OPENAI_API_KEY=... python3 -m axi.compare_live --base-url https://api.openai.com/v1 --model <model id>    # a hosted service (the key is read from the variable and never printed or written)
    GEMINI_API_KEY=... python3 -m axi.compare_live --base-url https://generativelanguage.googleapis.com/v1beta/openai --model <model id> --key-env GEMINI_API_KEY
    python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <model id> --steps 100 --sweep 8,16,32,64 --slo-p95 8   # how many sessions each arm holds with a step's p95 latency under 8 s

From a clone of the repository: `cd python` first. Standard library only; `axi/easy.py` is used as it is.

What runs. One stream of messages (docs/GEMINI_FUZZY_TEST.md, Test 23: an events desk's list, facts arriving as ordinary sentences with corrections, loose references and a paragraph of office chatter around each,
a question every tenth turn from the 20th). The script writes the messages from a hidden true list, so every step is marked by an exact match, never by another model's opinion.
  kept chat  the system text and every turn and every reply kept and re-sent; each reply is applied as it comes.
  AXI        the host holds the exact list and shows it at every step; the model proposes one change; a check admits or refuses it; nothing is kept in the chat.
With --sessions N each arm runs N independent copies of the job at once (copy i uses the stream of seed + i); the kept-chat copies run first, then the AXI copies.
What it prints for each arm: steps where the held list is exactly the true list, questions answered right, the prompt and reply tokens of every step as the SERVER counted them (usage in each response;
characters / 4 and a note when the server gives none), the prompt at the last step, tokens per exact step, and the arm's wall time and call latency. With --save the per-step numbers go to a file you can share
or feed to your own benchmark.
Latency and throughput. A step's latency is everything the step took, retries included (the "step latency" rows); a job is correct when all its steps ran and the held list at the last step is the true list.
--sweep 8,16,32 runs the two arms at each session count and prints one row per count and arm; with --slo-p95 SECONDS it also names, for each arm, the largest count whose step p95 stays under that target
and the correct jobs per hour of the server at that count. The server is yours: start it with the settings you would really run (prefix caching, KV offload, batch limits) for both arms; this script only drives it.
While an arm runs, the server's own Prometheus page (<scheme>://<host>/metrics by default, --metrics URL to name another, --metrics off to skip it; no key is sent to it) is read every two seconds:
the highest value of each cache, queue and offload gauge, the increase of each counter and the prefix-cache hit rate are printed for the largest count and saved with --save."""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from axi.demo import EVENTS_ABOUT, _clean, retrying
from axi.easy import AxiState
from axi.experiments import gemini_fuzzy as F


def endpoint_chat(base_url, model, api_key="", timeout=300.0, max_tokens=1024, **body):
    """POST {base_url}/chat/completions, temperature 0. `.last_usage()` gives the server's own count of the last call: prompt_tokens, completion_tokens and, when it reports them, cached_tokens."""
    url = base_url.rstrip("/") + "/chat/completions"; local = threading.local()
    def chat(messages):
        payload = dict({"model": model, "messages": messages, "temperature": 0}, **({"max_tokens": max_tokens} if max_tokens else {}), **body)
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + api_key} if api_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: out = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP Error {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        u = out.get("usage") or {}; det = u.get("prompt_tokens_details") or {}
        local.u = dict(prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"), cached_tokens=det.get("cached_tokens"))
        return (out["choices"][0]["message"].get("content")) or ""
    chat.last_usage = lambda: getattr(local, "u", None)
    return chat


class Meter:
    """Wraps a chat for ONE session and records what every call sent and produced, from the server's own usage numbers, and how long it took. A server that gives no usage numbers gets
    characters / 4 for the whole run, and `estimated` says so."""
    def __init__(self, chat):
        self.chat, self.rows, self.estimated, self._u = chat, [], False, None
        self.last_usage = lambda: self._u

    def __call__(self, messages):
        t0 = time.time(); text = self.chat(messages); sec = time.time() - t0; u = self.chat.last_usage() or {}
        pt, ct, cached = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cached_tokens")
        if pt is None or ct is None:
            self.estimated = True; pt = sum(len(m["content"]) for m in messages) // 4; ct = len(text) // 4; cached = None
        self.rows.append(dict(prompt=int(pt), reply=int(ct), cached=None if cached is None else int(cached), sec=sec))
        self._u = dict(prompt_tokens=int(pt), completion_tokens=int(ct)); return text


_METRIC_WORDS = ("cache", "kv", "waiting", "running", "queue", "preempt", "offload", "token_usage")
_SKIP_SUFFIXES = ("_bucket", "_sum", "_count", "_created")


def parse_metrics(text):
    """Prometheus text -> (values, types). `values` maps a metric name to its samples across label sets; histogram parts are left out; only names about cache, KV, queues, preemption and offload are kept."""
    values, types = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith("#"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] == "TYPE": types[parts[2]] = parts[3]
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]; rest = (line.rsplit("}", 1)[1] if "}" in line else line[len(name):]).split()
        if not rest or name.endswith(_SKIP_SUFFIXES) or not any(w in name.lower() for w in _METRIC_WORDS): continue
        try: values.setdefault(name, []).append(float(rest[0]))
        except ValueError: continue
    return values, types


def metrics_url(base_url, setting):
    """The page to read: `off` gives none, a URL is used as given, and `auto` is <scheme>://<host>/metrics of the endpoint."""
    if setting == "off": return None
    if setting and setting != "auto": return setting
    u = urllib.parse.urlsplit(base_url); return f"{u.scheme}://{u.netloc}/metrics"


class MetricsSampler:
    """Reads a Prometheus page every `every` seconds while an arm runs. A gauge is reported as the highest value seen, a counter as its increase from the first reading to the last, and the prefix-cache hit
    rate from the increase of the hit and query counters when the server has them. No page (a hosted API, a wrong address) gives `stop()` = None and changes nothing else. No key is sent."""
    def __init__(self, url, every=2.0, timeout=3.0):
        self.url, self.every, self.timeout, self.ok = url, every, timeout, False
        self.gauges, self.first, self.last, self._stop, self._th = {}, {}, {}, threading.Event(), None

    def _read(self):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url), timeout=self.timeout) as r: text = r.read().decode("utf-8", "replace")
        except Exception: return False
        values, types = parse_metrics(text)
        for name, vs in values.items():
            if types.get(name) == "counter" or name.endswith("_total"):
                self.first.setdefault(name, sum(vs)); self.last[name] = sum(vs)
            else: self.gauges[name] = max(self.gauges.get(name, vs[0]), max(vs))
        return True

    def start(self):
        self.ok = self._read()
        if self.ok:
            def loop():
                while not self._stop.wait(self.every): self._read()
            self._th = threading.Thread(target=loop, daemon=True); self._th.start()
        return self

    def stop(self):
        if not self.ok: return None
        self._stop.set(); self._th.join(); self._read()
        counters = {n: self.last[n] - self.first[n] for n in self.last}
        hits = next((v for n, v in counters.items() if n.endswith("prefix_cache_hits_total")), None); queries = next((v for n, v in counters.items() if n.endswith("prefix_cache_queries_total")), None)
        return dict(gauges_highest=dict(self.gauges), counters_increase=counters, prefix_cache_hit_rate=(hits / queries) if (hits is not None and queries) else None)


def _row(t, st, calls, exact, right):
    cached = None if any(c["cached"] is None for c in calls) else sum(c["cached"] for c in calls)
    return dict(t=t, kind=st["kind"], calls=len(calls), prompt=sum(c["prompt"] for c in calls), reply=sum(c["reply"] for c in calls), cached=cached, sec=round(sum(c["sec"] for c in calls), 3),
                exact=bool(exact), right=right)


def _right(st, answer):
    return None if st["kind"] != "query" else bool(answer is not None and F.norm_answer(answer) == F.norm_answer(st["answer"]))


def run_kept(meter, seed, steps, progress=None):
    """The kept chat: every turn and reply stays in the conversation; each reply is applied as it comes."""
    stream = F.make_stream(seed); live = {}; history = []; out = []; chat = retrying(meter)
    for t in range(1, steps + 1):
        st, _ = stream.next(); user = {"role": "user", "content": F.user_text(seed, t, st, None)}; n0 = len(meter.rows)
        try: text = chat([{"role": "system", "content": F.SYSTEM_K}] + history + [user])
        except Exception as e: return out, f"stopped before step {t}: {str(e)[:200]}"
        p = F.parse_reply(text)
        if st["kind"] != "query" and p is not None and "ops" in p: live = F.blind_apply(live, p["ops"])
        history += [user, {"role": "assistant", "content": text}]
        out.append(_row(t, st, meter.rows[n0:], _clean(live) == _clean(stream.live), _right(st, p.get("answer") if p else None)))
        if progress: progress("kept chat", t, steps)
    return out, ""


def run_axi(meter, seed, steps, progress=None):
    """AXI: the host holds the list, shows it at every step, admits or refuses each proposed change."""
    stream = F.make_stream(seed); desk = AxiState(retrying(meter), about=EVENTS_ABOUT); out = []
    for t in range(1, steps + 1):
        st, _ = stream.next(); around = F.chatter(seed, t); n0 = len(meter.rows)
        try: r = desk.ask(st["message"], around=around) if st["kind"] == "query" else desk.step(st["message"], around=around)
        except Exception as e: return out, f"stopped before step {t}: {str(e)[:200]}"
        out.append(_row(t, st, meter.rows[n0:], _clean(desk.state) == _clean(stream.live), _right(st, r.answer)))
        if progress: progress("AXI", t, steps)
    return out, ""


def run_sessions(runner, make_chat, sessions, seed, steps, progress=None):
    """`sessions` independent copies of one arm at once (copy i uses seed + i, its own conversation and its own meter). Returns the finished copies, their stop messages, the meters and the wall time."""
    meters = [Meter(make_chat()) for _ in range(sessions)]; results = [([], "")] * sessions
    def work(i): results[i] = runner(meters[i], seed + i, steps, progress if sessions == 1 else None)
    t0 = time.time()
    if sessions == 1: work(0)
    else:
        ths = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(sessions)]
        for th in ths: th.start()
        for th in ths: th.join()
    return [r[0] for r in results], [r[1] for r in results], meters, time.time() - t0


def _pct(sorted_values, p):
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))] if sorted_values else None


def summarize(per_session, meters=(), wall=None, planned=None):
    """One arm over all its copies. `per_session`: the rows of each copy; `planned`: the steps each copy was to run (a job is correct when all of them ran and the held list at the last one is the true list)."""
    rows = [r for rs in per_session for r in rs]; n = len(rows); ex = sum(r["exact"] for r in rows); q = [r for r in rows if r["kind"] == "query"]
    prompt, reply = sum(r["prompt"] for r in rows), sum(r["reply"] for r in rows)
    cached = None if not rows or any(r["cached"] is None for r in rows) else sum(r["cached"] for r in rows)
    lasts = [rs[-1]["prompt"] for rs in per_session if rs]; lat = sorted(c["sec"] for m in meters for c in m.rows); step_lat = sorted(r["sec"] for r in rows)
    jobs = sum(1 for rs in per_session if planned and len(rs) == planned and rs[-1]["exact"]) if planned else None
    return dict(sessions=len(per_session), steps=n, exact=ex, questions=len(q), questions_right=sum(1 for r in q if r["right"]), calls=sum(r["calls"] for r in rows), prompt_total=prompt, reply_total=reply,
                prompt_mean=prompt / n if n else 0, reply_mean=reply / n if n else 0, prompt_last=sum(lasts) / len(lasts) if lasts else 0, cached_total=cached,
                per_exact=(prompt + reply) / ex if ex else None, computed_per_exact=((prompt - cached) + reply) / ex if (ex and cached is not None) else None,
                wall_seconds=wall, exact_per_minute=(ex * 60 / wall) if (wall and ex) else None, latency_p50=_pct(lat, 0.5), latency_p95=_pct(lat, 0.95),
                step_latency_p50=_pct(step_lat, 0.5), step_latency_p95=_pct(step_lat, 0.95), jobs_correct=jobs, jobs_per_hour=(jobs * 3600 / wall) if (wall and jobs is not None) else None)


def report(k, a, planned, sessions, estimated, notes, out=print):
    def num(v, d=0): return "n/a" if v is None else f"{v:,.{d}f}"
    out(f"\nTest 23 job on your endpoint: {planned} steps planned" + (f" in each of {sessions} sessions at once" if sessions > 1 else "") + ", same stream and chatter for both arms\n")
    out(f"   {'':<58}{'kept chat':>14}{'AXI':>14}")
    rows = [("steps run", f"{k['steps']}", f"{a['steps']}"), ("held list = true list", f"{k['exact']} of {k['steps']}", f"{a['exact']} of {a['steps']}"),
            ("questions answered right", f"{k['questions_right']} of {k['questions']}", f"{a['questions_right']} of {a['questions']}"), ("model calls", f"{k['calls']}", f"{a['calls']}"),
            ("prompt tokens a step, mean", num(k["prompt_mean"]), num(a["prompt_mean"])), ("prompt tokens at the last step" + (", mean of sessions" if sessions > 1 else ""), num(k["prompt_last"]), num(a["prompt_last"])),
            ("reply tokens a step, mean", num(k["reply_mean"], 1), num(a["reply_mean"], 1)), ("prompt + reply tokens per exact step", num(k["per_exact"]), num(a["per_exact"]))]
    if k["cached_total"] is not None and a["cached_total"] is not None:
        rows.append(("tokens the server reports as cached", num(k["cached_total"]), num(a["cached_total"]))); rows.append(("computed tokens per exact step (prompt - cached + reply)", num(k["computed_per_exact"]), num(a["computed_per_exact"])))
    rows += [("wall time of the arm, seconds", num(k["wall_seconds"], 1), num(a["wall_seconds"], 1)), ("exact steps per minute", num(k["exact_per_minute"], 1), num(a["exact_per_minute"], 1)),
             ("call latency p50 / p95, seconds", f"{num(k['latency_p50'], 2)} / {num(k['latency_p95'], 2)}", f"{num(a['latency_p50'], 2)} / {num(a['latency_p95'], 2)}"),
             ("step latency p50 / p95, seconds (retries included)", f"{num(k['step_latency_p50'], 2)} / {num(k['step_latency_p95'], 2)}", f"{num(a['step_latency_p50'], 2)} / {num(a['step_latency_p95'], 2)}")]
    if k["jobs_correct"] is not None:
        rows += [("correct jobs (all steps run, last held list exact)", f"{k['jobs_correct']} of {sessions}", f"{a['jobs_correct']} of {sessions}"),
                 ("correct jobs per hour of this server", num(k["jobs_per_hour"], 1), num(a["jobs_per_hour"], 1))]
    for name, x, y in rows: out(f"   {name:<58}{x:>14}{y:>14}")
    out("\n   " + ("Token counts are characters / 4: this server gave no usage numbers." if estimated else "Token counts are the server's own usage numbers for every call."))
    for n in notes: out("   " + n)
    out("   The server's settings are yours (prefix caching, offload, batch limits) and apply to both arms; --save writes every step for your own analysis.")


def server_block(kserver, aserver, out=print):
    """The server's own gauges and counters for the two arms, from its Prometheus page."""
    if not kserver and not aserver:
        out("   No Prometheus page was found on the server, so its cache and queue gauges were not recorded (--metrics URL names a page, --metrics off skips the look)."); return
    ks, as_ = kserver or {}, aserver or {}
    def val(d, key, name): return d.get(key, {}).get(name)
    def fmt(v): return "-" if v is None else (f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}")
    out("\n   The server's own numbers during each arm (its /metrics page; gauges: highest seen, counters: increase)\n")
    out(f"   {'':<58}{'kept chat':>14}{'AXI':>14}")
    hk, ha = ks.get("prefix_cache_hit_rate"), as_.get("prefix_cache_hit_rate")
    if hk is not None or ha is not None: out(f"   {'prefix-cache hit rate (increase of hits / queries)':<58}{fmt(hk):>14}{fmt(ha):>14}")
    names = sorted(set(ks.get("gauges_highest", {})) | set(as_.get("gauges_highest", {})))
    for name in names[:20]: out(f"   {name + ' (highest)':<58}{fmt(val(ks, 'gauges_highest', name)):>14}{fmt(val(as_, 'gauges_highest', name)):>14}")
    cnames = sorted(set(ks.get("counters_increase", {})) | set(as_.get("counters_increase", {})))
    for name in cnames[:12]: out(f"   {name + ' (increase)':<58}{fmt(val(ks, 'counters_increase', name)):>14}{fmt(val(as_, 'counters_increase', name)):>14}")
    if len(names) > 20 or len(cnames) > 12: out("   (more gauges and counters are in the --save file)")


def sweep_report(runs, planned, slo, out=print):
    """One row per session count and arm, and, with a step-latency target, the largest count each arm held under it."""
    def num(v, d=0): return "n/a" if v is None else f"{v:,.{d}f}"
    out(f"\nTest 23 job on your endpoint at several session counts: {planned} steps in each session, both arms at each count\n")
    out(f"   {'sessions':>8}  {'arm':<10}{'correct jobs':>14}{'exact steps':>13}{'exact steps/min':>17}{'correct jobs/hour':>19}{'step p50 / p95 s':>20}")
    for r in runs:
        for arm, s in (("kept chat", r["kept_chat"]), ("AXI", r["axi"])):
            out(f"   {r['sessions']:>8}  {arm:<10}{s['jobs_correct']!s:>14}{str(s['exact']) + ' of ' + str(s['steps']):>13}{num(s['exact_per_minute'], 1):>17}{num(s['jobs_per_hour'], 1):>19}"
                f"{num(s['step_latency_p50'], 2) + ' / ' + num(s['step_latency_p95'], 2):>20}")
    if slo is not None:
        out(f"\n   Largest session count whose step p95 stayed at or under {slo:g} s (retries included):")
        for arm, key in (("kept chat", "kept_chat"), ("AXI", "axi")):
            ok = [r for r in runs if r[key]["step_latency_p95"] is not None and r[key]["step_latency_p95"] <= slo]
            if ok: best = max(ok, key=lambda r: r["sessions"]); s = best[key]; out(f"   {arm:<10} {best['sessions']} sessions: {s['jobs_correct']} correct jobs, {num(s['jobs_per_hour'], 1)} correct jobs per hour, {s['exact']} of {s['steps']} steps exact")
            else: out(f"   {arm:<10} no count in this sweep stayed under the target")


def main(argv=None):
    p = argparse.ArgumentParser(description="Test 23, kept chat against AXI, on your own OpenAI-compatible endpoint")
    p.add_argument("--base-url", required=True, help="for example http://localhost:8000/v1; the route used is <base-url>/chat/completions")
    p.add_argument("--model", required=True); p.add_argument("--steps", type=int, default=40, help="steps of the stream per arm and session (default 40; the kept chat's prompt grows with every step)")
    p.add_argument("--sessions", type=int, default=1, help="independent copies of the job run at once per arm (default 1; copy i uses seed + i)")
    p.add_argument("--sweep", help="several session counts, for example 8,16,32,64: both arms run at each count and one row per count and arm is printed (replaces --sessions)")
    p.add_argument("--slo-p95", type=float, help="with --sweep: a step-latency target in seconds (retries included); names the largest count each arm held under it and the correct jobs per hour there")
    p.add_argument("--metrics", default="auto", help="the server's Prometheus page: auto (<scheme>://<host>/metrics), a URL, or off")
    p.add_argument("--seed", type=int, default=F.SEED); p.add_argument("--key-env", default="OPENAI_API_KEY", help="name of the environment variable that holds the key, if the server needs one")
    p.add_argument("--timeout", type=float, default=300.0); p.add_argument("--max-tokens", type=int, default=1024, help="reply limit per call; 0 leaves it to the server")
    p.add_argument("--save", help="write the per-step numbers of both arms to this JSON file (no key is written)")
    a = p.parse_args(argv)
    if not 1 <= a.steps <= 400: print("--steps must be between 1 and 400"); return 2
    try: levels = [int(x) for x in a.sweep.split(",") if x.strip()] if a.sweep else [a.sessions]
    except ValueError: print("--sweep is a comma-separated list of whole numbers, for example 8,16,32"); return 2
    if not levels or any(not 1 <= n <= 512 for n in levels): print("--sessions and every --sweep count must be between 1 and 512"); return 2
    if a.slo_p95 is not None and (not a.sweep or a.slo_p95 <= 0): print("--slo-p95 needs --sweep and a positive number of seconds"); return 2
    key = os.environ.get(a.key_env, ""); notes = []; make_chat = lambda: endpoint_chat(a.base_url, a.model, key, a.timeout, a.max_tokens); murl = metrics_url(a.base_url, a.metrics)
    def progress(arm, t, n):
        if t % 10 == 0 or t == n: print(f"   {arm}: step {t} of {n}", file=sys.stderr)
    def arm(runner, n):
        sampler = MetricsSampler(murl).start() if murl else None
        per, stops, meters, wall = run_sessions(runner, make_chat, n, a.seed, a.steps, progress)
        return per, stops, meters, wall, (sampler.stop() if sampler else None)
    runs, est = [], False
    for n in levels:
        if n > 1 or len(levels) > 1: print(f"   running {n} session(s) of the kept chat at once, then {n} of AXI", file=sys.stderr)
        kr, kstops, kms, kwall, kserver = arm(run_kept, n); arows, astops, ams, awall, aserver = arm(run_axi, n)
        for name, stops in (("Kept chat", kstops), ("AXI", astops)):
            bad = [s for s in stops if s]
            if bad: notes.append((f"With {n} sessions: " if len(levels) > 1 else "") + f"{name}: {len(bad)} of {n} session(s) {bad[0]}" + (" (a long kept chat can pass the model's context limit)" if name == "Kept chat" else "") + ".")
        est = est or any(m.estimated for m in kms + ams)
        runs.append(dict(sessions=n, kept_chat=summarize(kr, kms, kwall, a.steps), axi=summarize(arows, ams, awall, a.steps), kr=kr, arows=arows, kserver=kserver, aserver=aserver))
    if not any(any(r["kr"]) or any(r["arows"]) for r in runs): print("\n".join(notes) or "no step finished"); return 1
    last = runs[-1]
    if len(levels) == 1: report(last["kept_chat"], last["axi"], a.steps, levels[0], est, notes)
    else:
        sweep_report(runs, a.steps, a.slo_p95); print("\n   " + ("Token counts are characters / 4: this server gave no usage numbers." if est else "Token counts are the server's own usage numbers for every call."))
        for n in notes: print("   " + n)
        print(f"   Server gauges below are for the largest count ({last['sessions']} sessions); --save writes them for every count.")
    if murl: server_block(last["kserver"], last["aserver"])
    if a.save:
        flat = lambda per: [dict(r, session=i) for i, rs in enumerate(per) for r in rs]
        runs_out = [dict(sessions=r["sessions"], kept_chat=dict(summary=r["kept_chat"], rows=flat(r["kr"]), server=r["kserver"]), axi=dict(summary=r["axi"], rows=flat(r["arows"]), server=r["aserver"])) for r in runs]
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(dict(base_url=a.base_url, model=a.model, seed=a.seed, steps=a.steps, sessions=last["sessions"], sweep=levels if a.sweep else None, slo_p95=a.slo_p95, estimated=est,
                           kept_chat=runs_out[-1]["kept_chat"], axi=runs_out[-1]["axi"], runs=runs_out), f, indent=1)
        print(f"   per-step numbers saved to {a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
