"""The Test 23 job, both ways, on YOUR endpoint: the kept chat and AXI, the same stream of plain sentences, the same chatter, the same model, one command.

    python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <model id>                       # vLLM, SGLang, Ollama, LM Studio, any server with the OpenAI chat route
    python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <model id> --sessions 32          # 32 copies of the job at once, so the server's cache and queue gauges have a load to show
    OPENAI_API_KEY=... python3 -m axi.compare_live --base-url https://api.openai.com/v1 --model <model id>    # a hosted service (the key is read from the variable and never printed or written)
    GEMINI_API_KEY=... python3 -m axi.compare_live --base-url https://generativelanguage.googleapis.com/v1beta/openai --model <model id> --key-env GEMINI_API_KEY

From a clone of the repository: `cd python` first. Standard library only; `axi/easy.py` is used as it is.

What runs. One stream of messages (docs/GEMINI_FUZZY_TEST.md, Test 23: an events desk's list, facts arriving as ordinary sentences with corrections, loose references and a paragraph of office chatter around each,
a question every tenth turn from the 20th). The script writes the messages from a hidden true list, so every step is marked by an exact match, never by another model's opinion.
  kept chat  the system text and every turn and every reply kept and re-sent; each reply is applied as it comes.
  AXI        the host holds the exact list and shows it at every step; the model proposes one change; a check admits or refuses it; nothing is kept in the chat.
With --sessions N each arm runs N independent copies of the job at once (copy i uses the stream of seed + i); the kept-chat copies run first, then the AXI copies.
What it prints for each arm: steps where the held list is exactly the true list, questions answered right, the prompt and reply tokens of every step as the SERVER counted them (usage in each response;
characters / 4 and a note when the server gives none), the prompt at the last step, tokens per exact step, and the arm's wall time and call latency. With --save the per-step numbers go to a file you can share
or feed to your own benchmark. Throughput at a latency target and sessions per GPU are measured by your own serving benchmark; the per-step prompt sizes printed here are the input to that."""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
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


def summarize(per_session, meters=(), wall=None):
    """One arm over all its copies. `per_session`: the rows of each copy."""
    rows = [r for rs in per_session for r in rs]; n = len(rows); ex = sum(r["exact"] for r in rows); q = [r for r in rows if r["kind"] == "query"]
    prompt, reply = sum(r["prompt"] for r in rows), sum(r["reply"] for r in rows)
    cached = None if not rows or any(r["cached"] is None for r in rows) else sum(r["cached"] for r in rows)
    lasts = [rs[-1]["prompt"] for rs in per_session if rs]; lat = sorted(c["sec"] for m in meters for c in m.rows)
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None
    return dict(sessions=len(per_session), steps=n, exact=ex, questions=len(q), questions_right=sum(1 for r in q if r["right"]), calls=sum(r["calls"] for r in rows), prompt_total=prompt, reply_total=reply,
                prompt_mean=prompt / n if n else 0, reply_mean=reply / n if n else 0, prompt_last=sum(lasts) / len(lasts) if lasts else 0, cached_total=cached,
                per_exact=(prompt + reply) / ex if ex else None, computed_per_exact=((prompt - cached) + reply) / ex if (ex and cached is not None) else None,
                wall_seconds=wall, exact_per_minute=(ex * 60 / wall) if (wall and ex) else None, latency_p50=pct(0.5), latency_p95=pct(0.95))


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
             ("call latency p50 / p95, seconds", f"{num(k['latency_p50'], 2)} / {num(k['latency_p95'], 2)}", f"{num(a['latency_p50'], 2)} / {num(a['latency_p95'], 2)}")]
    for name, x, y in rows: out(f"   {name:<58}{x:>14}{y:>14}")
    out("\n   " + ("Token counts are characters / 4: this server gave no usage numbers." if estimated else "Token counts are the server's own usage numbers for every call."))
    for n in notes: out("   " + n)
    out("   Throughput at a latency target and sessions per GPU come from your own serving benchmark; the per-step prompt sizes above (--save writes them for every step) are its input.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Test 23, kept chat against AXI, on your own OpenAI-compatible endpoint")
    p.add_argument("--base-url", required=True, help="for example http://localhost:8000/v1; the route used is <base-url>/chat/completions")
    p.add_argument("--model", required=True); p.add_argument("--steps", type=int, default=40, help="steps of the stream per arm and session (default 40; the kept chat's prompt grows with every step)")
    p.add_argument("--sessions", type=int, default=1, help="independent copies of the job run at once per arm (default 1; copy i uses seed + i)")
    p.add_argument("--seed", type=int, default=F.SEED); p.add_argument("--key-env", default="OPENAI_API_KEY", help="name of the environment variable that holds the key, if the server needs one")
    p.add_argument("--timeout", type=float, default=300.0); p.add_argument("--max-tokens", type=int, default=1024, help="reply limit per call; 0 leaves it to the server")
    p.add_argument("--save", help="write the per-step numbers of both arms to this JSON file (no key is written)")
    a = p.parse_args(argv)
    if not 1 <= a.steps <= 400: print("--steps must be between 1 and 400"); return 2
    if not 1 <= a.sessions <= 512: print("--sessions must be between 1 and 512"); return 2
    key = os.environ.get(a.key_env, ""); notes = []; make_chat = lambda: endpoint_chat(a.base_url, a.model, key, a.timeout, a.max_tokens)
    def progress(arm, t, n):
        if t % 10 == 0 or t == n: print(f"   {arm}: step {t} of {n}", file=sys.stderr)
    if a.sessions > 1: print(f"   running {a.sessions} sessions of the kept chat at once, then {a.sessions} of AXI", file=sys.stderr)
    kr, kstops, kms, kwall = run_sessions(run_kept, make_chat, a.sessions, a.seed, a.steps, progress)
    arows, astops, ams, awall = run_sessions(run_axi, make_chat, a.sessions, a.seed, a.steps, progress)
    for name, stops in (("Kept chat", kstops), ("AXI", astops)):
        bad = [s for s in stops if s]
        if bad: notes.append(f"{name}: {len(bad)} of {a.sessions} session(s) {bad[0]}" + (" (a long kept chat can pass the model's context limit)" if name == "Kept chat" else "") + ".")
    if not any(kr) and not any(arows): print("\n".join(notes) or "no step finished"); return 1
    k, ax = summarize(kr, kms, kwall), summarize(arows, ams, awall); est = any(m.estimated for m in kms + ams)
    report(k, ax, a.steps, a.sessions, est, notes)
    if a.save:
        flat = lambda per: [dict(r, session=i) for i, rs in enumerate(per) for r in rs]
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(dict(base_url=a.base_url, model=a.model, seed=a.seed, steps=a.steps, sessions=a.sessions, estimated=est, kept_chat=dict(summary=k, rows=flat(kr)), axi=dict(summary=ax, rows=flat(arows))), f, indent=1)
        print(f"   per-step numbers saved to {a.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
