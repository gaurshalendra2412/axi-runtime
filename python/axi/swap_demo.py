"""Swap the model in the middle of a job: one held list, several models taking turns, every step checked against the true list.

    GEMINI_API_KEY=... python3 axi_swap_demo.py --models gemini:<model id>,gemini:<another model id>
    python3 axi_swap_demo.py --models gemini:<model id>,openai:<model id>,anthropic:<model id> --steps 30     # one key per provider: GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY

AXI is a layer on the host side, for the company that runs the model; the model is unchanged. The host (axi/easy.py) holds the exact list and rebuilds a short prompt from it at every step,
so the model only proposes one change and any model can take the next step: nothing is kept in the previous model's context. The models take the steps in turn;
when one fails (a timeout, a retired model name, a busy service) the same step goes to the next model in the list and the held list is unchanged by the failed call.
Architecture by Rajnish Choubey; tests built and run by Shalendra Gaur.

The job is the 400-turn stream of Test 23 (docs/GEMINI_FUZZY_TEST.md), the same one `axi-demo --live` uses; the true list is known, so the output says at every step whether the held list is it.
"""
import argparse
import os
import sys
import time

from axi.demo import EVENTS_ABOUT, _clean, retrying
from axi.easy import AxiState, _usage_holder, anthropic_chat, gemini_chat, openai_chat

KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def gemini_plain_chat(client, model, **config):
    """For models on the Gemini API that take no separate system text (the Gemma models): the rules and the message go into one user text. Same token counts as `gemini_chat`."""
    from google.genai import types
    local, last = _usage_holder()
    def chat(messages):
        r = client.models.generate_content(model=model, contents="\n\n".join(m["content"] for m in messages), config=types.GenerateContentConfig(**config))
        um = getattr(r, "usage_metadata", None)
        local.usage = {"prompt_tokens": getattr(um, "prompt_token_count", None), "completion_tokens": getattr(um, "candidates_token_count", None)} if um else None
        try: return r.text or ""
        except Exception: return ""                                             # a blocked or empty reply has no text
    chat.last_usage = last
    return chat


def build_chat(provider, model, key, timeout=45.0):
    """A call that has not answered after `timeout` seconds raises, so the step can go to the next model instead of waiting."""
    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout * 1000)))
        return (gemini_plain_chat if model.lower().startswith("gemma") else gemini_chat)(client, model, max_output_tokens=2048)
    if provider == "openai":
        import openai
        return openai_chat(openai.OpenAI(api_key=key, timeout=timeout), model)
    import anthropic
    return anthropic_chat(anthropic.Anthropic(api_key=key, timeout=timeout), model)


def run_swap(chats, steps=20, before_step=None, chatter=False, out=print):
    """`chats`: {label: chat}. Step t goes to the label (t-1) mod n; if that call fails, to the next labels in turn. Returns a summary dict (and the rows)."""
    from axi.experiments import gemini_fuzzy as F
    labels = list(chats); cur = {"label": labels[0]}

    def router(messages): return chats[cur["label"]](messages)
    router.last_usage = lambda: getattr(chats[cur["label"]], "last_usage", lambda: None)()

    desk = AxiState(router, about=EVENTS_ABOUT); stream = F.make_stream(F.SEED); rows = []; before = 0
    out(f"   {'step':>4}  {'model':<34} {'prompt tokens':>13} {'calls':>5} {'held = true':>11}   request")
    for t in range(1, steps + 1):
        st, _ = stream.next(); around = F.chatter(F.SEED, t) if chatter else ""
        if before_step: before_step(st)
        planned = labels[(t - 1) % len(labels)]; used = r = None; failed = []
        for label in [planned] + [x for x in labels if x != planned]:
            cur["label"] = label
            try:
                r = desk.ask(st["message"], around=around) if st["kind"] == "query" else desk.step(st["message"], around=around); used = label; break
            except Exception as e:
                failed.append(f"{label} ({type(e).__name__})")
        if used is None:
            out(f"   {t:>4}  every model failed this step ({'; '.join(failed)}). The held list is unchanged; run the same step again when a model answers.")
            rows.append(dict(t=t, planned=planned, used=None, failed=failed, exact=False)); break
        u = desk.usage(); tok = u["prompt_tokens"] if u["prompt_tokens"] is not None else u["prompt_chars_over_4"]; this = tok - before; before = tok
        ok = _clean(desk.state) == _clean(stream.live)
        right = (F.norm_answer(r.answer) == F.norm_answer(st["answer"])) if st["kind"] == "query" else None
        rows.append(dict(t=t, planned=planned, used=used, failed=failed, exact=ok, kind=st["kind"], answer_right=right, calls=r.calls, tokens=this))
        note = f"   (took over from {', '.join(failed)})" if failed else ""
        out(f"   {t:>4}  {used:<34} {this:>13,} {r.calls:>5} {'yes' if ok else 'NO':>11}   {st['message'][:48]}{note}")
    done = [x for x in rows if x["used"]]; qs = [x for x in done if x["kind"] == "query"]
    s = dict(steps=len(done), exact=sum(1 for x in done if x["exact"]), questions=len(qs), answers_right=sum(1 for x in qs if x["answer_right"]),
             swaps=sum(1 for a, b in zip(done, done[1:]) if a["used"] != b["used"]), failovers=sum(1 for x in done if x["failed"]),
             used={l: sum(1 for x in done if x["used"] == l) for l in labels}, rows=rows)
    out(f"\n   held list exactly the true list on {s['exact']} of {s['steps']} steps; {s['answers_right']} of {s['questions']} questions answered right;"
        f" the model changed {s['swaps']} times; {s['failovers']} steps were handed on after a failed call.")
    out("   steps taken by each: " + ", ".join(f"{l} {n}" for l, n in s["used"].items()))
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description="One held list, several models taking turns")
    p.add_argument("--models", required=True, help="comma-separated provider:model, e.g. gemini:<id>,openai:<id>,anthropic:<id> (at least two)")
    p.add_argument("--steps", type=int, default=20); p.add_argument("--chatter", action="store_true", help="put 30 sentences of office chatter around every message, as Test 23 does")
    p.add_argument("--timeout", type=float, default=45.0, help="seconds a model call may take before the step goes to the next model (default 45)")
    a = p.parse_args(argv); items = [x.strip() for x in a.models.split(",") if x.strip()]; chats = {}
    for item in items:
        provider, _, model = item.partition(":")
        if provider not in KEYS or not model: print(f"'{item}' is not provider:model with provider gemini, openai or anthropic"); return 2
    if len(items) < 2: print("--models needs at least two entries"); return 2
    for item in items:
        provider, _, model = item.partition(":"); key = os.environ.get(KEYS[provider])
        if not key: print(f"set the key first, for example: export {KEYS[provider]}=...   (it is read from the environment and never printed or written)"); return 2
        chats[item] = retrying(build_chat(provider, model, key, a.timeout), tries=2)
    print("SWAP: your keys, your models; the host holds the list, so any model can take the next step\n")
    t0 = time.time(); s = run_swap(chats, a.steps, chatter=a.chatter); print(f"   ({time.time() - t0:.0f} s)")
    return 0 if s["exact"] == s["steps"] == a.steps else 1


if __name__ == "__main__":
    sys.exit(main())
