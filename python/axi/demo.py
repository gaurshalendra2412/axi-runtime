"""AXI in five minutes: see it, price it, run it on your own key.   After `pip install` the command is `axi-demo`; from a copy of the repo, `python3 axi_easy_demo.py` in the python folder does the same.

    axi-demo                                      # 1. REPLAY: the 400 real replies Gemini 3.8 Flash gave in Test 23, pushed through axi/easy.py with NO rules (no key, no model, ~2 seconds)
    axi-demo --savings                            # 2. what the same job costs as a kept chat and with AXI; change the numbers to yours (see --help)
    GEMINI_API_KEY=... axi-demo --live --provider gemini --model <model id>     # 3. LIVE: 20 steps on your key; prints the real prompt tokens of every step

AXI is a layer on the host side, for the company that runs the model; the model is unchanged. Architecture by Rajnish Choubey; tests built and run by Shalendra Gaur.
The replay reads the saved run of Test 23 (docs/GEMINI_FUZZY_TEST.md), packaged as axi/data/axi_gemini_fuzzy_seed20261122_default.json, a byte-identical copy of docs/results/axi_gemini_fuzzy_seed20261122_default.json
(a test checks that): 400 turns of plain sentences, each with 30 sentences of office chatter around it, the list of items held by the host and shown to the model at every step.
Nothing is read from the saved flags: the held list is rebuilt step by step by the loop and compared with the true list.
"""
import argparse
import json
import os
import re
import sys
import time

from axi.easy import AxiState, anthropic_chat, gemini_chat, openai_chat

# what the replay points to when it ends: the same loop around the model call you already make (printed on stderr, so the recorded output of the replay is unchanged)
TIP_CODE = '''from axi.easy import AxiState, openai_chat        # or anthropic_chat, gemini_chat, http_chat (vLLM, SGLang, Ollama, LM Studio)
desk = AxiState(openai_chat(client, "your-model"), about="the bookings of a small events desk")
desk.step("Amber Gallery is Priya's, Friday, confirmed.")      # the host holds the exact list; the model proposes one change
print(desk.state_text())                                        # the exact list'''
TIP = ("\nThat was the replay of our saved run. To use AXI in your own project (about 2 minutes), wrap the model call you already make:\n\n"
       + "\n".join("    " + ln for ln in TIP_CODE.splitlines())
       + "\n\nGuide: https://github.com/gaurshalendra2412/axi-runtime/blob/main/docs/FIVE_MINUTES.md\n")
# a provider that answers "busy" for a moment should not end a live run
TRANSIENT = re.compile(r"\b(429|500|502|503|504)\b|unavailable|overloaded|timed out|timeout|rate limit|resource.exhausted", re.I)

# the saved real run travels inside the package (axi/data), so the replay works after `pip install` with no copy of the repository
SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "axi_gemini_fuzzy_seed20261122_default.json")
# the live path names the facts, as the Test 23 prompt did: with nothing said the model chooses its own names, and the comparison below reads them by name
EVENTS_ABOUT = ("the bookings of a small events desk. Each item has up to four facts, named exactly owner (a first name), day (a weekday), amount (a number of 100 to 990, digits only) "
                "and status (pending, confirmed, on hold or waiting on payment)")


def _clean(s):
    return {n: {f: (int(v) if f == "amount" and str(v).strip().isdigit() else (str(v).strip().lower() if isinstance(v, str) else v)) for f, v in facts.items()} for n, facts in s.items()}


def replay():
    from axi.experiments import gemini_fuzzy as F
    d = json.load(open(SAVED)); rows, krows = d["A"]["rows"], d["K"]["rows"]; stream = F.make_stream(F.SEED); cur = {"i": 0}
    desk = AxiState(lambda m: rows[cur["i"]]["text"], about="the bookings of a small events desk", max_reasks=0)       # no fields, no names: the structural check only
    print("1. REPLAY of the real run (Gemini 3.8 Flash, 400 turns of plain sentences with chatter; every reply is the model's own, saved). No rules were given to the loop.\n")
    print(f"   {'steps':>9} {'held list = true list':>22} {'prompt tokens/step, AXI':>26} {'prompt tokens/step, kept chat':>31}")
    exact = qok = nq = 0; t0 = time.time()
    for i, rec in enumerate(rows):
        st, _ = stream.next(); cur["i"] = i
        if st["kind"] == "query":
            nq += 1; qok += int(F.norm_answer(desk.ask(st["message"]).answer) == F.norm_answer(st["answer"]))
        else: desk.step(st["message"])
        exact += int(_clean(desk.state) == _clean(stream.live))
        if (i + 1) % 100 == 0:
            a = [r["prompt_tokens"] for r in rows[i - 99:i + 1]]; k = [r["prompt_tokens"] for r in krows[i - 99:i + 1]]
            print(f"   {i + 1:>9} {exact:>16} of {i + 1:<3} {sum(a) // 100:>26,} {sum(k) // 100:>31,}")
    n = len(rows); ma = sum(r["prompt_tokens"] for r in rows) / n; mk = sum(r["prompt_tokens"] for r in krows) / n
    print(f"\n   held list exactly the true list on {exact} of {n} steps; {qok} of {nq} questions answered right ({time.time() - t0:.1f} s, no model called)")
    print(f"   mean prompt: {ma:,.0f} tokens a step with AXI against {mk:,.0f} with the chat kept ({mk / ma:.0f} times), from the saved token counts of the real calls")
    print("   source: docs/GEMINI_FUZZY_TEST.md (Test 23). The list is held by the host; the chat is not kept.")
    return exact == n and qok == nq


def savings(a):
    """The bill of one job two ways. The kept chat's prompt at step t is first + (t-1)*turn tokens; AXI's is its mean prompt, which follows the size of the list, not t."""
    N, p_in, p_c, p_out = a.steps, a.price_in, a.price_cached, a.price_out
    chat_prompts = [a.first_prompt + (t - 1) * a.turn_tokens for t in range(1, N + 1)]; chat_total = sum(chat_prompts); axi_total = a.axi_prompt * N
    def usd(prompt_total, share, out_total): return ((prompt_total * (1 - share)) * p_in + (prompt_total * share) * p_c + out_total * p_out) / 1e6
    cold = usd(chat_total, 0.0, a.chat_out * N); warm = usd(chat_total, a.cached_share, a.chat_out * N); axi = usd(axi_total, 0.0, a.axi_out * N)
    print(f"2. SAVINGS: {N:,} steps; prices per million tokens: input ${p_in:g}, cached input ${p_c:g}, output ${p_out:g}\n")
    print(f"   kept chat: prompt grows from {chat_prompts[0]:,.0f} to {chat_prompts[-1]:,.0f} tokens a step ({chat_total:,.0f} sent in all); {a.chat_out:g} reply tokens a step")
    print(f"   with AXI:  prompt {a.axi_prompt:,.0f} tokens a step at every step ({axi_total:,.0f} in all); {a.axi_out:g} reply tokens a step\n")
    print(f"   {'':<56}{'dollars':>10}{'per step':>12}{'times AXI':>12}")
    for name, v in ((f"kept chat, prompt cache off", cold), (f"kept chat, {a.cached_share:.0%} of the prompt served from the cache", warm), ("AXI (a fresh short prompt each step)", axi)):
        print(f"   {name:<56}{v:>10.2f}{v / N:>12.5f}{v / axi:>12.1f}")
    print("\n   The defaults are the measured job of Test 23 (Gemini 3.8 Flash: first prompt 849, +495 tokens a turn, 34 reply tokens a step in the chat, 1,177-token mean prompt and 145 reply tokens a step with AXI, 97% served from the cache).")
    print("   Put your own in: --steps, --first-prompt, --turn-tokens, --axi-prompt, --price-in/--price-cached/--price-out. `desk.usage()` gives your own mean prompt for --axi-prompt after a trial run.")
    print("   One step costs more or less depending on your prices and your state size; the SHAPE does not change: the chat's prompt rises with every step, AXI's follows the size of the list.")


def retrying(chat, tries=4, wait=2.0, sleep=time.sleep):
    """The same model call, repeated after 2, 4 and 8 seconds when the service answers busy (503, 429, overloaded, a timeout); any other error is raised at once. The adapter's token count is kept."""
    def call(messages):
        for k in range(tries):
            try: return chat(messages)
            except Exception as e:
                if k == tries - 1 or not TRANSIENT.search(str(e)): raise
                print(f"   the service answered with a temporary error ({type(e).__name__}); trying again in {wait * 2 ** k:g} s", file=sys.stderr); sleep(wait * 2 ** k)
    if hasattr(chat, "last_usage"): call.last_usage = chat.last_usage
    return call


class _Fake:
    """For tests of the live path: answers every message with an `add` of the next free name."""
    def __init__(self): self.n = 0
    def __call__(self, messages):
        self.n += 1; return json.dumps({"ops": [{"op": "add", "name": f"Item {self.n}", "fields": {"day": "Friday"}}]})


def live(desk, steps=20):
    """`steps` live steps of the Test 23 stream on the model behind `desk`; prints the real prompt tokens of each and whether the held list is the true list."""
    from axi.experiments import gemini_fuzzy as F
    stream = F.make_stream(F.SEED); exact = 0; print("3. LIVE: your key, your model; the host holds the list, the prompt is rebuilt each step\n")
    print(f"   {'step':>4} {'prompt tokens':>14} {'calls':>6} {'held = true':>12}   request")
    before = 0
    for t in range(1, steps + 1):
        st, _ = stream.next(); around = F.chatter(F.SEED, t)
        r = desk.ask(st["message"], around=around) if st["kind"] == "query" else desk.step(st["message"], around=around)
        u = desk.usage(); tok = u["prompt_tokens"] if u["prompt_tokens"] is not None else u["prompt_chars_over_4"]; this = tok - before; before = tok
        ok = _clean(desk.state) == _clean(stream.live); exact += int(ok)
        print(f"   {t:>4} {this:>14,} {r.calls:>6} {'yes' if ok else 'NO':>12}   {st['message'][:60]}")
    print(f"\n   held list exactly the true list on {exact} of {steps} steps. The list now:\n" + "\n".join("   " + ln for ln in desk.state_text().splitlines()))
    return exact


def main(argv=None):
    p = argparse.ArgumentParser(description="AXI in five minutes: replay, savings, live")
    p.add_argument("--savings", action="store_true"); p.add_argument("--live", action="store_true")
    p.add_argument("--provider", choices=["gemini", "openai", "anthropic"]); p.add_argument("--model"); p.add_argument("--live-steps", type=int, default=20)
    p.add_argument("--steps", type=int, default=400); p.add_argument("--first-prompt", type=float, default=849); p.add_argument("--turn-tokens", type=float, default=495)
    p.add_argument("--axi-prompt", type=float, default=1177); p.add_argument("--chat-out", type=float, default=34); p.add_argument("--axi-out", type=float, default=145)
    p.add_argument("--price-in", type=float, default=0.75); p.add_argument("--price-cached", type=float, default=0.075); p.add_argument("--price-out", type=float, default=3.75)
    p.add_argument("--cached-share", type=float, default=0.97)
    a = p.parse_args(argv)
    if a.savings: savings(a); return 0
    if a.live:
        if not (a.provider and a.model): print("--live needs --provider (gemini, openai or anthropic) and --model <model id>; the key is read from GEMINI_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY and is never printed or written"); return 2
        key = os.environ.get({"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[a.provider])
        if not key: print(f"set the key first, for example: export {a.provider.upper()}_API_KEY=..."); return 2
        if a.provider == "gemini":
            from google import genai
            chat = gemini_chat(genai.Client(api_key=key), a.model, max_output_tokens=2048)
        elif a.provider == "openai":
            import openai
            chat = openai_chat(openai.OpenAI(api_key=key), a.model)
        else:
            import anthropic
            chat = anthropic_chat(anthropic.Anthropic(api_key=key), a.model)
        live(AxiState(retrying(chat), about=EVENTS_ABOUT), a.live_steps); return 0
    ok = replay()
    if ok: print(TIP, file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
