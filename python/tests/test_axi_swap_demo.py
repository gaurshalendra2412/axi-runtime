"""Checks python/axi/swap_demo.py (`python3 axi_swap_demo.py --models ...`): several models take the steps of one job in turn over one held list; a failed call is handed to the next model and
leaves the list unchanged; the list is the true list at every step. The models here are stand-ins that answer with the right reply of the stream (no key, no network, no model); the live run
is in docs/MODEL_SWAP_TEST.md."""
import contextlib, io, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import axi.swap_demo as S


def standins(fail_at=(), fail_label="B", all_fail=False):
    cur = {"st": None}
    def good(messages): return cur["st"]["ideal"]
    def flaky(messages):
        if all_fail or cur["st"]["t"] in fail_at: raise RuntimeError("504 DEADLINE_EXCEEDED")
        return cur["st"]["ideal"]
    chats = {"A": good, "B": flaky if fail_label == "B" else good, "C": good}
    if all_fail: chats = {k: flaky for k in chats}
    return chats, (lambda st: cur.update(st=st))


def run(chats, hook, steps):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): s = S.run_swap(chats, steps, before_step=hook, out=print)
    return s, b.getvalue()


def test_models_take_turns_and_the_list_stays_exact():
    chats, hook = standins(); s, out = run(chats, hook, 30)
    assert s["steps"] == 30 and s["exact"] == 30 and s["failovers"] == 0
    assert s["swaps"] == 29 and set(s["used"].values()) == {10}                       # the model changed at every step, each took a third of the steps
    assert s["questions"] > 0 and s["answers_right"] == s["questions"]
    assert "30 of 30 steps" in out


def test_a_failed_call_goes_to_the_next_model_and_costs_nothing():
    chats, hook = standins(fail_at=(2, 5, 8)); s, out = run(chats, hook, 12)
    assert s["steps"] == 12 and s["exact"] == 12 and s["failovers"] == 3                # steps 2, 5 and 8 were B's; another model took them
    assert out.count("took over from B") == 3
    assert [r["used"] for r in s["rows"] if r["t"] in (2, 5, 8)] == ["A", "A", "A"]


def test_when_every_model_fails_the_list_is_unchanged_and_the_run_stops():
    chats, hook = standins(all_fail=True); s, out = run(chats, hook, 5)
    assert s["steps"] == 0 and s["rows"][0]["used"] is None and "every model failed this step" in out and "held list is unchanged" in out


def test_the_command_checks_its_arguments_without_a_network():
    saved = {k: os.environ.pop(k, None) for k in S.KEYS.values()}
    try:
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            assert S.main(["--models", "gemini:x,foo:y"]) == 2 and "provider:model" in b.getvalue()
            assert S.main(["--models", "gemini:x,gemini:y"]) == 2 and "set the key first" in b.getvalue()
    finally:
        for k, v in saved.items():
            if v is not None: os.environ[k] = v


def test_the_saved_run_and_the_page_agree():
    import hashlib, json
    root = os.path.join(HERE, "..", ".."); d = json.load(open(os.path.join(root, "docs", "results", "axi_model_swap_20261211.json"))); R = d["rows"]
    txt = "\n".join("|".join(str(v) for v in [r["t"], r["planned"], r["used"], r["kind"], r["calls"], r["accepted"], int(r["held_exact"]), r["prompt_tokens"], r["seconds"], ",".join(r["handed_on_from"]), r["answer"] or "", r["expected"] or ""]) for r in R)
    assert hashlib.sha256(txt.encode()).hexdigest() == d["compact_rows_sha256"]          # the file is the run's own log, rebuilt line for line
    assert len(R) == 60 and all(r["held_exact"] and r["accepted"] for r in R)
    assert sum(1 for a, b in zip(R, R[1:]) if a["used"] != b["used"]) == 59
    assert [(r["t"], r["planned"], r["used"]) for r in R if r["handed_on_from"]] == [(27, "gemma-4-31b-it", "gemini-3.1-flash-lite"), (39, "gemma-4-31b-it", "gemini-3.1-flash-lite")]
    assert [(r["t"], r["calls"]) for r in R if r["calls"] > 1] == [(14, 2)]
    q = [r for r in R if r["kind"] == "query"]; assert [r["t"] for r in q] == [20, 30, 40, 50, 60] and all(r["answer"] == r["expected"] for r in q)
    tok = [r["prompt_tokens"] for r in R]; assert sum(tok) == 30643 and round(sum(tok) / 60) == 511 and min(tok) == 387 and max(tok) == 988
    page = open(os.path.join(root, "docs", "MODEL_SWAP_TEST.md")).read()
    for must in ("60 of 60", "5 of 5", "30,643", "511 a step", "steps 27 and 39", "(step 14)", "all 59 hand-overs"): assert must in page
    by = {m: sum(1 for r in R if r["used"] == m) for m in d["models"]}; assert by == {"gemini-3.1-flash-lite": 17, "gemini-3.5-flash-lite": 15, "gemma-4-31b-it": 13, "gemini-3.5-flash": 15}


def test_gemma_gets_one_user_text_and_the_token_counts_are_kept():
    import types
    class G:
        def __init__(s): s.calls = []; s.models = types.SimpleNamespace(generate_content=s.gen)
        def gen(s, **kw):
            s.calls.append(kw); return types.SimpleNamespace(text='{"ops": []}', usage_metadata=types.SimpleNamespace(prompt_token_count=123, candidates_token_count=4))
    fake_genai = types.ModuleType("google.genai"); fake_genai.types = types.SimpleNamespace(GenerateContentConfig=lambda **k: k)
    fake_google = types.ModuleType("google"); fake_google.genai = fake_genai
    saved = {k: sys.modules.get(k) for k in ("google", "google.genai")}; sys.modules["google"], sys.modules["google.genai"] = fake_google, fake_genai
    try:
        g = G(); chat = S.gemini_plain_chat(g, "gemma-x", max_output_tokens=77); out = chat([{"role": "system", "content": "RULES"}, {"role": "user", "content": "MESSAGE"}])
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    assert out == '{"ops": []}' and g.calls[0]["contents"] == "RULES\n\nMESSAGE" and "system_instruction" not in g.calls[0]["config"] and g.calls[0]["config"]["max_output_tokens"] == 77
    assert chat.last_usage() == {"prompt_tokens": 123, "completion_tokens": 4}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("ok", name)
