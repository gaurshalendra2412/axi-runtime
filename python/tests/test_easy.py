"""Checks the one-file loop python/axi/easy.py with scripted models, stand-in clients, a stand-in server and the SAVED real replies of Test 23. No key, no network, no GPU.
  1. add, set and delete through the loop; values are cleaned (case, digits as text) when a rule is given and kept as written when none is;
  2. all or nothing: a reply that names an item that is not there is refused, asked again with the reason, and a reply that is still wrong changes nothing;
  3. the prompt does not grow: after 300 steps with a long message the prompt holds one message and the list, not the 300 before it;
  4. a question never changes the list, and `unknown` and `ambiguous` pass through as answers;
  5. refs: a pointer to an item that is not there is refused; deleting an item clears the pointers to it in the same commit;
  6. the list can be kept in a file and picked up again;
  7. the four adapters call their clients with the public call shapes and report the prompt tokens; `http_chat` posts to {base}/chat/completions of a stand-in server;
  8. THE SAVED RUN: the 400 real replies of Gemini 3.8 Flash saved by Test 23 (arm A), pushed through this file's loop, give the true list at every step: with the rules of the page, and with NO rules at all
     (the structural check only, values kept as the model wrote them, compared after cleaning).
What it does NOT show: anything about a live model or a live service behind the adapters."""
import json, os, sys, threading, types, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from axi.easy import AxiState, anthropic_chat, gemini_chat, http_chat, openai_chat, parse_reply


def scripted(replies):
    it = iter(replies); seen = []
    def chat(messages): seen.append(messages); return next(it)
    chat.seen = seen
    return chat


def ops(*o): return json.dumps({"ops": list(o)})


def test_basic_flow_and_values():
    h = AxiState(scripted([ops({"op": "add", "name": "Amber Gallery", "fields": {"owner": "priya", "day": "FRIDAY", "amount": "450"}}),
                           ops({"op": "set", "name": "Amber Gallery", "field": "day", "value": "saturday"}),
                           ops({"op": "delete", "name": "Amber Gallery"})]),
                 fields={"owner": ["Priya", "Marcus"], "day": ["Friday", "Saturday"], "amount": range(100, 1000)})
    r = h.step("a"); assert r.accepted and r.changed and h.state == {"Amber Gallery": {"owner": "Priya", "day": "Friday", "amount": 450}}
    r = h.step("b"); assert h.state["Amber Gallery"]["day"] == "Saturday"
    r = h.step("c"); assert h.state == {} and h.state_text() == "(the list is empty)"


def test_no_rules_keeps_values_as_written():
    h = AxiState(scripted([ops({"op": "add", "name": "T-1", "fields": {"priority": "high", "points": 3, "blocked": False}})]))
    assert h.step("x").accepted and h.state["T-1"] == {"priority": "high", "points": 3, "blocked": False}
    assert "any facts" in h.system or "whatever facts" in h.system


def test_all_or_nothing_and_reask():
    bad = ops({"op": "add", "name": "A", "fields": {}}, {"op": "set", "name": "Ghost", "field": "x", "value": 1})   # the second op names an item that is not there
    good = ops({"op": "add", "name": "A", "fields": {"x": 1}})
    chat = scripted([bad, good]); h = AxiState(chat)
    r = h.step("add A"); assert r.accepted and r.calls == 2 and h.state == {"A": {"x": 1}}
    assert "refused" in chat.seen[1][-1]["content"] and "Ghost" in chat.seen[1][-1]["content"]              # the model is told why
    h2 = AxiState(scripted([bad, bad, bad]), max_reasks=2); r = h2.step("add A")
    assert not r.accepted and not r.changed and h2.state == {} and r.calls == 3 and "Ghost" in r.reason       # nothing of the first op stayed
    h3 = AxiState(scripted(["not json", "[]", ops({"op": "frobnicate", "name": "A"})]), max_reasks=2)
    r = h3.step("x"); assert not r.accepted and h3.state == {}


def test_add_twice_and_fact_rules():
    h = AxiState(scripted([ops({"op": "add", "name": "A", "fields": {"day": "Friday"}}), ops({"op": "add", "name": "A", "fields": {}}), ops({"op": "set", "name": "A", "field": "day", "value": "Funday"})]),
                 fields={"day": ["Friday", "Saturday"]}, max_reasks=0)
    assert h.step("1").accepted
    r = h.step("2"); assert not r.accepted and "already on the list" in r.reason
    r = h.step("3"); assert not r.accepted and "day=" in r.reason and h.state["A"]["day"] == "Friday"
    h2 = AxiState(scripted([ops({"op": "add", "name": "B", "fields": {"colour": "red"}})] * 3), fields={"day": ["Friday"]}); r = h2.step("x"); assert not r.accepted and "colour" in r.reason


def test_prompt_does_not_grow():
    long_text = "Office chatter about Tuesday and 450 and Priya. " * 40
    reps = []
    for i in range(300): reps.append(ops({"op": "set", "name": "A", "field": "n", "value": i}))
    chat = scripted([ops({"op": "add", "name": "A", "fields": {"n": 0}})] + reps); h = AxiState(chat)
    h.step("start " + long_text)
    for i in range(300): h.step(f"change {i}. " + long_text)
    first, last = chat.seen[1], chat.seen[-1]
    assert len(first) == len(last) == 2 and [m["role"] for m in last] == ["system", "user"]
    assert abs(sum(len(m["content"]) for m in last) - sum(len(m["content"]) for m in first)) < 40       # same size at step 300 as at step 2 (the list is the same size)
    assert "change 0." not in last[-1]["content"] and "start" not in last[-1]["content"]                   # earlier messages are not in the prompt


def test_around_text_is_shown_but_not_kept():
    chat = scripted([ops({"op": "add", "name": "A", "fields": {}}), ops({"op": "add", "name": "B", "fields": {}})]); h = AxiState(chat)
    h.step("add A", around="Meeting at noon, 450 on Tuesday, Priya says hi."); h.step("add B")
    assert "Meeting at noon" in chat.seen[0][-1]["content"] and chat.seen[0][-1]["content"].rstrip().endswith("Message: add A")
    assert "Meeting at noon" not in chat.seen[1][-1]["content"]


def test_standalone_file_needs_nothing_else():
    import subprocess, tempfile, shutil
    d = tempfile.mkdtemp(); shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "axi", "easy.py"), os.path.join(d, "easy.py"))
    code = "import sys; sys.path[:] = [sys.argv[1]] + [p for p in sys.path if 'axi-runtime' not in p]; import easy; assert 'torch' not in sys.modules; print('standalone ok')"
    out = subprocess.run([sys.executable, "-I", "-c", code, d], capture_output=True, text=True, cwd=d)
    assert out.returncode == 0 and "standalone ok" in out.stdout, out.stderr


def test_questions_do_not_change_the_list():
    h = AxiState(scripted([ops({"op": "add", "name": "A", "fields": {"owner": "Priya"}}), json.dumps({"answer": "Priya"}), json.dumps({"answer": "unknown"}), json.dumps({"answer": "ambiguous"}), json.dumps({"answer": 450.0})]))
    h.step("add"); before = h.state
    assert h.ask("owner of A?").answer == "Priya" and h.ask("day of A?").answer == "unknown" and h.ask("who has two?").answer == "ambiguous" and h.ask("n?").answer == "450"
    assert h.state == before
    h2 = AxiState(scripted([ops(), json.dumps({"answer": "x"})] ), max_reasks=1); r = h2.ask("q"); assert r.accepted and r.answer == "x" and r.calls == 2   # a Question reply of the wrong shape is asked again


def test_refs_dangling_and_repair():
    h = AxiState(scripted([ops({"op": "add", "name": "API", "fields": {"owner": "Dev"}}),
                           ops({"op": "add", "name": "Web", "fields": {"depends_on": "API"}}),
                           ops({"op": "add", "name": "Mobile", "fields": {"depends_on": "Ghost"}}), ops({"op": "add", "name": "Mobile", "fields": {"depends_on": "Ghost"}}), ops({"op": "add", "name": "Mobile", "fields": {"depends_on": "Ghost"}}),
                           ops({"op": "delete", "name": "API"})]), refs=("depends_on",))
    h.step("a"); h.step("b"); assert h.state["Web"] == {"depends_on": "API"}
    r = h.step("c"); assert not r.accepted and "names an item that is not on the list" in r.reason and "Mobile" not in h.state
    r = h.step("d"); assert r.accepted and r.repaired == [dict(item="Web", field="depends_on", was="API")] and h.state == {"Web": {}}      # the pointer went with the item, in one commit
    h2 = AxiState(scripted([]), state={"A": {"depends_on": "B"}, "B": {}}, refs=("depends_on",)); assert h2.state["A"]["depends_on"] == "B"        # starting lists may point forward
    try: AxiState(scripted([]), state={"A": {"depends_on": "Z"}}, refs=("depends_on",)); raise AssertionError("a starting list that dangles must be refused")
    except ValueError: pass


def test_keep_and_reload(tmp_path=None):
    import tempfile
    d = tmp_path or tempfile.mkdtemp(); p = os.path.join(str(d), "list.json")
    h = AxiState(scripted([ops({"op": "add", "name": "A", "fields": {"x": 1}}), ops({"op": "add", "name": "B", "fields": {"x": 2}})])); h.step("1"); h.step("2"); h.save(p)
    g = AxiState.load(p, scripted([])); assert g.state == h.state and list(g.state) == ["A", "B"] and g.state_text() == h.state_text()   # same list, same order, so the same prompt


def test_adapters_and_usage():
    class C:                                                         # OpenAI-shaped
        def __init__(s): s.calls = []; s.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=s.create))
        def create(s, **kw):
            s.calls.append(kw); return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=ops({"op": "add", "name": "A", "fields": {}})))], usage=types.SimpleNamespace(prompt_tokens=321, completion_tokens=9))
    c = C(); h = AxiState(openai_chat(c, "m", max_tokens=50)); h.step("x")
    assert c.calls[0]["model"] == "m" and c.calls[0]["max_tokens"] == 50 and [m["role"] for m in c.calls[0]["messages"]] == ["system", "user"]
    assert h.usage()["prompt_tokens"] == 321 and h.usage()["calls"] == 1

    class A:                                                         # Anthropic-shaped
        def __init__(s): s.calls = []; s.messages = types.SimpleNamespace(create=s.create)
        def create(s, **kw):
            s.calls.append(kw); return types.SimpleNamespace(content=[types.SimpleNamespace(text=ops({"op": "add", "name": "A", "fields": {}}))], usage=types.SimpleNamespace(input_tokens=210, output_tokens=7))
    a = A(); h = AxiState(anthropic_chat(a, "m")); h.step("x")
    assert a.calls[0]["system"] and all(m["role"] != "system" for m in a.calls[0]["messages"]) and h.usage()["prompt_tokens"] == 210

    class G:                                                         # google-genai-shaped (the `types` module is stood in for)
        def __init__(s): s.calls = []; s.models = types.SimpleNamespace(generate_content=s.gen)
        def gen(s, **kw):
            s.calls.append(kw); return types.SimpleNamespace(text=ops({"op": "add", "name": "A", "fields": {}}), usage_metadata=types.SimpleNamespace(prompt_token_count=150, candidates_token_count=8))
    fake_genai = types.ModuleType("google.genai"); fake_genai.types = types.SimpleNamespace(GenerateContentConfig=lambda **k: k)
    fake_google = types.ModuleType("google"); fake_google.genai = fake_genai
    saved = {k: sys.modules.get(k) for k in ("google", "google.genai")}; sys.modules["google"], sys.modules["google.genai"] = fake_google, fake_genai
    try:
        g = G(); h = AxiState(gemini_chat(g, "gemini-x", max_output_tokens=99)); h.step("x")
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    assert g.calls[0]["config"]["system_instruction"] and g.calls[0]["config"]["max_output_tokens"] == 99 and h.usage()["prompt_tokens"] == 150

    seen = []
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); seen.append((self.path, body, self.headers.get("Authorization")))
            out = json.dumps({"choices": [{"message": {"content": ops({"op": "add", "name": "A", "fields": {}})}}], "usage": {"prompt_tokens": 77, "completion_tokens": 5}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        h = AxiState(http_chat(f"http://127.0.0.1:{srv.server_address[1]}/v1", "m", api_key="k", max_tokens=64)); h.step("x")
    finally: srv.shutdown()
    assert seen[0][0] == "/v1/chat/completions" and seen[0][1]["temperature"] == 0 and seen[0][1]["max_tokens"] == 64 and seen[0][2] == "Bearer k" and h.usage()["prompt_tokens"] == 77
    h = AxiState(scripted([ops({"op": "add", "name": "A", "fields": {}})])); h.step("x"); u = h.usage(); assert u["prompt_tokens"] is None and u["prompt_chars_over_4"] > 0   # no tokens reported -> the rough estimate


# ---------------------------------------------------------------- 8. the saved run of Test 23, through this file's loop
SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "results", "axi_gemini_fuzzy_seed20261122_default.json")


def saved_run(rules: bool):
    from axi.experiments import gemini_fuzzy as F
    d = json.load(open(SAVED)); rows = d["A"]["rows"]; stream = F.make_stream(F.SEED)
    rule = dict(owner=F.OWNERS, day=F.DAYS, status=F.STATUSES, amount=range(100, 1000)) if rules else None
    cur = {"i": 0}
    h = AxiState(lambda msgs: rows[cur["i"]]["text"], fields=rule, names=F.NAMES if rules else None, max_reasks=0)
    held_ok = answers_ok = n_q = 0
    def clean(s): return {n: {f: (int(v) if f == "amount" and str(v).strip().isdigit() else (str(v).strip().lower() if isinstance(v, str) else v)) for f, v in facts.items()} for n, facts in s.items()}
    for i, rec in enumerate(rows):
        st, ob = stream.next(); cur["i"] = i
        assert st["kind"] == rec["kind"]
        if st["kind"] == "query":
            n_q += 1; r = h.ask(st["message"]); answers_ok += int(F.norm_answer(r.answer) == F.norm_answer(st["answer"]))
        else:
            r = h.step(st["message"])
        held_ok += int(clean(h.state) == clean(stream.live))
    return len(rows), held_ok, n_q, answers_ok


def test_saved_run_with_the_page_rules():
    n, ok, nq, aq = saved_run(True)
    assert (n, ok) == (400, 400) and aq == nq             # the held list is the true list at every one of the 400 steps; every answer is the right one


def test_saved_run_with_no_rules_at_all():
    n, ok, nq, aq = saved_run(False)
    assert (n, ok) == (400, 400) and aq == nq             # the structural check alone, values as the model wrote them: the same 400 of 400


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("ok", name)
