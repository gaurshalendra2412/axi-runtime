"""AXI in five minutes: ONE file, standard library only. Copy it next to your code, or `from axi.easy import AxiState`.

AXI is a layer on the host side, for the company that runs the model. The architecture is Rajnish Choubey's: the host holds the exact state, the model
proposes ONE change per step in a small strict format, a deterministic check admits or refuses it, and every prompt is rebuilt short from the held state.
The model is unchanged. This file is that loop for any state that is a list of named items with facts (a schedule, an inventory, tickets, orders, a config,
a plan). It is the loop of Test 23 (docs/GEMINI_FUZZY_TEST.md: 400 turns of plain sentences with chatter, the held list exact on 400 of 400 steps) written
so that your own code can call it.

    from axi.easy import AxiState, openai_chat            # or anthropic_chat, gemini_chat, http_chat (vLLM, SGLang, Ollama)
    desk = AxiState(openai_chat(client, "gpt-4o-mini"), about="the bookings of a small events desk")
    desk.step("Amber Gallery is Priya's, Friday, confirmed.")        # one message in plain words -> the held list changes (or does not, and says why)
    desk.step("Actually move that to Saturday.")                      # the model sees the exact list, so "that" is resolved against it
    desk.ask("Who owns Amber Gallery?")                               # a question never changes the list
    print(desk.state_text()); print(desk.usage())                     # the exact list; prompt tokens used so far

What you get: the prompt is the system text, the exact list and ONE message, at every step, so it does not grow with the number of steps; a reply that does not
parse, names an item that is not there, adds one that already is, or breaks a rule you wrote is refused and changes nothing (all or nothing, up to `max_reasks`
re-asks first). You need no rules to start: with no `fields` the check is the structural one (the item must be there to change or delete it and must not be there
to add it). Rules are optional and are written as values: `fields={"day": ["Monday", "Tuesday"], "amount": range(0, 1000), "status": str}`.

Optional: `refs=("depends_on",)` declares a field that names another item. A change may not point it at an item that is not there, and deleting an item clears
the fields that pointed at it in the same commit (the repair the repository uses for a deleted service's connections).

What this file does not do: it holds a list of items. Other shapes of state (a graph with typed edges, a table with formulas) are in the repository's other
modules and in docs/STATE_KINDS_TEST.md. The adapters follow the public call shapes of the OpenAI, Anthropic and Google clients and are exercised in
tests/test_easy.py with stand-in clients; `http_chat` is exercised against a stand-in server.
"""
import hashlib
import json
import os
import threading
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

Chat = Callable[[List[dict]], str]            # messages -> the model's reply text


class SavedStateError(ValueError):
    """A saved list was refused: its checksum line does not match, or the file does not hold a list."""


# ---------------------------------------------------------------- values: what a fact may be
def _is_num(v): return isinstance(v, (int, float)) and not isinstance(v, bool)


def _field_rule(spec) -> Tuple[Callable[[Any], Any], str]:
    """A field's rule -> (check, plain words). check(value) returns the canonical value or None when it is not allowed."""
    if spec is None:
        def any_value(v):
            if isinstance(v, str): v = v.strip(); return v or None
            return v if isinstance(v, (int, float, bool)) else None
        return any_value, "any value"
    if isinstance(spec, range):
        if len(spec) == 0: raise ValueError("an empty range allows nothing")
        def in_range(v):
            if isinstance(v, bool): return None
            if isinstance(v, float) and v.is_integer(): v = int(v)
            if isinstance(v, str) and v.strip().lstrip("-").isdigit(): v = int(v.strip())
            return v if isinstance(v, int) and v in spec else None
        return in_range, f"a whole number from {spec[0]} to {spec[-1]}"
    if isinstance(spec, (list, tuple, set, frozenset)):
        vals = list(spec)
        if not vals: raise ValueError("an empty list of allowed values allows nothing")
        smap = {x.strip().lower(): x for x in vals if isinstance(x, str)}
        def in_list(v):
            if isinstance(v, bool): return v if any(x is v for x in vals) else None
            if isinstance(v, str):
                s = v.strip()
                if s.lower() in smap: return smap[s.lower()]
                if s.lstrip("-").isdigit() and int(s) in [x for x in vals if _is_num(x)]: return int(s)
                return None
            if isinstance(v, float) and v.is_integer() and int(v) in vals: v = int(v)
            return v if _is_num(v) and v in vals else None
        return in_list, ("one of: " + ", ".join(str(x) for x in vals)) if len(vals) <= 12 else f"one of {len(vals)} allowed values"
    if spec is int:
        def an_int(v):
            if isinstance(v, bool): return None
            if isinstance(v, float) and v.is_integer(): v = int(v)
            if isinstance(v, str) and v.strip().lstrip("-").isdigit(): v = int(v.strip())
            return v if isinstance(v, int) else None
        return an_int, "a whole number"
    if spec is float:
        def a_num(v):
            if isinstance(v, str):
                try: v = float(v.strip())
                except ValueError: return None
            return v if _is_num(v) else None
        return a_num, "a number"
    if spec is str:
        return (lambda v: (v.strip() or None) if isinstance(v, str) else None), "text"
    if spec is bool:
        return (lambda v: v if isinstance(v, bool) else None), "true or false"
    if callable(spec):
        return spec, (getattr(spec, "__doc__", None) or "a valid value").strip().split("\n")[0]
    raise ValueError(f"a field rule is a list of allowed values, a range, int, float, str, bool or a function; got {spec!r}")


# ---------------------------------------------------------------- the reply: one strict JSON object
def parse_reply(text: str) -> Optional[dict]:
    """One JSON object (a code fence around it is removed). {'ops': [...]} or {'answer': ...}; anything else is None."""
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.split("\n")[1:]
        if lines and lines[-1].strip().startswith("```"): lines = lines[:-1]
        s = "\n".join(lines).strip()
    try: obj = json.loads(s)
    except (ValueError, TypeError): return None
    if not isinstance(obj, dict): return None
    if isinstance(obj.get("ops"), list) and all(isinstance(o, dict) for o in obj["ops"]): return dict(ops=obj["ops"])
    a = obj.get("answer")
    if isinstance(a, (str, int, float)) and not isinstance(a, bool):
        if isinstance(a, float) and a.is_integer(): a = int(a)
        return dict(answer=str(a).strip())
    return None


@dataclass
class Step:
    accepted: bool                    # the reply passed the check (a message with no change at all is accepted too)
    changed: bool                     # the held list is different after this step
    kind: str                         # "message" or "question"
    answer: Optional[str]             # a question's answer
    ops: list                         # the operations that were applied, with canonical values
    repaired: list                    # fields cleared because the item they named was deleted (only with refs)
    reason: str                       # why nothing was applied, when nothing was
    reply: str                        # the model's last raw reply
    calls: int                        # model calls this step used (1 + re-asks)
    state: Dict[str, dict] = field(default_factory=dict)   # the held list AFTER this step (a copy)


class AxiState:
    """Holds the list. Every step is a fresh, short prompt: the system text, the exact list, ONE message. Nothing is kept in a chat."""

    def __init__(self, chat: Chat, state: Optional[Dict[str, dict]] = None, about: str = "a list of items", fields: Optional[Dict[str, Any]] = None,
                 refs: Tuple[str, ...] = (), names=None, max_reasks: int = 2, system: Optional[str] = None):
        self.chat, self.about, self.refs, self.max_reasks = chat, about, tuple(refs), max_reasks
        self.names = None if names is None else set(names)
        self.rules: Optional[Dict[str, Tuple[Callable, str]]] = None          # None: any fact name and any short value (the structural check only)
        self.ref_rule = (lambda v: (v.strip() or None) if isinstance(v, str) else None, "the exact name of another item")
        if fields is not None:
            self.rules = {f: _field_rule(s) for f, s in fields.items()}
            for r in self.refs: self.rules[r] = self.ref_rule
        self._state: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self.steps = self.calls = self.prompt_chars = 0; self.prompt_tokens = 0; self.tokens_known = True
        self.system = system or self._system_text()
        if state:
            held: Dict[str, dict] = {}
            for n, facts in state.items():                                   # the starting list passes the same value rules; references may point forward
                if not isinstance(n, str) or not n.strip(): raise ValueError(f"the starting list has a bad item name {n!r}")
                held[n.strip()] = {}
                for f, v in dict(facts or {}).items():
                    nv, why = self._fact(f, v)
                    if why: raise ValueError(f"the starting list breaks the check at '{n}': {why}")
                    held[n.strip()][f.strip()] = nv
            for n, facts in held.items():
                for r in self.refs:
                    if r in facts and facts[r] not in held: raise ValueError(f"the starting list breaks the check at '{n}': {r}='{facts[r]}' names an item that is not on the list")
            self._state = held

    # ---------------------------------------------------------------- what the model is told
    def _system_text(self) -> str:
        facts = ""
        if self.rules is not None and self.rules:
            facts = ": " + "; ".join(f"{f} ({d})" for f, (_, d) in self.rules.items())
        elif self.rules is None:
            facts = " (whatever facts the messages give, each one a short value" + "".join(f"; {r} is the exact name of another item" for r in self.refs) + ")"
        return (f"You keep {self.about}, as a list of items. Each item has a name and facts{facts}. Facts arrive one message at a time, in ordinary sentences, and may have unrelated "
                "chatter around them. Only the line that starts with 'Message:' or 'Question:' matters; the chatter never changes the list, even when it mentions values that look like facts.\n"
                "Reply with ONE JSON object and nothing else.\n"
                "For a Message reply {\"ops\": [...]} where each op is one of: {\"op\": \"add\", \"name\": \"<item>\", \"fields\": {\"<fact>\": <value>}} (only the facts given), "
                "{\"op\": \"set\", \"name\": \"<item>\", \"field\": \"<fact>\", \"value\": <value>}, {\"op\": \"delete\", \"name\": \"<item>\"}. Use the item names exactly as written. "
                "A correction replaces the earlier value. A loose reference ('the last one we added', 'the one Priya is handling', 'the same day as <item>') must be turned into the item's name.\n"
                "For a Question reply {\"answer\": \"<value>\"} with the value only. The question never changes the list. If the fact was never given, answer unknown. "
                "If more than one item fits the description, answer ambiguous.\n"
                "The current list is shown before every message and is exact.")

    @property
    def state(self) -> Dict[str, dict]: return {n: dict(v) for n, v in self._state.items()}

    def state_text(self) -> str:
        if not self._state: return "(the list is empty)"
        return "\n".join((f"{n} | " + " | ".join(f"{f}={v}" for f, v in facts.items())) if facts else f"{n} |" for n, facts in self._state.items())

    def messages(self, text: str, label: str = "Message", around: str = "") -> List[dict]:
        around = f"{around.strip()}\n\n" if around and around.strip() else ""          # unrelated text that came with the message (chatter, a pasted thread): shown, never kept
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": f"Current list (exact, kept by the host):\n{self.state_text()}\n\n{around}{label}: {text}"}]

    # ---------------------------------------------------------------- the check (deterministic, before any reply touches the list)
    def _fact(self, f, v) -> Tuple[Any, str]:
        if not isinstance(f, str) or not f.strip() or len(f) > 64: return None, f"'{f}' is not a fact name"
        f = f.strip()
        if f in self.refs: rule = self.ref_rule
        elif self.rules is not None:
            if f not in self.rules: return None, f"{f} is not one of the facts ({', '.join(self.rules) or 'none'})"
            rule = self.rules[f]
        else: rule = (_field_rule(None)[0], "")
        nv = rule[0](v)
        if nv is None: return None, f"{f}={v!r} is not allowed" + (f" (it must be {rule[1]})" if rule[1] else "")
        return nv, ""

    def _check(self, state: Dict[str, dict], ops: list) -> Tuple[bool, str, list, list]:
        """-> (ok, why not, ops with canonical values, repairs). All or nothing."""
        cur = {n: dict(v) for n, v in state.items()}; out: list = []; repaired: list = []

        def need_item(i, name):
            if not isinstance(name, str) or name.strip() not in cur: return f"op {i + 1}: '{name}' is not on the list"
            return ""

        def ref_ok(i, f, nv):
            if f in self.refs and nv not in cur: return f"op {i + 1}: {f}='{nv}' names an item that is not on the list"
            return ""

        for i, o in enumerate(ops):
            kind, name = o.get("op"), o.get("name")
            if kind == "add":
                if not isinstance(name, str) or not name.strip() or len(name) > 200 or "\n" in name: return False, f"op {i + 1}: '{name}' is not an item name", [], []
                name = name.strip()
                if self.names is not None and name not in self.names: return False, f"op {i + 1}: '{name}' is not an allowed item name", [], []
                if name in cur: return False, f"op {i + 1}: '{name}' is already on the list", [], []
                fl = o.get("fields", {})
                if not isinstance(fl, dict): return False, f"op {i + 1}: fields must be an object", [], []
                clean = {}
                for f, v in fl.items():
                    nv, why = self._fact(f, v)
                    if why: return False, f"op {i + 1}: {why}", [], []
                    bad = ref_ok(i, f.strip(), nv)
                    if bad: return False, bad, [], []
                    clean[f.strip()] = nv
                cur[name] = clean; out.append(dict(op="add", name=name, fields=clean))
            elif kind == "set":
                bad = need_item(i, name)
                if bad: return False, bad, [], []
                name = name.strip(); nv, why = self._fact(o.get("field"), o.get("value"))
                if why: return False, f"op {i + 1}: {why}", [], []
                f = o["field"].strip(); bad = ref_ok(i, f, nv)
                if bad: return False, bad, [], []
                cur[name][f] = nv; out.append(dict(op="set", name=name, field=f, value=nv))
            elif kind == "delete":
                bad = need_item(i, name)
                if bad: return False, bad, [], []
                name = name.strip(); del cur[name]; out.append(dict(op="delete", name=name))
                for other, facts in cur.items():                                   # the repair: a deleted item takes the references to it with it
                    for r in self.refs:
                        if facts.get(r) == name:
                            del facts[r]; repaired.append(dict(item=other, field=r, was=name)); out.append(dict(op="unset", name=other, field=r))
            else: return False, f"op {i + 1}: unknown op {kind!r}", [], []
        return True, "", out, repaired

    @staticmethod
    def _apply(state: Dict[str, dict], norm_ops: list) -> Dict[str, dict]:
        g = {n: dict(v) for n, v in state.items()}
        for o in norm_ops:
            if o["op"] == "add": g[o["name"]] = dict(o["fields"])
            elif o["op"] == "set": g[o["name"]][o["field"]] = o["value"]
            elif o["op"] == "unset": g[o["name"]].pop(o["field"], None)
            else: del g[o["name"]]
        return g

    # ---------------------------------------------------------------- the steps
    def step(self, message: str, around: str = "") -> Step:
        """One message in plain words (`around`: any unrelated text that came with it). The held list changes only if the model's reply passes the check."""
        return self._run(message, "message", around)

    def ask(self, question: str, around: str = "") -> Step:
        """One question. It never changes the list; the answer is in `.answer` ('unknown' and 'ambiguous' are answers)."""
        return self._run(question, "question", around)

    def _run(self, text: str, kind: str, around: str = "") -> Step:
        with self._lock:
            msgs = self.messages(text, "Message" if kind == "message" else "Question", around); reason = reply = ""; asks = 0
            for _ in range(self.max_reasks + 1):
                reply = self.chat(msgs); asks += 1
                self.calls += 1; self.prompt_chars += sum(len(m["content"]) for m in msgs)
                u = getattr(self.chat, "last_usage", lambda: None)()
                if u and u.get("prompt_tokens"): self.prompt_tokens += int(u["prompt_tokens"])
                else: self.tokens_known = False
                p = parse_reply(reply)
                if p is None: reason = "the reply was not one JSON object of the allowed shape"
                elif kind == "question":
                    if "answer" in p: self.steps += 1; return Step(True, False, kind, p["answer"], [], [], "", reply, asks, self.state)
                    reason = "a Question needs {\"answer\": \"<value>\"}"
                elif "ops" not in p: reason = "a Message needs {\"ops\": [...]}"
                else:
                    ok, why, norm, rep = self._check(self._state, p["ops"])
                    if ok:
                        after = self._apply(self._state, norm); changed = after != self._state; self._state = after; self.steps += 1
                        return Step(True, changed, kind, None, norm, rep, "", reply, asks, self.state)
                    reason = why
                msgs = msgs + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": f"That reply was refused: {reason}. Reply again with ONE JSON object, as before."}]
            self.steps += 1
            return Step(False, False, kind, None, [], [], reason, reply, asks, self.state)

    # ---------------------------------------------------------------- what has been spent, and keeping the list
    def usage(self) -> dict:
        """Steps and model calls so far, and the prompt sent. `prompt_tokens` is the service's own count when the adapter reports it, otherwise None
        and `prompt_chars_over_4` is the usual rough estimate."""
        return dict(steps=self.steps, calls=self.calls, prompt_tokens=self.prompt_tokens if self.tokens_known and self.calls else None,
                    prompt_chars=self.prompt_chars, prompt_chars_over_4=self.prompt_chars // 4,
                    mean_prompt_per_call=((self.prompt_tokens if self.tokens_known else self.prompt_chars // 4) // self.calls) if self.calls else 0)

    def to_json(self) -> str: return json.dumps(self._state, ensure_ascii=False)

    def file_text(self) -> str:
        """What `save` writes: one line with the SHA-256 of the list (64 hex digits), then the list as JSON. A file that was changed or cut after it was written does not match its line."""
        body = self.to_json()
        return hashlib.sha256(body.encode("utf-8")).hexdigest() + "\n" + body

    def save(self, path: str) -> None:
        """Keep the list (a few kilobytes) so that a restart picks up where it was. Written whole, then moved into place."""
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f: f.write(self.file_text())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, chat: Chat, **kw) -> "AxiState":
        """Pick the list up again. A file whose checksum line does not match its list is refused with SavedStateError (nothing is guessed). A file written before the
        checksum existed (it starts with the JSON itself) loads as it always did; the next `save` gives it a checksum line."""
        with open(path, "rb") as f: raw = f.read()
        head, sep, body = raw.partition(b"\n")
        if sep and len(head) == 64 and all(c in b"0123456789abcdef" for c in head):
            if hashlib.sha256(body).hexdigest().encode("ascii") != head:
                raise SavedStateError(f"{path}: the list does not match its checksum line, so the file was changed or cut after it was written; it was not loaded")
            raw = body
        try: state = json.loads(raw.decode("utf-8"))
        except ValueError as e: raise SavedStateError(f"{path}: the file does not hold a saved list ({type(e).__name__})") from e
        if not isinstance(state, dict): raise SavedStateError(f"{path}: the file does not hold a saved list")
        return cls(chat, state, **kw)


# ---------------------------------------------------------------- adapters: the chat call of the client you already use
def _usage_holder():
    local = threading.local()
    return local, (lambda: getattr(local, "usage", None))


def openai_chat(client, model: str, **kw) -> Chat:
    """client = openai.OpenAI(...) (or any client with the same chat.completions.create, such as one pointed at vLLM or Ollama)."""
    local, last = _usage_holder()
    def chat(messages: List[dict]) -> str:
        r = client.chat.completions.create(model=model, messages=messages, **kw)
        u = getattr(r, "usage", None); local.usage = {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None)} if u else None
        return r.choices[0].message.content or ""
    chat.last_usage = last
    return chat


def anthropic_chat(client, model: str, max_tokens: int = 512, **kw) -> Chat:
    """client = anthropic.Anthropic(...). The system text goes in `system`, the rest in `messages`."""
    local, last = _usage_holder()
    def chat(messages: List[dict]) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        r = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=[m for m in messages if m["role"] != "system"], **kw)
        u = getattr(r, "usage", None); local.usage = {"prompt_tokens": getattr(u, "input_tokens", None), "completion_tokens": getattr(u, "output_tokens", None)} if u else None
        return "".join(getattr(b, "text", "") for b in r.content)
    chat.last_usage = last
    return chat


def gemini_chat(client, model: str, **config) -> Chat:
    """client = google.genai.Client(...). `config` goes into GenerateContentConfig (for example max_output_tokens=2048)."""
    from google.genai import types
    local, last = _usage_holder()
    def chat(messages: List[dict]) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        r = client.models.generate_content(model=model, contents=user, config=types.GenerateContentConfig(system_instruction=system, **config))
        um = getattr(r, "usage_metadata", None)
        local.usage = {"prompt_tokens": getattr(um, "prompt_token_count", None), "completion_tokens": getattr(um, "candidates_token_count", None)} if um else None
        try: return r.text or ""
        except Exception: return ""                                             # a blocked or empty reply has no text
    chat.last_usage = last
    return chat


def http_chat(base_url: str, model: str, api_key: str = "", timeout: float = 120.0, **body) -> Chat:
    """Any server with the OpenAI-compatible chat route (vLLM, SGLang, Ollama, LM Studio): POST {base_url}/chat/completions. Standard library only."""
    url = base_url.rstrip("/") + "/chat/completions"; local, last = _usage_holder()
    def chat(messages: List[dict]) -> str:
        req = urllib.request.Request(url, data=json.dumps(dict({"model": model, "messages": messages, "temperature": 0}, **body)).encode(),
                                     headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + api_key} if api_key else {})})
        with urllib.request.urlopen(req, timeout=timeout) as r: out = json.load(r)
        u = out.get("usage"); local.usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")} if u else None
        return out["choices"][0]["message"]["content"] or ""
    chat.last_usage = last
    return chat
