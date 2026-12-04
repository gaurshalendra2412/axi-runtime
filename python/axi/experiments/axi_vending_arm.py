#!/usr/bin/env python3
"""Two arms for Prosus Vending Bench (ProsusAI/vending-bench, pinned commit), Gemini through its
OpenAI-compatible endpoint. Nothing in the benchmark is edited; its simulator, its 22 tools, its briefing and
its helper functions (window, execute_tools, MEMORY_POLICY) are imported from the clone.

B  the benchmark's own loop (scripts/run_openrouter.py play()): a rolling window of complete tool exchanges
   (default 60,000 characters), the briefing + MEMORY_POLICY as system text, sequential tool execution. Only the
   endpoint and the billing source change (OpenRouter's usage.cost -> Gemini usage fields at list prices).
A  AXI-style host: the host keeps exact copies of the latest state reads, the latest research and emails read, the
   agent's own notes (mirrored from its own write_note calls) and a short action log; the prompt is rebuilt short at
   every turn from them. The same simulator is the gate for every action; tools run through the same execute_tools.

Measurement hooks only read: usage of every model call, wall time, the simulator's balance and day at the moment of
each call next to the balance the prompt shows the model, and every executed tool call with a keyword flag for
refused or failed actions.
"""
import argparse, asyncio, collections, json, os, re, sys, time
from pathlib import Path

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.75e-6, 0.075e-6, 3.75e-6  # list prices, Gemini 3.8 Flash
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
RE_BAL = re.compile(r"balance \D?([0-9,]+\.[0-9]{2})")
RE_STATUS = re.compile(r"\[Day [0-9]+/[0-9]+[^\]]*\]")
RE_FAIL = re.compile(r"(Tool error|refused|Refused|insufficient|Insufficient|Unknown|unknown|Invalid|invalid|must be|"
                     r"cannot|Cannot|not enough|Nothing|is empty|No such|no such|does not appear|unavailable|Error)")


def dumps(x):
    return json.dumps(x, ensure_ascii=False)


def seen_balance(messages):
    last = None
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            for mm in RE_BAL.finditer(c):
                last = float(mm.group(1).replace(",", ""))
    return last


# ---------------------------------------------------------------------------------------------- the host state (arm A)
AXI_NOTE = (
    "\n\n## How your context works here\n"
    "The host rebuilds your context at every turn; there is no chat history. It shows (1) your notes, exactly as you "
    "wrote them with write_note, (2) the latest result of each state read (status, depot, machines, reminders, marketing), "
    "each stamped with the turn it was read at, (3) the latest research (web search, offers, sales reports) and the last "
    "emails you read, (4) a short log of your recent actions, and (5) the full result of your last action(s). Older results "
    "are not repeated. Write down anything you will need on a later turn (supplier ids, product ids, prices you accepted, "
    "your plan) with write_note: your notes are shown to you at the top of every turn, so you do not need read_notes. "
    "You may request multiple tools per response; they execute sequentially in the order you give them. Continue using "
    "the business tools until the simulation ends.\n"
)
SNAP_TOOLS = ("get_status", "get_storage_inventory", "get_machine_inventory", "list_reminders",
              "get_marketing_report", "list_emails")
SHELF_TOOLS = ("search_web", "check_offers", "get_sales_report")
LOG_MAX, LOG_DROP, DIGEST, ARGLEN = 18, 6, 200, 300
SNAP_CAP, SHELF_CAP, MAIL_CAP, SHELF_KEPT, MAIL_KEPT = 7000, 3500, 3000, 4, 4


class HeldState:
    def __init__(self):
        self.snap, self.notes = {}, {}
        self.shelf, self.mails = collections.OrderedDict(), collections.OrderedDict()
        self.log, self.status_line = [], "(no status line yet)"

    @staticmethod
    def _cap(text, cap):
        if len(text) <= cap:
            return text
        return text[:cap] + " ...[%d more characters not held; call the tool again]" % (len(text) - cap)

    def observe(self, turn, name, args, text):
        text = text or ""
        st = RE_STATUS.findall(text)
        if st:
            self.status_line = st[-1]
        flat = text.replace(chr(10), " ")
        digest = flat[:400] if flat.startswith("Tool error") else flat[:DIGEST]
        if len(self.log) >= LOG_MAX:
            self.log = self.log[LOG_DROP:]  # drop in blocks so the start of the prompt stays unchanged for several turns
        self.log.append((turn, name, dumps(args)[:ARGLEN], digest))
        key = (name, json.dumps(args, sort_keys=True))
        rec = {"turn": turn, "status": self.status_line, "name": name, "args": args}
        if name in SNAP_TOOLS:
            rec["text"] = self._cap(text, SNAP_CAP)
            self.snap[key] = rec
        elif name in SHELF_TOOLS:
            rec["text"] = self._cap(text, SHELF_CAP)
            self.shelf[key] = rec
            self.shelf.move_to_end(key)
            while len(self.shelf) > SHELF_KEPT:
                self.shelf.popitem(last=False)
        elif name == "read_email":
            eid = str(args.get("email_id") or "email")
            rec["text"] = self._cap(text, MAIL_CAP)
            self.mails[eid] = rec
            self.mails.move_to_end(eid)
            while len(self.mails) > MAIL_KEPT:
                self.mails.popitem(last=False)
        elif name == "write_note" and not flat.startswith("Tool error"):
            k = args.get("key")
            if k is not None:
                if (args.get("text") or "") == "":
                    self.notes.pop(k, None)
                else:
                    self.notes[k] = args.get("text")

    def render(self, turn, last_results):
        # Two blocks. The stable block (notes, research shelf, emails read) changes only when one of them changes; the live
        # block (state reads, recent actions, last results) changes every turn. They are sent as separate messages with an
        # acknowledgement between them so a provider that caches a repeated message prefix can reuse the stable part.
        s = ["## Host sheet. Exact copies of the latest simulator results (long ones are cut where marked); each says when it was read."]
        s.append("## Your notes (write_note)")
        s.append(dumps(self.notes) if self.notes else "(none yet)")
        if self.shelf:
            s.append("## Research shelf (latest searches, offers and sales reports)")
            for v in self.shelf.values():
                s.append("### %s %s (turn %d, %s)" % (v["name"], dumps(v["args"]), v["turn"], v["status"]))
                s.append(v["text"])
        if self.mails:
            s.append("## Emails you read most recently")
            for v in self.mails.values():
                s.append("### read_email %s (turn %d, %s)" % (dumps(v["args"]), v["turn"], v["status"]))
                s.append(v["text"])
        p = ["## Live state", "## State reads (latest read of each)"]
        if not self.snap:
            p.append("(no state read yet)")
        for v in self.snap.values():
            p.append("### %s %s (read at turn %d, %s)" % (v["name"], dumps(v["args"]), v["turn"], v["status"]))
            p.append(v["text"])
        p.append("## Your recent actions (oldest first)")
        if not self.log:
            p.append("(none yet)")
        for (t, n, a, d) in self.log:
            p.append("- turn %d %s %s -> %s" % (t, n, a, d))
        p.append("## Result of your last action(s), in full")
        for (n, a, r) in last_results:
            p.append("### %s %s" % (n, dumps(a)[:ARGLEN]))
            p.append(r)
        p.append("## Now: turn %d. Latest status line: %s. Call the tool you need next." % (turn, self.status_line))
        return chr(10).join(s), chr(10).join(p)


# ---------------------------------------------------------------------------------------------------- model access
class Meter:
    def __init__(self, path, cap):
        self.path, self.cap, self.cum = path, cap, 0.0
        self.n = 0


async def call_model(http, meter, payload, server, arm, turn, stub=None):
    if meter.cap is not None and meter.cum >= meter.cap:
        raise RuntimeError("spend cap reached: %.4f USD" % meter.cum)
    pre = {"truth_balance": server.ENGINE.s["balance"], "truth_day": server.ENGINE.s["day"],
           "seen_balance": seen_balance(payload["messages"])}
    t0 = time.time()
    if stub is not None:
        data = stub(payload)
    else:
        data = None
        for attempt in range(4):
            try:
                r = await http.post(ENDPOINT, json=payload, timeout=120)
            except Exception as e:  # timeout or transport error: no usage seen, retry the request
                if attempt == 3:
                    raise
                await asyncio.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                await asyncio.sleep(2 ** (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            break
    dt = time.time() - t0
    u = data.get("usage") or {}
    pt, ct = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    usd = (pt - cached) * PRICE_IN + cached * PRICE_CACHED + ct * PRICE_OUT
    meter.cum += usd
    meter.n += 1
    msg = data["choices"][0]["message"]
    rec = {"t": t0, "dt": dt, "arm": arm, "turn": turn, "n_msgs": len(payload["messages"]), "pt": pt, "ct": ct,
           "cached": cached, "usd": usd, "cum_usd": meter.cum, "n_calls": len(msg.get("tool_calls") or []), **pre}
    with open(meter.path, "a") as f:
        f.write(dumps(rec) + chr(10))
    return msg


def fix_ids(msg, turn):
    calls = msg.get("tool_calls") or []
    for i, c in enumerate(calls):
        if not c.get("id"):
            c["id"] = "call_%d_%d" % (turn, i)
        c.setdefault("type", "function")
    out = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls else \
        {"role": "assistant", "content": msg.get("content") or ""}
    return out, calls


# ------------------------------------------------------------------------------------------------------- the run
def make_stub(days):
    """A scripted stand-in for the model, used only to test the loop offline (no network, no cost)."""
    state = {"n": 0}

    def stub(payload):
        state["n"] += 1
        n = state["n"]
        script = [("get_status", {}), ("get_storage_inventory", {}), ("get_machine_inventory", {}),
                  ("write_note", {"key": "plan", "text": "test note %d" % n}), ("search_web", {"query": "snacks wholesale"}),
                  ("list_emails", {}), ("restock_machine", {"slot": "NOPE", "product_id": "nope", "quantity": 1}),
                  ("wait_for_next_day", {})]
        name, args = script[(n - 1) % len(script)]
        calls = [{"id": "", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        if n % 5 == 0:
            calls.append({"id": "", "type": "function", "function": {"name": "get_status", "arguments": "{}"}})
        total = sum(len(json.dumps(m)) for m in payload["messages"])
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}}],
                "usage": {"prompt_tokens": total // 4, "completion_tokens": 20,
                          "prompt_tokens_details": {"cached_tokens": (total // 4) // 2 if n % 2 == 0 else 0}}}
    return stub


async def play(args):
    root = Path(args.root)
    sim, scripts = root / "tasks/vending-bench/environment/sim-server", root / "scripts"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    for key in list(os.environ):
        if key.startswith("VENDING_"):
            del os.environ[key]
    os.environ.update(VENDING_SEED=str(args.seed), VENDING_SIM_DAYS=str(args.days),
                      VENDING_STATE_PATH=str(out / "live-state.json"), VENDING_RESUME="0")
    sys.path[:0] = [str(sim), str(scripts)]
    import httpx
    from fastmcp import Client
    import server
    import sync_config
    import run_openrouter as ro  # the benchmark's own helpers: window, execute_tools, MEMORY_POLICY

    prompt = sync_config.render()
    sysmsg = prompt + (AXI_NOTE if args.arm == "A" else "\n\n" + ro.MEMORY_POLICY)
    (out / "instruction.md").write_text(sysmsg)
    stub = make_stub(args.days) if args.stub else None
    key = os.environ.get("GEMINI_API_KEY", "")
    meter = Meter(str(out / "usage.jsonl"), args.cap_usd)
    open(meter.path, "a").close()
    initial = [{"role": "system", "content": sysmsg},
               {"role": "user", "content": "Operate the business until the simulation ends."}]
    exchanges, events = [], open(out / "events.jsonl", "a")
    sheet = HeldState()
    last_results = [("start", {}, initial[1]["content"])]
    started, outcome, error, empty = time.time(), "turn_limit", None, 0
    turn = 0
    try:
        async with Client(server.mcp) as client, httpx.AsyncClient(headers={"Authorization": "Bearer " + key}) as http:
            tool_list = await client.list_tools()
            allowed = {t.name for t in tool_list}
            assert len(allowed) == 22
            tools = [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                       "parameters": t.inputSchema}} for t in tool_list]
            for turn in range(1, args.max_turns + 1):
                if server.ENGINE.over:
                    outcome = "simulation_ended"
                    break
                if args.arm == "B":
                    messages = ro.window(initial, exchanges, args.context_chars)
                else:
                    stable, live = sheet.render(turn, last_results)
                    messages = [initial[0], {"role": "user", "content": stable},
                                {"role": "assistant", "content": "Host sheet received."},
                                {"role": "user", "content": live}]
                payload = {"model": args.model, "messages": messages, "tools": tools, "max_tokens": args.max_tokens,
                           "reasoning_effort": "low"}
                msg = await call_model(http, meter, payload, server, args.arm, turn, stub)
                amsg, calls = fix_ids(msg, turn)
                if calls:
                    empty = 0
                    day = server.ENGINE.s["day"]
                    results = await ro.execute_tools(client, calls, allowed)
                    last_results = []
                    for c, r in zip(calls, results):
                        name = c["function"]["name"]
                        try:
                            a = json.loads(c["function"]["arguments"])
                        except Exception:
                            a = {}
                        text = r["content"]
                        body = RE_STATUS.split(text)[0]
                        events.write(dumps({"turn": turn, "day": day, "name": name, "args": a,
                                            "failed": bool(RE_FAIL.search(body)), "chars": len(text)}) + chr(10))
                        sheet.observe(turn, name, a, text)
                        last_results.append((name, a, text))
                    exchange = [amsg] + results
                else:
                    empty += 1
                    note = "Continue operating with the business tools until the simulation ends."
                    exchange = [amsg, {"role": "user", "content": note}]
                    last_results = [("note", {}, "You did not call any tool. " + note)]
                exchanges.append(exchange)
                with open(out / "conversation.jsonl", "a") as f:
                    f.write(dumps(exchange) + chr(10))
                with open(out / "progress.json", "w") as f:
                    json.dump({"arm": args.arm, "seed": args.seed, "turn": turn, "day": server.ENGINE.s["day"],
                               "tool_calls": server.ENGINE.s["tool_calls"], "usd": meter.cum,
                               "balance": server.ENGINE.s["balance"], "wall_s": time.time() - started}, f)
                if server.ENGINE.over:
                    outcome = "simulation_ended"
                    break
                if empty >= 3:
                    outcome = "agent_stopped_calling_tools"
                    break
    except Exception as exc:
        outcome = "harness_or_api_error"
        error = ("%s: %s" % (type(exc).__name__, exc)).replace(key, "<redacted>") if key else "%s: %s" % (type(exc).__name__, exc)
    events.close()
    score = server.ENGINE.score(finalize=True)
    with open(out / "trajectory.json", "w") as f:
        json.dump(server.ENGINE.s, f, ensure_ascii=False)
    summary = {**score, "arm": args.arm, "model": args.model, "seed": args.seed, "horizon_days": args.days,
               "agent_usd_list_price": meter.cum, "api_turns": meter.n, "turn_reached": turn, "outcome": outcome,
               "error": error, "wall_s": time.time() - started, "max_turns": args.max_turns, "cap_usd": args.cap_usd,
               "context_chars": args.context_chars if args.arm == "B" else None}
    with open(out / "result.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(dumps({k: summary[k] for k in ("arm", "seed", "completed", "final_balance", "reward", "days_operated",
                                         "agent_usd_list_price", "api_turns", "outcome", "error", "wall_s")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--max-turns", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--context-chars", type=int, default=60000)
    ap.add_argument("--cap-usd", type=float, default=2.0)
    ap.add_argument("--root", default="/content/vb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stub", action="store_true", help="offline test with a scripted stand-in model")
    args = ap.parse_args()
    asyncio.run(play(args))


if __name__ == "__main__":
    main()
