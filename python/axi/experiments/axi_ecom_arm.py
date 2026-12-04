#!/usr/bin/env python3
"""Arms for E-Commerce Bench (QwenLM/E-CommerceBench, pinned commit).

B  the benchmark's own agent, chat kept, its own context editing (default settings)
B2 the same agent with its own context editing set to a small window (its own knobs)
A  AXI arm: the host holds the state; the prompt is rebuilt short at every step from
   exact copies of the latest simulator results, the latest supplier replies, the
   agent's own memos, a short action log and the full result of the last action.
   The benchmark's own deterministic kernel stays the gate for every action.

Nothing in the benchmark is edited. Measurement hooks only read: the usage of every
model call, the wall time, and (for the distance-from-truth reading) the kernel's balance
at the moment of each call, next to the balance the prompt shows the model.
"""
import argparse, collections, json, os, re, sys, time, types

PRICE_IN, PRICE_CACHED, PRICE_OUT = 0.75e-6, 0.075e-6, 3.75e-6  # list prices, Gemini 3.8 Flash
STATE = {"tm": None, "cum_usd": 0.0, "cap": None, "log": None}
RE_BAL = re.compile(r'"bank_balance": (-?[0-9.]+), "platform_wallet": (-?[0-9.]+), "pending_settlement": (-?[0-9.]+)')


def seen_balance(messages):
    last = None
    for m in messages or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            for mm in RE_BAL.finditer(c):
                last = (float(mm.group(1)), float(mm.group(2)), float(mm.group(3)))
    return last


def kernel_view():
    tm = STATE.get("tm")
    try:
        env = tm.env
        b = env.get_balance()  # a pure read: it does not advance game time
        return {"bank": b["bank_balance"], "wallet": b["platform_wallet"], "pending": b["pending_settlement"],
                "day": b["day"], "t": str(env.current_time)}
    except Exception:
        return None


def install_hooks(root, cap_usd, usage_log):
    sys.path.insert(0, root)
    os.chdir(root)
    STATE["cap"], STATE["log"] = cap_usd, usage_log
    from openai.resources.chat.completions import Completions
    orig = Completions.create

    def wrapped(self, *a, **kw):
        if STATE["cap"] is not None and STATE["cum_usd"] >= STATE["cap"]:
            raise RuntimeError("spend cap reached: %.4f USD" % STATE["cum_usd"])
        msgs = kw.get("messages") or []
        pre = {"kernel": kernel_view(), "seen": seen_balance(msgs)}
        t0 = time.time()
        r = orig(self, *a, **kw)
        dt = time.time() - t0
        u = getattr(r, "usage", None)
        try:
            d = u.model_dump() if u is not None else {}
        except Exception:
            d = {}
        pt, ct = d.get("prompt_tokens") or 0, d.get("completion_tokens") or 0
        cached = ((d.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        usd = (pt - cached) * PRICE_IN + cached * PRICE_CACHED + ct * PRICE_OUT
        STATE["cum_usd"] += usd
        rec = {"t": t0, "dt": dt, "agent": bool(kw.get("tools")), "n_msgs": len(msgs), "pt": pt, "ct": ct,
               "cached": cached, "usd": usd, "cum_usd": STATE["cum_usd"], **pre}
        with open(STATE["log"], "a") as f:
            f.write(json.dumps(rec, default=str) + chr(10))
        return r

    Completions.create = wrapped
    from agent.ecommerce_tool_manager import EcommerceToolManager
    orig_init = EcommerceToolManager.init.__func__

    def init_and_stash(cls, job):
        tm = orig_init(cls, job)
        STATE["tm"] = tm
        return tm

    EcommerceToolManager.init = classmethod(init_and_stash)


AXI_NOTE = (
    "\n\n## How your context works here\n"
    "The host rebuilds your context at every turn. It shows (1) the latest result of each state check "
    "(balance, warehouse, store status), each stamped with when it was read, (2) the latest supplier replies, "
    "(3) your memos, (4) a short log of your recent actions, and (5) the full result of your last action(s). "
    "Older results are not repeated. Write down anything you will need on a later turn (product ids, supplier ids, "
    "prices you accepted, your plan) with operate_memory: your memos are shown to you at the top of every turn. "
    "Every tool call advances game time as described above.\n"
)
SNAP_TOOLS = ("check_balance", "check_warehouse", "check_store_status")
SHELF_TOOLS = ("market_search", "list_products", "supplier_search", "trace_return_sources")
LOG_MAX, LOG_DROP, DIGEST, ARGLEN = 18, 6, 220, 300
SNAP_CAP, THREAD_CAP, SHELF_CAP, THREADS_KEPT, SHELF_KEPT = 5000, 4000, 3000, 3, 3
RE_CLOCK = re.compile(r'"(?:current_time|date)": "([0-9T:\- ]+)"')


class HeldState:
    def __init__(self):
        self.snap, self.memos = {}, {}
        self.threads, self.shelf = collections.OrderedDict(), collections.OrderedDict()
        self.log = []
        self.clock = "2026-01-01 09:00"

    @staticmethod
    def _cap(text, cap):
        if len(text) <= cap:
            return text
        return text[:cap] + " ...[%d more characters not held; call the tool again]" % (len(text) - cap)

    def observe(self, turn, name, args, text):
        mm = RE_CLOCK.findall(text or "")
        if mm:
            self.clock = mm[-1].replace("T", " ")[:16]
        text = text or ""
        flat = text.replace(chr(10), " ")
        digest = flat[:400] if flat.startswith('{"error"') else flat[:DIGEST]
        if len(self.log) >= LOG_MAX:
            self.log = self.log[LOG_DROP:]  # drop in blocks so the start of the prompt stays unchanged for several turns
        self.log.append((turn, name, json.dumps(args, ensure_ascii=False)[:ARGLEN], digest))
        key = (name, json.dumps(args, sort_keys=True))
        rec = {"turn": turn, "clock": self.clock, "name": name, "args": args}
        if name in SNAP_TOOLS:
            rec["text"] = self._cap(text, SNAP_CAP)
            self.snap[key] = rec
        elif name in SHELF_TOOLS:
            rec["text"] = self._cap(text, SHELF_CAP)
            self.shelf[key] = rec
            self.shelf.move_to_end(key)
            while len(self.shelf) > SHELF_KEPT:
                self.shelf.popitem(last=False)
        elif name == "chatbox":
            uid = str(args.get("uid") or args.get("uids") or "supplier")
            rec["text"] = self._cap(text, THREAD_CAP)
            self.threads[uid] = rec
            self.threads.move_to_end(uid)
            while len(self.threads) > THREADS_KEPT:
                self.threads.popitem(last=False)
        elif name == "operate_memory":
            try:
                res = json.loads(text.split("<system_warning>")[0])
            except Exception:
                res = {}
            if res.get("success"):
                act, title = args.get("action"), args.get("title")
                if act in ("add", "update") and title:
                    self.memos[title] = args.get("content", "")
                elif act == "delete" and title:
                    self.memos.pop(title, None)

    def render(self, turn, last_results):
        # Two blocks. The stable block (memos, research shelf, supplier replies) changes only when one of them changes;
        # the live block (state checks, recent actions, last results) changes every turn. They are sent as separate
        # messages with an acknowledgement between them, so a provider that caches a repeated message prefix can reuse
        # the system text, the tool list and the stable block.
        s = ["## Host sheet. Exact copies of the latest simulator results (long ones are cut where marked); each says when it was read."]
        s.append("## Your memos (operate_memory)")
        s.append(json.dumps(self.memos, ensure_ascii=False) if self.memos else "(none yet)")
        if self.shelf:
            s.append("## Research shelf (latest search results)")
            for v in self.shelf.values():
                s.append("### %s %s (turn %d, game time %s)" % (v["name"], json.dumps(v["args"], ensure_ascii=False), v["turn"], v["clock"]))
                s.append(v["text"])
        if self.threads:
            s.append("## Latest supplier replies (the last %d suppliers you wrote to)" % THREADS_KEPT)
            for uid, v in self.threads.items():
                s.append("### supplier %s (turn %d, game time %s)" % (uid, v["turn"], v["clock"]))
                s.append(v["text"])
        p = ["## Live state"]
        p.append("## State checks (latest read of each)")
        if not self.snap:
            p.append("(no state check read yet)")
        for v in self.snap.values():
            p.append("### %s %s (read at turn %d, game time %s)" % (v["name"], json.dumps(v["args"], ensure_ascii=False), v["turn"], v["clock"]))
            p.append(v["text"])
        p.append("## Your recent actions (oldest first)")
        if not self.log:
            p.append("(none yet)")
        for (t, n, a, d) in self.log:
            p.append("- turn %d %s %s -> %s" % (t, n, a, d))
        p.append("## Result of your last action(s), in full")
        for (n, a, r) in last_results:
            p.append("### %s %s" % (n, json.dumps(a, ensure_ascii=False)[:ARGLEN]))
            p.append(r)
        p.append("## Now: turn %d, game time %s. Call the tool you need next." % (turn, self.clock))
        return chr(10).join(s), chr(10).join(p)


def make_arm_class():
    from agent.ecommerce_agent import EcommerceBenchAgent
    from agent.ecommerce_tool_manager import EcommerceToolManager
    from agent.prompts import SYSTEM_PROMPT, USER_PROMPT

    class AxiArm(EcommerceBenchAgent):
        def _build_default_job(self):
            job = super()._build_default_job()
            up = (USER_PROMPT.replace("{daily_rent}", str(self.daily_fee)).replace("{max_days}", str(self.max_day))
                  .replace("{max_token_capacity}", str(self.max_token_capacity))
                  .replace("{initial_balance}", str(int(self.initial_balance))))
            job["messages"][0]["content"] = SYSTEM_PROMPT + AXI_NOTE + up
            return job

        def run(self, job=None):
            if job is None:
                job = self._build_default_job()
            job.setdefault("agent_info", {})
            job["agent_info"]["run_index"] = self.run_index
            tm = EcommerceToolManager.init(job)
            sys_msg = job["messages"][0]
            sheet = HeldState()
            traj = []
            tool_schemas = job.get("tool_schemas", self.tool_schemas)
            max_turns = job.get("agent_info", {}).get("max_turn", self.max_turns)
            last_results = [("start", {}, job["messages"][1]["content"])]
            turn, no_tool = 0, 0
            while turn < max_turns:
                turn += 1
                stable_text, live_text = sheet.render(turn, last_results)
                user_text = stable_text + chr(10) + live_text
                msgs = [sys_msg, {"role": "user", "content": stable_text},
                        {"role": "assistant", "content": "Host sheet received."},
                        {"role": "user", "content": live_text}]
                t0 = time.time()
                try:
                    resp = self.llm_client.generate_with_tools(messages=msgs, tool_schemas=tool_schemas)
                except Exception as e:
                    job["termination_reason"] = "llm_error: %s" % e
                    break
                inference_time = time.time() - t0
                tool_calls = resp.get("tool_calls", []) or []
                amsg = {"role": "assistant", "content": resp.get("content", "")}
                if resp.get("reasoning_content"):
                    amsg["reasoning_content"] = resp["reasoning_content"]
                if tool_calls:
                    amsg["tool_calls"] = tool_calls
                amsg["extra"] = {"inference_time": inference_time, "turn": turn, "prompt_chars": len(user_text)}
                traj.append(amsg)
                tm._append_message_log(amsg)
                if not tool_calls:
                    no_tool += 1
                    if no_tool >= 3:
                        job["termination_reason"] = "agent_idle: no tool calls for 3 consecutive turns"
                        break
                    last_results = [("note", {}, "You did not call any tool. You must call a tool to operate the business and advance time. Call a tool now.")]
                    continue
                no_tool = 0
                infos = []
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    raw = fn.get("arguments", "{}")
                    try:
                        targs = json.loads(raw) if isinstance(raw, str) else raw
                    except json.JSONDecodeError:
                        targs = {}
                    infos.append({"tool_name": fn.get("name", ""), "tool_args": targs or {}, "tool_call_id": tc.get("id", "x")})
                responses = tm.ask_code_exec(job, infos)
                maxc = job.get("agent_info", {}).get("max_tool_response_chars", 64 * 1024)
                last_results = []
                for info, r in zip(infos, responses):
                    if len(r) > maxc:
                        r = r[:maxc] + chr(10) + "... [truncated]"
                    sheet.observe(turn, info["tool_name"], info["tool_args"], r)
                    last_results.append((info["tool_name"], info["tool_args"], r))
                    tmsg = {"role": "tool", "content": r, "tool_call_id": info["tool_call_id"]}
                    traj.append(tmsg)
                    tm._append_message_log(tmsg)
                if job.get("termination_reason"):
                    break
                if turn >= max_turns:
                    job["termination_reason"] = "max_turns_reached"
                    break
            job["traj"] = traj
            tm.snapshot_final_state(job)
            if not job.get("termination_reason"):
                job["termination_reason"] = "max_turns_reached"
            self._normalize_termination_reason(job)
            tm.cleanup(job)
            tm.close()
            return job

    return AxiArm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["B", "B2", "A"], required=True)
    ap.add_argument("--model", default="gemini-3.8-flash")
    ap.add_argument("--max-days", type=int, required=True)
    ap.add_argument("--max-turns", type=int, required=True)
    ap.add_argument("--cap-usd", type=float, required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--usage-log", required=True)
    ap.add_argument("--root", default="/content/ecb")
    a = ap.parse_args()
    if a.arm == "B2":
        os.environ["ECBENCH_CONTEXT_TRIGGER"] = "20000"
        os.environ["ECBENCH_CONTEXT_CLEAR_AT_LEAST"] = "10000"
        os.environ["ECBENCH_CONTEXT_KEEP_TOOL_USE"] = "2"
    install_hooks(a.root, a.cap_usd, a.usage_log)
    open(a.usage_log, "a").close()
    import logging
    logging.basicConfig(level=logging.WARNING)
    common = dict(model=a.model, max_tokens=16384, max_turns=a.max_turns, initial_balance=100000.0, daily_fee=50.0,
                  max_day=a.max_days, max_token_capacity=128000, tokenizer_path=None, log_dir=a.log_dir, run_index=0)
    if a.arm == "A":
        agent = make_arm_class()(**common)
    else:
        from agent.ecommerce_agent import EcommerceBenchAgent
        agent = EcommerceBenchAgent(**common)
    t0 = time.time()
    result = agent.run(None)
    rm = result.get("reward_meta", {})
    summary = {"arm": a.arm, "wall_s": time.time() - t0, "termination": result.get("termination_reason"),
               "detail": result.get("termination_detail"), "final_day": rm.get("final_day"),
               "final_balance": rm.get("final_a"), "final_score": rm.get("final_score"),
               "spent_usd_est": STATE["cum_usd"]}
    with open(os.path.join(a.log_dir, "arm_summary.json"), "w") as f:
        json.dump(summary, f)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
