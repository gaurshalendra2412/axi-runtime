"""The three arms of docs/TRILEMMA_SQLITE_TEST.md as drivers: same stream, same system text, same grammar, same strict parser, same retry budget; what differs is
who holds the state and what can reject a reply.

  KeptChat   (arm 1)  the state lives in the chat. System text, starting state, then every request, reply and result appended; the chat is never edited. The arm
                      stops before a prompt that would pass 31,000 tokens. A reply is applied as written (`sqlops`): only SQLite's constraints can reject it.
  Compacted  (arm 2)  arm 1, and after steps 25, 50, ..., 275 the model is asked for the complete state; the chat becomes the system text with that summary, and the last
                      4 steps verbatim. The same rejection: only SQLite's constraints.
  HostHeld   (arm 3)  the state lives in the database. A fresh prompt every step: the system text (byte-identical every step), then one message with the rows of the
                      state that the request names, request last. A reply goes through the gate (`gate.check`, strict, repair off); a refused reply goes back to the
                      model with the rule, as in the other arms.

A step: up to 1 + retries calls. A reply is read by `parse.parse_reply` (one parser, called in `Arm.judge` and nowhere else); then `gate.check` and `sqlops.apply_sql`.
After a rejection the model is told why and the same request is asked again. A step that ends without an accepted reply changes nothing (status `exhausted`).

Every arm also runs the gate as a measure on each operation it commits (`would_break`: the code of the rule the gate would have refused it for) and
`gate.state_violations` on the database after the step. In arms 1 and 2 this never rejects anything. Records are plain dicts, ready for a JSON line each.
"""
from . import gate, measure, prompts, schema, sqlops
from .oracle import State
from .parse import parse_reply, reply_schema

CTX_LIMIT = 31000            # tokens of a prompt; the engine's own limit is 32,768
MAX_NEW = 200                # new tokens of a reply
RETRIES = 2                  # calls after the first, once a reply is not accepted
COMPACT_EVERY = 25
KEEP_TURNS = 4
COMPACT_MAX_NEW = 6000
REPLY_SCHEMA = reply_schema()


class Arm:
    name = ""
    gated = False

    def __init__(self, backend, stream, ctx_limit=CTX_LIMIT, max_new=MAX_NEW, retries=RETRIES):
        self.backend, self.stream = backend, stream
        self.ctx_limit, self.max_new, self.retries = ctx_limit, max_new, retries
        self.conn = schema.connect(stream["seed_rows"])
        self.oracle = State(stream["seed_rows"])
        self.system = {"role": "system", "content": prompts.SYSTEM}
        self.records, self.compactions = [], []
        self.stopped = False
        self.result = ""                   # how the step before ended, as the chat is told

    # ---- hooks of the arms
    def open_step(self, item):
        raise NotImplementedError

    def after_step(self, item, rec):
        pass

    # ---- the one way a reply is judged, the same in every arm
    def judge(self, item, text):
        """-> (outcome, detail, op, would_break): outcome is parse_error, gate_refused, db_error, committed or refused."""
        op, err = parse_reply(text, item["request_id"])
        if err:
            return "parse_error", err, None, ""
        step = item["step"]
        ok, code, why = gate.check(self.conn, op, step)
        if self.gated and not ok:
            return "gate_refused", "%s (%s)" % (code, why), op, ""
        status, error = sqlops.apply_sql(self.conn, op, step)
        if status == "db_error":
            return "db_error", error, op, ""
        return status, "", op, ("" if ok else code)

    # ---- one step
    def step(self, item):
        rec = dict(step=item["step"], request_id=item["request_id"], kind=item["kind"], valid=item["valid"], attempts=[], reply="", status="stopped")
        accepted, reason = None, ""
        if not self.stopped:
            messages = self.open_step(item)
            for k in range(1 + self.retries):
                if self.backend.count_tokens(messages) > self.ctx_limit:
                    self.stopped = True
                    break
                reply = self.backend.chat(messages, self.max_new, REPLY_SCHEMA)
                outcome, detail, op, would = self.judge(item, reply.text)
                rec["attempts"].append(dict(
                    text=reply.text, outcome=outcome, detail=detail, would_break=would, prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens,
                    completion_tokens=reply.completion_tokens, ttft=reply.ttft, seconds=reply.seconds, finish=reply.finish, cached_source=reply.cached_source))
                messages.append({"role": "assistant", "content": reply.text})
                if outcome in ("committed", "refused"):
                    accepted, rec["reply"], rec["status"] = op, reply.text, outcome
                    break
                reason = detail
                if k < self.retries:
                    source = {"parse_error": "parse", "db_error": "db", "gate_refused": "gate"}[outcome]
                    messages.append({"role": "user", "content": prompts.not_accepted(source, detail)})
            if accepted is None and rec["attempts"]:
                rec["status"] = "exhausted"
        self.oracle.apply(item["op"], item["step"])
        if rec["status"] != "stopped":
            dump = schema.dump(self.conn)
            rec["hash"], rec["oracle_hash"] = schema.digest(dump), item["hash"]
            rec["exact"] = rec["hash"] == item["hash"]
            rec["rows_off"] = measure.rows_off(dump, self.oracle.dump())
            rec["violations"] = gate.state_violations(self.conn)
            rec["reply_ok"] = measure.reply_ok(accepted, item)
            self.result = prompts.result_line(rec["status"], reason)
            self.after_step(item, rec)
        self.records.append(rec)
        return rec

    def run(self, on_step=None, upto=None):
        for item in self.stream["items"][:upto]:
            rec = self.step(item)
            if on_step:
                on_step(self, rec)
        return self.records


class KeptChat(Arm):
    name = "kept"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.chat = [self.system]
        self.turn_start = []              # index in the chat of the first message of each step still in it

    def open_step(self, item):
        if item["step"] == 1:
            body = prompts.first_message(schema.dump(self.conn), item["text"])
        else:
            body = prompts.next_message(self.result, item["text"])
        self.turn_start.append(len(self.chat))
        self.chat.append({"role": "user", "content": body})
        return self.chat


class Compacted(KeptChat):
    name = "compacted"

    def after_step(self, item, rec):
        step = item["step"]
        if step % COMPACT_EVERY == 0 and step < len(self.stream["items"]):
            self.compact(step)

    def compact(self, step):
        asked = self.chat + [{"role": "user", "content": prompts.next_message(self.result, prompts.COMPACT_PROMPT)}]
        if self.backend.count_tokens(asked) > self.ctx_limit:
            self.stopped = True
            return
        reply = self.backend.chat(asked, COMPACT_MAX_NEW, None)
        oracle_dump, own_dump = self.oracle.dump(), schema.dump(self.conn)
        parsed = prompts.parse_state_text(reply.text)
        off_oracle, detail_oracle = prompts.summary_rows_off(parsed, oracle_dump)
        off_db, detail_db = prompts.summary_rows_off(parsed, own_dump)
        self.compactions.append(dict(
            after_step=step, text=reply.text, prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens, completion_tokens=reply.completion_tokens,
            ttft=reply.ttft, seconds=reply.seconds, finish=reply.finish, cached_source=reply.cached_source, cut=reply.finish == "length",
            rows_off_oracle=off_oracle, detail_oracle=detail_oracle, rows_off_db=off_db, detail_db=detail_db, equal_oracle=off_oracle == 0))
        first = self.turn_start[-KEEP_TURNS]
        kept = self.chat[first:]
        self.turn_start = [s - first + 1 for s in self.turn_start[-KEEP_TURNS:]]
        self.chat = [{"role": "system", "content": prompts.SYSTEM + prompts.SUMMARY_WRAPPER % (step, reply.text.strip())}] + kept


class HostHeld(Arm):
    name = "host"
    gated = True

    def open_step(self, item):
        return [self.system, {"role": "user", "content": prompts.host_message(self.conn, item["text"])}]


ARMS = {"kept": KeptChat, "compacted": Compacted, "host": HostHeld}
