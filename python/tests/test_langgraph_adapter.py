"""Checks of axi/langgraph_adapter.py (docs/LANGGRAPH.md). No model is called: replies are scripted or the saved real replies of Test 23.

  1. the node: a step changes the list held in the graph state, a question does not, a refused reply changes nothing and says why, no human message is no update;
  2. langchain_chat turns a LangChain-style model into the chat call AxiState takes (messages in, text out, usage kept);
  3. IN A REAL LANGGRAPH GRAPH (needs `pip install langgraph`; where it is missing the checks of 3 to 5 print SKIP): the 400 saved real replies of Gemini 3.8 Flash go through
     `axi_graph` with an InMemorySaver, one `invoke` per message, and the held list in the graph state is the true list on 400 of 400 steps, 39 of 39 questions are answered right,
     and every call the model got was ONE system text and ONE user message (the graph's own `messages` list grew to 800 and the model never read it);
  4. a new compiled graph with the same checkpointer picks the job up from the saved state: stopped at step 200 and continued, the list is the uninterrupted run's at every step;
  5. two threads keep two lists.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.demo import SAVED, _clean
from axi.easy import AxiState
from axi.experiments import gemini_fuzzy as F
from axi.langgraph_adapter import _human_text, axi_graph, axi_node, langchain_chat

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    try: from langgraph.checkpoint.memory import MemorySaver as InMemorySaver
    except ImportError: InMemorySaver = None

D = json.load(open(SAVED)); ROWS = D["A"]["rows"]; N = len(ROWS)
ADD = json.dumps({"ops": [{"op": "add", "name": "Amber Gallery", "fields": {"owner": "Priya", "day": "Friday"}}]})


def scripted(*replies):
    it = iter(replies); return lambda messages: next(it)


def test_a_step_changes_the_list_in_the_graph_state_a_question_does_not_a_refused_reply_changes_nothing():
    node = axi_node(scripted(ADD, json.dumps({"answer": "Priya"}), ADD, "not json"), kind="auto", max_reasks=0)
    u = node({"messages": [("user", "Amber Gallery is Priya's, Friday.")]})
    assert u["axi"] == {"Amber Gallery": {"owner": "Priya", "day": "Friday"}} and u["axi_last"]["changed"] and u["axi_last"]["kind"] == "message" and u["axi_last"]["calls"] == 1
    assert u["messages"][0]["role"] == "assistant" and "Amber Gallery" in u["messages"][0]["content"]
    held = u["axi"]
    q = node({"messages": [("user", "Amber Gallery is Priya's, Friday."), u["messages"][0], ("user", "Who owns Amber Gallery?")], "axi": held})
    assert q["axi"] == held and q["axi_last"]["kind"] == "question" and q["axi_last"]["answer"] == "Priya" and q["messages"][0]["content"] == "Priya"
    dup = node({"messages": [("user", "Amber Gallery again.")], "axi": held})                       # the item is already there: refused, and the reply says why
    assert dup["axi"] == held and not dup["axi_last"]["accepted"] and "already on the list" in dup["axi_last"]["reason"] and dup["messages"][0]["content"].startswith("Not applied")
    bad = node({"messages": [("user", "garbage")], "axi": held})
    assert bad["axi"] == held and not bad["axi_last"]["accepted"] and bad["axi_last"]["calls"] == 1 and "not one JSON object" in bad["axi_last"]["reason"]
    assert node({"messages": []}) == {} and node({"messages": [{"role": "assistant", "content": "hi"}]}) == {}


def test_the_last_human_message_is_found_in_every_form_a_graph_holds_it():
    class M:                                                                                           # what LangChain's HumanMessage and AIMessage look like to the node
        def __init__(self, type, content): self.type, self.content = type, content
    assert _human_text([M("human", "a"), M("ai", "b")]) == "a" and _human_text([("user", "x"), ("assistant", "y"), ("user", "z")]) == "z"
    assert _human_text([{"role": "user", "content": "d"}]) == "d" and _human_text([M("human", [{"type": "text", "text": "e"}, "f"])]) == "ef" and _human_text([]) is None


def test_langchain_chat_turns_a_chat_model_into_the_chat_call_and_keeps_the_usage():
    class Reply:
        content = [{"type": "text", "text": "{\"answer\": \"ok\"}"}]
        usage_metadata = {"input_tokens": 321, "output_tokens": 9}
    class Model:
        def invoke(self, messages): self.seen = messages; return Reply()
    m = Model(); chat = langchain_chat(m); out = chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert out == '{"answer": "ok"}' and m.seen[0]["role"] == "system" and chat.last_usage() == {"prompt_tokens": 321, "completion_tokens": 9}
    desk = AxiState(chat, max_reasks=0); assert desk.ask("q").answer == "ok" and desk.usage()["prompt_tokens"] == 321


class Replay:
    """The saved real reply of step `cur`; records the messages of every call."""
    def __init__(self): self.cur = 0; self.calls = []
    def __call__(self, messages): self.calls.append(messages); return ROWS[self.cur]["text"]


def stream():
    s = F.make_stream(F.SEED); steps = []
    for _ in range(N): st, _ = s.next(); steps.append((st, _clean(s.live)))
    return steps


def test_the_400_saved_real_replies_through_a_real_graph_give_the_true_list_at_every_step():
    if InMemorySaver is None: print("SKIP: langgraph is not installed (pip install langgraph)"); return
    steps = stream(); questions = {st["message"] for st, _ in steps if st["kind"] == "query"}; chat = Replay()
    graph = axi_graph(chat, kind="auto", is_question=lambda t: t in questions, about="the bookings of a small events desk", max_reasks=0, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t23"}}; exact = qok = nq = 0
    for i, (st, truth) in enumerate(steps):
        chat.cur = i; out = graph.invoke({"messages": [("user", st["message"])]}, cfg)
        exact += int(_clean(out["axi"]) == truth)
        if st["kind"] == "query": nq += 1; qok += int(F.norm_answer(out["axi_last"]["answer"]) == F.norm_answer(st["answer"]))
    assert exact == N and (qok, nq) == (39, 39)
    assert len(chat.calls) == N and all(len(c) == 2 and [m["role"] for m in c] == ["system", "user"] for c in chat.calls)
    assert all(sum(m["content"].count(w) for w in ("\nMessage: ", "\nQuestion: ")) == 1 for m in (c[1] for c in chat.calls))      # ONE message in each prompt
    assert len(graph.get_state(cfg).values["messages"]) == 2 * N                                                                   # the graph kept all 800; the model read none of them


def test_a_new_graph_with_the_same_checkpointer_continues_the_job_from_the_saved_state():
    if InMemorySaver is None: print("SKIP: langgraph is not installed (pip install langgraph)"); return
    steps = stream(); questions = {st["message"] for st, _ in steps if st["kind"] == "query"}; saver = InMemorySaver(); chat = Replay(); cfg = {"configurable": {"thread_id": "t"}}
    def build(): return axi_graph(chat, kind="auto", is_question=lambda t: t in questions, about="the bookings of a small events desk", max_reasks=0, checkpointer=saver)
    graph = build(); ok = True
    for i, (st, truth) in enumerate(steps):
        if i == 200: graph = build()                                                                                                # the host restarts: a new graph, the same saver
        chat.cur = i; out = graph.invoke({"messages": [("user", st["message"])]}, cfg); ok &= (_clean(out["axi"]) == truth)
    assert ok and _clean(graph.get_state(cfg).values["axi"]) == steps[-1][1]


def test_two_threads_keep_two_lists():
    if InMemorySaver is None: print("SKIP: langgraph is not installed (pip install langgraph)"); return
    graph = axi_graph(scripted(ADD, json.dumps({"ops": [{"op": "add", "name": "Dune Studio", "fields": {"owner": "Fatima"}}]})), about="bookings", checkpointer=InMemorySaver())
    a = graph.invoke({"messages": [("user", "one")]}, {"configurable": {"thread_id": "a"}}); b = graph.invoke({"messages": [("user", "two")]}, {"configurable": {"thread_id": "b"}})
    assert list(a["axi"]) == ["Amber Gallery"] and list(b["axi"]) == ["Dune Studio"]


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
