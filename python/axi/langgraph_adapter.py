"""AXI as a LangGraph node: the exact list lives in the graph state, and the model sees one short prompt per step.

AXI is a layer on the host side, for the company that runs the model (the architecture is Rajnish Choubey's); the model is unchanged. This module puts the loop of
axi/easy.py inside a LangGraph graph. The held list is a plain channel of the graph state, `state["axi"]`, so whatever checkpointer you compile with (InMemorySaver,
SQLite, Postgres) saves it and brings it back with the thread. The node rebuilds the prompt from that list and the last human message only: the graph's own `messages`
list can keep growing for your UI, and the model never reads it.

    from axi.langgraph_adapter import axi_graph, langchain_chat
    from langgraph.checkpoint.memory import InMemorySaver
    graph = axi_graph(langchain_chat(ChatOpenAI(model="gpt-4o-mini")), about="the bookings of a small events desk", kind="auto", checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "desk-1"}}
    out = graph.invoke({"messages": [("user", "Amber Gallery is Priya's, Friday, confirmed.")]}, cfg)
    out["axi"]         # the exact held list: {"Amber Gallery": {"owner": "Priya", "day": "Friday", "status": "confirmed"}}
    out["axi_last"]    # what the step did: kind, accepted, changed, answer, ops, reason, calls, usage

Install: pip install "axi-runtime[langgraph]". Nothing of LangGraph is imported until `axi_graph` is called, so `axi_node` can be added to a graph you already have: give its state
two channels without a reducer, `axi: dict` and `axi_last: dict`. `kind` is "step" (every message is a change; the default), "ask" (every message is a question) or "auto"
(a question when `is_question(text)` is true, by default when the text ends with "?"; pass your own `is_question` when your questions do not all end with one).
"""
from typing import Callable, Optional

from axi.easy import AxiState, Chat, _usage_holder


def _text(content) -> str:
    """The text of a message: a string, or a list of content blocks (strings or {"type": "text", "text": ...})."""
    if isinstance(content, str): return content
    return "".join(b if isinstance(b, str) else str(b.get("text", "")) for b in (content or []) if isinstance(b, (str, dict)))


def _human_text(messages) -> Optional[str]:
    """The last human message of the graph's `messages` (LangChain messages, ("user", text) pairs or {"role", "content"} dicts)."""
    for m in reversed(messages or []):
        if isinstance(m, tuple): role, content = m
        elif isinstance(m, dict): role, content = m.get("role") or m.get("type"), m.get("content")
        else: role, content = getattr(m, "type", None), getattr(m, "content", None)
        if role in ("human", "user"): return _text(content)
    return None


def langchain_chat(model) -> Chat:
    """Any LangChain chat model (ChatOpenAI, ChatAnthropic, ChatGoogleGenerativeAI, ChatOllama, ...) as the chat call that AxiState takes."""
    local, last = _usage_holder()
    def chat(messages):
        r = model.invoke(messages)                                     # a list of {"role", "content"} dicts is a valid LangChain input
        u = getattr(r, "usage_metadata", None) or {}
        local.usage = {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")} if u else None
        return _text(getattr(r, "content", r))
    chat.last_usage = last
    return chat


def axi_node(chat: Chat, *, kind: str = "step", is_question: Optional[Callable[[str], bool]] = None, key: str = "axi", last_key: str = "axi_last", **axi_kwargs):
    """A LangGraph node: reads the last human message, takes ONE step (or asks ONE question) on the list held in state[key], and returns the new list, what the step did
    (state[last_key]) and one assistant message. `axi_kwargs` go to AxiState (about, fields, refs, names, max_reasks, system)."""
    if kind not in ("step", "ask", "auto"): raise ValueError('kind is "step", "ask" or "auto"')
    is_q = is_question or (lambda t: t.rstrip().endswith("?"))
    def node(state: dict) -> dict:
        text = _human_text(state.get("messages"))
        if text is None: return {}
        desk = AxiState(chat, state.get(key) or {}, **axi_kwargs)       # a fresh object per call: the list in the graph state is the only thing kept
        s = desk.ask(text) if kind == "ask" or (kind == "auto" and is_q(text)) else desk.step(text)
        reply = (s.answer if s.kind == "question" else desk.state_text()) if s.accepted else f"Not applied: {s.reason}"
        return {key: s.state, "messages": [{"role": "assistant", "content": reply}],
                last_key: dict(kind=s.kind, accepted=s.accepted, changed=s.changed, answer=s.answer, ops=s.ops, reason=s.reason, calls=s.calls, usage=desk.usage())}
    return node


def axi_graph(chat: Chat, *, checkpointer=None, kind: str = "step", is_question: Optional[Callable[[str], bool]] = None, **axi_kwargs):
    """The smallest graph: START -> one AXI node -> END, compiled with the checkpointer you give (or none). State: messages, axi (the held list), axi_last."""
    from typing import Annotated
    from typing_extensions import TypedDict
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages

    class AxiGraphState(TypedDict, total=False):
        messages: Annotated[list, add_messages]
        axi: dict
        axi_last: dict

    g = StateGraph(AxiGraphState).add_node("axi", axi_node(chat, kind=kind, is_question=is_question, **axi_kwargs))
    return g.add_edge(START, "axi").add_edge("axi", END).compile(checkpointer=checkpointer)
