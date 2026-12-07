# AXI in a LangGraph graph

*AXI is a layer on the host side, for the company that runs the model; developers can use it in their own projects today, and this page is the LangGraph way. The model is unchanged. The architecture is Rajnish Choubey's; the tests are Shalendra Gaur's (with an AI assistant as a tool).*

If your agent is a LangGraph graph, the held list can live in the graph's own state. [`python/axi/langgraph_adapter.py`](../python/axi/langgraph_adapter.py) is 82 lines (the docstring included) and puts the loop of [`easy.py`](../python/axi/easy.py) inside one node:

* the exact list is a plain channel of the graph state, `state["axi"]`, so **whatever checkpointer you compile with (InMemorySaver, SQLite, Postgres) saves it and brings it back with the thread**;
* the node is stateless: at each call it builds the prompt from the saved list and the **last human message only**, so the graph's own `messages` can keep growing for your UI and the model never reads them;
* the model proposes one change, the same deterministic gate as everywhere else in AXI admits or refuses it, and the node returns the new list, what the step did (`state["axi_last"]`) and one assistant message.

## Use it

```bash
pip install "axi-runtime[langgraph]"        # the extra is in the next release; until then: pip install langgraph, and copy python/axi/ from this repository
```

```python
from axi.langgraph_adapter import axi_graph, langchain_chat
from langchain_google_genai import ChatGoogleGenerativeAI          # or ChatOpenAI, ChatAnthropic, ChatOllama: anything with .invoke
from langgraph.checkpoint.memory import InMemorySaver

graph = axi_graph(langchain_chat(ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")),
                  about="the bookings of a small events desk: each item has an owner (a first name), a day (a weekday) and a status",
                  kind="auto", checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "desk-1"}}

out = graph.invoke({"messages": [("user", "Amber Gallery is Priya's, Friday, confirmed.")]}, cfg)
out["axi"]          # the exact held list: {"Amber Gallery": {"owner": "Priya", "day": "Friday", "status": "confirmed"}}
out["axi_last"]     # kind, accepted, changed, answer, ops, reason, calls, usage (prompt_tokens of this step)

graph.invoke({"messages": [("user", "Who owns Amber Gallery?")]}, cfg)["messages"][-1].content      # "Priya": a question never changes the list
```

Say in `about` what the facts are called, as above, so the model uses the same names at every step (with nothing said it chooses its own names). `kind` is `"step"` (every message is a change; the default), `"ask"` (every message is a question) or `"auto"` (a question when `is_question(text)` is true, by default when the text ends with `?`: pass your own `is_question` when your questions do not all end with one). Any other argument (`about`, `fields`, `refs`, `names`, `max_reasks`, `system`) goes to `AxiState`. A refused change leaves the list as it was and the assistant message says why (`Not applied: ...`).

Already have a graph? `axi_node(chat, ...)` is the node alone: give your state two channels without a reducer, `axi: dict` and `axi_last: dict`, and add the node anywhere. Nothing of LangGraph is imported until `axi_graph` is called.

## What was checked

Both runs were made on 8 December 2026 in Google Colab (Python 3.13, `langgraph` 1.2.25, `langchain-core` 1.8.5).

**1. The six checks of [`python/tests/test_langgraph_adapter.py`](../python/tests/test_langgraph_adapter.py), in real LangGraph, no model called: 6 passed, none skipped.** The 400 saved real replies of Gemini 3.8 Flash from Test 23 go through `axi_graph` with an `InMemorySaver`, one `invoke` per message: the held list in the graph state is the true list on 400 of 400 steps, 39 of 39 questions are answered right, every call the model got was one system text and one user message holding exactly one message (the graph's own `messages` list grew to 800 and the model read none of it). A new compiled graph with the same saver, built at step 200, carries on exactly; two thread ids keep two lists. Where `langgraph` is not installed, these three checks print `SKIP` and the rest run.

**2. Live, with a real model through LangChain: 40 of 40 steps with the held list equal to the true list, 3 of 3 questions right, a restart in the middle.** [`docs/results/langgraph_live.json`](results/langgraph_live.json) has every step. The first 40 messages of the Test 23 stream went through `axi_graph(langchain_chat(ChatGoogleGenerativeAI(...)))`; at step 21 the graph was built again with the same saver and the job went on from the saved state. Prompt tokens, as the model API reported them: 386 at step 1, 541 at step 40, mean 488. They follow the length of the list, not the number of steps: the graph's `messages` had 80 entries at the end and none of them was in a prompt. The model was `gemini-3.5-flash-lite`: `gemini-3.8-flash` answered 503 (high demand) when the run was made, so the Test 23 model itself was not used here; calls were spaced to the free tier's 15 a minute.

## What is not covered

* One message per node call, and a state that is a list of items with named facts (the model of `AxiState`). The node is synchronous; `ainvoke` and streaming were not run.
* One node. Graphs with several nodes, human-in-the-loop interrupts, subgraphs and the Postgres or SQLite savers were not run; the held list is an ordinary state channel, so they should see it as they see any other, but that was not tested.
* The run used one model family live. The adapter reads reply text and `usage_metadata` from whatever LangChain returns (a string or a list of content blocks, as Gemini returns), and its tests cover both forms.
