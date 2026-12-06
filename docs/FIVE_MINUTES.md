# AXI in five minutes

*AXI is a layer on the host side, for the company that runs the model. The model is unchanged. The architecture is Rajnish Choubey's; the tests are Shalendra Gaur's (with an AI assistant as a tool). Every number below is read from a saved file in this repository.*

Your application holds a state: bookings, tickets, an inventory, orders, a plan, a config. Today the model usually "holds" it for you, inside a chat that is sent again at every step, so the prompt grows with every step and a wrong change sits in the chat until something overwrites it. AXI moves the state to the host. The host shows the model the exact state and **one** message, the model proposes **one** change in a small strict format, a deterministic check admits or refuses it, and the next prompt is rebuilt from the held state. Nothing is kept in a chat.

## Step 1: install, or copy one file (about 30 seconds)

```
pip install git+https://github.com/gaurshalendra2412/axi-runtime
```

This installs `axi-runtime` (the Python package is imported as `axi`) with the standard library only: no `torch`, no GPU. Then, before writing any code, run `axi-demo`: it replays 400 real steps and prints that the held list is the true list at every one (no key, no model, about 2 seconds). Then `from axi.easy import AxiState`. (The tensor-level modules of this repository ask for the extra: `pip install "axi-runtime[torch] @ git+https://github.com/gaurshalendra2412/axi-runtime"`.)

Or copy the file: [`python/axi/easy.py`](../python/axi/easy.py) is the whole thing: standard library only, no GPU, no other file of this repository, no `torch`. Put it next to your code and write `from easy import AxiState`.

## Step 2: wrap the call you already make (about 2 minutes)

```python
from axi.easy import AxiState, openai_chat      # (with the copied file: from easy import ...)  or anthropic_chat, gemini_chat, http_chat (vLLM, SGLang, Ollama, LM Studio)

desk = AxiState(openai_chat(client, "your-model"), about="the bookings of a small events desk")

desk.step("Amber Gallery is Priya's, Friday, confirmed.")      # a message in plain words: the held list changes, or it does not and `.reason` says why
desk.step("Actually move that to Saturday.")                    # the model sees the exact list, so "that" is resolved against it
desk.ask("Who owns Amber Gallery?")                             # a question never changes the list; "unknown" and "ambiguous" are answers

print(desk.state_text())                                        # the exact list
print(desk.usage())                                             # steps, calls, prompt tokens (the service's own count) and the mean prompt per call
desk.save("desk.json")                                          # a few kilobytes; AxiState.load("desk.json", chat) picks up after a restart
```

Say in `about` what the facts are called (for example "each item has an owner, a day, an amount and a status"), so the model uses the same names at every step; with nothing said it chooses its own names, and a list that other code reads by name needs them fixed.

You need **no rules** to start. With no `fields`, the check is the structural one: an item must be on the list to be changed or deleted and must not be on it to be added; a reply must be one JSON object of the allowed shape. A reply that fails is asked again with the reason (up to `max_reasks`, default 2); one that still fails changes nothing. Every commit is all or nothing.

## Step 3: add rules only where you have them (optional)

```python
desk = AxiState(chat, about="the bookings of a small events desk",
                fields={"owner": ["Priya", "Marcus"], "day": ["Monday", "Tuesday", "Friday"], "amount": range(100, 1000), "status": str},
                refs=("depends_on",))      # a field that names another item
```

A value outside its rule is refused and the model is told why. A `refs` field may not point at an item that is not there, and deleting an item clears the fields that pointed at it in the same commit (the repair this repository uses for a deleted service's connections).

## What was measured

* **Test 23** ([docs/GEMINI_FUZZY_TEST.md](GEMINI_FUZZY_TEST.md)): 400 turns of plain sentences with 30 sentences of office chatter around every one, Gemini 3.8 Flash. With the state held by the host: **400 of 400 steps exact**, 1,177 prompt tokens a step. With the chat kept: 99,809 prompt tokens a step on average (85 times as many), and one wrong change stayed in the state for 140 turns because a chat has no check against the truth.
* **Replay, no key** (`axi-demo`, installed with the package; from a copy of the repository, `python3 axi_easy_demo.py` in the `python` folder does the same): the 400 real replies of that run are pushed through `easy.py` with **no rules at all**; the held list is the true list at every one of the 400 steps, and 39 of 39 questions are answered right. Nothing is read from the saved flags; the list is rebuilt step by step and compared.
* **Longer runs** of the host-held-state loop in this repository (other kinds of state and other models): 1,500 of 1,500 steps exact at about 2,824 prompt tokens a step ([docs/AXI_FOR_COMPANIES.md](AXI_FOR_COMPANIES.md)); 4,000 of 4,000 on the graph job with the check and the repair; 80,000 of 80,000 steps on a 7B model ([docs/ENDURANCE_7B_TEST.md](ENDURANCE_7B_TEST.md)).

## What it costs, in your numbers

```
axi-demo --savings                                              # the measured Test 23 job, priced at Gemini 3.8 Flash's rates
axi-demo --savings --steps 300 --first-prompt 1200 --turn-tokens 700 --axi-prompt 1500 --price-in 2 --price-cached 0.1 --price-out 10
```

For the Test 23 job it prints about $0.0014 a step with AXI against about $0.0096 a step with the chat kept and 97% of its prompt served from the provider's cache (6.7 times), and $0.075 a step with no cache (52 times). The chat's cost rises with every step and AXI's follows the size of the list, so the gap widens as a job goes on. Run `desk.usage()` after a trial of your own to get your own `--axi-prompt`.

## Run it on your own key (about 2 minutes)

```
export GEMINI_API_KEY=...                      # or OPENAI_API_KEY, ANTHROPIC_API_KEY; read from the environment, never printed or written
axi-demo --live --provider gemini --model <model id>
```

It runs 20 live steps of the Test 23 stream on your model and prints, for every step, the real prompt tokens, the number of calls, and whether the held list is the true list.

## Where it fits

Any LLM application whose state is a list of named items with facts (schedules, inventories, tickets, orders, configs, plans, CRM records). It is a host-side layer: it sits between your code and the model call you already make, for short jobs and long ones, from the first step. Other shapes of state (a graph with typed edges, a table with formulas, a code file) are in the other modules of this repository and in [docs/STATE_KINDS_TEST.md](STATE_KINDS_TEST.md).

The tests of this file are `python/tests/test_easy.py` and `python/tests/test_axi_easy_demo.py`.
