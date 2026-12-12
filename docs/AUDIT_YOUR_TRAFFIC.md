# See what your own traffic shows: a read-only meter in front of any LLM API

AXI is a host-side layer for the companies that run models, and developers can already use it in their own projects. The architecture is Rajnish Choubey's. This page is for the step before that: look at the traffic of an application you host, with nothing changed in it, and read what a growing prompt is doing to it. The meter is one standard-library Python file, [`python/axi/audit.py`](../python/axi/audit.py), tested in [`python/tests/test_audit.py`](../python/tests/test_audit.py).

## The command

```
pip install axi-runtime
axi-audit --upstream https://api.openai.com --minutes 10
```

The package has no dependencies, so the install adds nothing else. From a clone of the repository the same meter runs as a module:

```
git clone https://github.com/gaurshalendra2412/axi-runtime
cd axi-runtime/python
python3 -m axi.audit --upstream https://api.openai.com --minutes 10
```

Then change the start of your agent's base URL (the scheme and the host) to `http://127.0.0.1:8787` and keep the rest: `https://api.openai.com/v1` becomes `http://127.0.0.1:8787/v1`, Gemini's compatible route `https://generativelanguage.googleapis.com/v1beta/openai` becomes `http://127.0.0.1:8787/v1beta/openai`, a local vLLM or SGLang server `http://localhost:8000/v1` becomes `http://127.0.0.1:8787/v1` (and `--upstream http://localhost:8000`). The OpenAI and Anthropic SDKs take a `base_url=` argument and read `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL`; any other client has a base-URL setting of its own. Work as usual for ten minutes. A line per call appears while you work, and the report prints at the end, or on Ctrl-C, or at any time from `http://127.0.0.1:8787/axi-audit/report`.

Add your prices (dollars per million tokens, from your provider's page) to get the bill split:

```
python3 -m axi.audit --upstream https://api.openai.com --price-in 0.15 --price-cached 0.015 --price-out 0.60 --save audit.json
```

## What it does to a call

Nothing to its content. The method, path, query, body and every header reach the upstream as your agent sent them, except `Host` (the upstream's own) and `Accept-Encoding`, which is set to `identity` so that the usage numbers in the reply can be read. The reply (status, headers, body, a stream chunk by chunk) goes back as the upstream sent it. Your key goes to the upstream you named and nowhere else; it is never printed and never written. The proxy listens on `127.0.0.1` only (a wider address needs `--allow-remote`, because it has no sign-in of its own) and checks the upstream's certificate like any client. Tests with a fake API server check these points byte for byte, including a stream that must arrive while the upstream is still producing it.

## What it reads

The usage numbers the API itself returns, whole or streamed: OpenAI chat and responses, Anthropic messages (cache reads and writes counted in the prompt), Gemini (its own route and the compatible one), Ollama, and servers that copy these shapes (vLLM, SGLang, LM Studio). From each request it keeps sizes, and one comparison: how much of the start of the request is identical, message for message, to the previous request of the same *thread*, a series of calls whose messages begin with the same text. Message text is not stored, and the saved file holds numbers and sizes only.

## What it prints

```
AXI audit: what your traffic shows (84 calls, watched 10.0 minutes)
  Calls with a message list: 84; other routes: 2; failed (status 400 or more, or no answer): 0. Every call was passed on unchanged.
  Tokens, as the API counted them on 84 calls: prompt <n> (of which cached <n>, <p> %), reply <n>.
  History re-sent: at least <p> % of the request text you sent was text that the previous call of its thread had already carried (about <n> of the prompt tokens).
  Threads (calls whose messages start with the same text): 3. The longest:
    thread 1: 52 calls, prompt <a> -> <b> tokens (<+n> a call), <p> % of the last request was in the one before
  Prompt growth: a median of <+n> tokens a call across the 3 threads with 3 or more counted calls.
  Bill at the prices you gave (dollars per million tokens: input ..., cached ..., output ...):
    uncached input $... (..%), cached reads $... (..%), output $... (..%), total $...
    about $... of the input bill paid for text that was in the previous call of its thread too.
```

(The shape only; the placeholders stand for your own numbers. The tests print this report from fake servers, so nothing here is a result.)

How to read it. *Prompt growth* is the tokens each call adds to the prompt: a kept chat adds about what the last turn and reply held, a prompt rebuilt each call adds nothing. *History re-sent* is a floor: only text identical in place to the previous request counts. The *cached share* and the bill split show how much of the money goes to reading history again; for comparison, a Berkeley paper on agent harness costs (arXiv 2611.12122) reports the cache-read share of cost growing from 13 % and 30 % to 53 % and 73 % as context grows, and [`COST_PRICE_SWEEP.md`](COST_PRICE_SWEEP.md) prices one 400-step job at every cached-input price.

## What it measures and what it leaves to the next step

It measures your traffic. It does not say what any other design would cost on your job, because that depends on whether the job's state is something the host can hold exactly. The next step answers that on your own endpoint: [`python3 -m axi.compare_live`](RUN_ON_YOUR_ENDPOINT.md) runs one job both ways, a kept chat and the state held on the host with the prompt rebuilt each step, and counts the tokens, the exact steps and the correct jobs per hour of your server.

Limits worth knowing. A thread is found by its shared start, so two sessions that begin with the same text and take turns are told apart by how their requests grow, and an agent that rewrites its history mid-way can look like a new thread. A streamed call needs the API to send its usage numbers (for OpenAI add `stream_options={"include_usage": true}`); a call without them is counted and flagged, and its tokens are left out of the totals. Prices are the ones you give; nothing is looked up. Plain and streamed (server-sent events) calls are passed on; a WebSocket route is not. A call that only counts tokens (`count_tokens`, `countTokens`) is passed on and not counted as a turn.
