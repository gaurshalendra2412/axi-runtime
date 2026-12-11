# Run the Test 23 job on your own endpoint

AXI is a host-side layer for the companies that run models, and developers can already use it in their own projects. The architecture is Rajnish Choubey's. This page is the shortest way to see what it does to a job on your own model and your own server: one command, the kept chat and AXI side by side, counted by your server.

## The command

```
git clone https://github.com/gaurshalendra2412/axi-runtime
cd axi-runtime/python
python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <your model id>
```

`--base-url` is any server with the OpenAI chat route: vLLM, SGLang, Ollama, LM Studio, or a hosted service (then `--key-env NAME` names the environment variable that holds the key; it is sent as a header and never printed or written). Standard library only; `axi/easy.py` is used as it is. `--steps` sets the length (default 40, up to 400), `--save results.json` writes the per-step numbers of both arms.

To put a load on a serving stack, add `--sessions N`: each arm then runs N independent copies of the job at once (copy `i` uses the stream of seed + `i`), the kept-chat copies first and the AXI copies after, so a cache or queue gauge on the server has something to show while each arm runs. For example `--sessions 32 --steps 60`.

## What runs

One stream of messages from `docs/GEMINI_FUZZY_TEST.md` (Test 23): an events desk's list, facts arriving as ordinary sentences with corrections, loose references and a paragraph of office chatter around each, and a question every tenth turn from the 20th. A script writes the messages from a hidden true list, so every step is marked by an exact match with that list, never by another model's opinion. Both arms get the same stream, the same chatter and the same model at temperature 0.

- **Kept chat**: the system text and every turn and reply kept and re-sent; each reply is applied as it comes.
- **AXI**: the host holds the exact list and shows it at every step; the model proposes one change; a check admits or refuses it; nothing is kept in the chat.

## What it prints

For each arm: steps where the held list is exactly the true list, questions answered right, model calls, the prompt and reply tokens of every step as your server counted them (`usage` in each response), the prompt at the last step, and prompt plus reply tokens per exact step. When the server reports cached tokens it also prints computed tokens per exact step (prompt minus cached plus reply), the figure Test 23 and the [price sweep](COST_PRICE_SWEEP.md) use. It also prints each arm's wall time, exact steps per minute and call latency (p50 and p95). A server that returns no usage numbers gets characters divided by 4, and the printout says so.

## Three levels of evidence, and which command gives each

| Run | What it measures | Needs |
|---|---|---|
| `python3 -m axi.demo` (replay) | the host loop on the 400 recorded replies of Test 23, rebuilt step by step | no model, no key, about 2 seconds |
| `python3 -m axi.compare_live` (this page) | both arms live on your model: exact steps, questions, tokens your server counted | one endpoint |
| your own serving benchmark | throughput at a latency target, sessions per GPU, KV-cache occupancy, with this job's per-step prompt sizes as input | your serving stack |

The `--save` file holds the prompt and reply tokens of every step for both arms, which is what a serving benchmark needs to replay the same load.

## Your numbers

Send the printed table or the saved file to gaur.shalendra2412@gmail.com or open an issue on the repository. Results from other people's hardware go into `docs/` as they came, with the name of whoever ran them if they wish.
