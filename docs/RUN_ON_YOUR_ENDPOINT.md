# Run the Test 23 job on your own endpoint

AXI is a host-side layer for the companies that run models, and developers can already use it in their own projects. The architecture is Rajnish Choubey's. This page is the shortest way to see what it does to a job on your own model and your own server: one command, the kept chat and AXI side by side, counted by your server.

## The command

```
pip install axi-runtime
python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <your model id>
```

The package has no dependencies and carries the saved job, so nothing else is needed. From a clone of the repository, run the same module from `python/`:

```
git clone https://github.com/gaurshalendra2412/axi-runtime
cd axi-runtime/python
python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <your model id>
```

`--base-url` is any server with the OpenAI chat route: vLLM, SGLang, Ollama, LM Studio, or a hosted service (then `--key-env NAME` names the environment variable that holds the key; it is sent as a header and never printed or written). Standard library only; `axi/easy.py` is used as it is. `--steps` sets the length (default 40, up to 400), `--save results.json` writes the per-step numbers of both arms.

To put a load on a serving stack, add `--sessions N`: each arm then runs N independent copies of the job at once (copy `i` uses the stream of seed + `i`), the kept-chat copies first and the AXI copies after, so a cache or queue gauge on the server has something to show while each arm runs. For example `--sessions 32 --steps 60`.

## Correct jobs per hour at a latency target

The question a serving team asks is how many correct jobs an hour the same server finishes at a given step latency. `--sweep` runs both arms at several session counts and `--slo-p95` names the largest count each arm held under a step-latency target:

```
python3 -m axi.compare_live --base-url http://localhost:8000/v1 --model <your model id> --steps 50 --sweep 8,16,32,64 --slo-p95 8 --save sweep.json
```

A step's latency is everything that step took, retries included. A job is correct when all its steps ran and the held list at its last step is the true list. The printout has one row per count and arm (correct jobs, exact steps, exact steps per minute, correct jobs per hour of the server, step p50 and p95), and then, for the target, the largest count under it with the correct jobs per hour there.

Start the server the way you would really run it, with prefix caching on, your KV offload tier if you use one, and your batch limits, and leave those settings the same for both arms: the script only drives the server. The kept chat's prompt grows by about 500 tokens a step (about 25,000 at step 50 and 100,000 at step 200 in Test 23), so choose `--steps` by the model's context window; a kept chat that passes it stops, and the printout says so.

While each arm runs, the script reads the server's own Prometheus page (`<scheme>://<host>/metrics` by default, `--metrics URL` for another address, `--metrics off` to skip it; no key is sent to it) every two seconds, and prints the highest value of each cache, queue and offload gauge, the increase of each counter and the prefix-cache hit rate, for the largest count; `--save` writes them for every count. On vLLM that includes the KV-cache usage, the waiting queue, preemptions and, where the server has them, the CPU offload tier's gauges.

## What runs

One stream of messages from `docs/GEMINI_FUZZY_TEST.md` (Test 23): an events desk's list, facts arriving as ordinary sentences with corrections, loose references and a paragraph of office chatter around each, and a question every tenth turn from the 20th. A script writes the messages from a hidden true list, so every step is marked by an exact match with that list, never by another model's opinion. Both arms get the same stream, the same chatter and the same model at temperature 0.

- **Kept chat**: the system text and every turn and reply kept and re-sent; each reply is applied as it comes.
- **AXI**: the host holds the exact list and shows it at every step; the model proposes one change; a check admits or refuses it; nothing is kept in the chat.

## What it prints

For each arm: steps where the held list is exactly the true list, questions answered right, model calls, the prompt and reply tokens of every step as your server counted them (`usage` in each response), the prompt at the last step, and prompt plus reply tokens per exact step. When the server reports cached tokens it also prints computed tokens per exact step (prompt minus cached plus reply), the figure Test 23 and the [price sweep](COST_PRICE_SWEEP.md) use. It also prints each arm's wall time, exact steps per minute, call latency and step latency (p50 and p95), the correct jobs and the correct jobs per hour of the server. A server that returns no usage numbers gets characters divided by 4, and the printout says so.

## Three levels of evidence, and which command gives each

| Run | What it measures | Needs |
|---|---|---|
| `python3 -m axi.demo` (replay) | the host loop on the 400 recorded replies of Test 23, rebuilt step by step | no model, no key, about 2 seconds |
| `python3 -m axi.compare_live` (this page) | both arms live on your model: exact steps, questions, tokens your server counted, and with `--sweep` the correct jobs per hour at a step-latency target and the server's own cache gauges | one endpoint |
| your own serving benchmark | your traffic mix, your GPUs and your latency targets, with this job's per-step prompt sizes as input | your serving stack |

The `--save` file holds the prompt and reply tokens of every step for both arms, which is what a serving benchmark needs to replay the same load.

## Your numbers

Send the printed table or the saved file to gaur.shalendra2412@gmail.com or open an issue on the repository. Results from other people's hardware go into `docs/` as they came, with the name of whoever ran them if they wish.
