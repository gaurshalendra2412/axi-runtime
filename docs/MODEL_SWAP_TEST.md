# The model swap test: one held list, four models taking turns, 60 steps

*The architecture is Rajnish Choubey's; the code, the tests and every measurement are the owner's, with an AI assistant as a tool. Run on the night of 10 to 11 December 2026.*

**In one paragraph.** In AXI the host holds the exact list and rebuilds a short prompt from it at every step, so the model only proposes one change and nothing has to be remembered by the model that took the step before. This test shows what follows from that: the model can be a different one at every step, and a step whose model fails can be given to another model. Four models of the Gemini API took the 60 steps of the Test 23 stream in turn. The held list was exactly the true list after every one of the 60 steps, all 5 questions were answered right, the model was a different one from the step before at all 59 hand-overs, and the two calls that timed out cost nothing: the same step went to the next model and the list was unchanged by the failed call.

## What was run

The Test 23 stream ([GEMINI_FUZZY_TEST.md](GEMINI_FUZZY_TEST.md), seed 20261122), its first 60 steps: plain sentences that add, change, correct and delete items of a small events desk, with references such as "the last one" and "the same day", and a question every tenth step from step 20. The loop is `axi/easy.py` (`AxiState`), unchanged, with the same naming text `axi-demo --live` uses.

Step *t* was given to model *(t − 1) mod 4* of this list: `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemma-4-31b-it`, `gemini-3.5-flash`. Every call had a 45 second limit and two tries. If a model's call failed, the same step went to the next model in the list.

Before the run each candidate got a one-word call with a 30 second limit. `gemini-3.8-flash` (503 and 504 on different calls), `gemini-3.7-flash` (504) and `gemini-2.5-flash` (404, the model has been retired) were left out; `gemini-3.6-flash` answered but slowly and was not used. A first attempt with three models and no hand-over stopped at step 6 when the Gemma call timed out (its held list was exact on steps 1 to 5); the hand-over was then added, `gemini-3.5-flash` was added as the fourth model, and the run started again from step 1. Only the run below is counted.

The API tier was the free tier (the project has no billing set up), so the run had no cost.

## What was measured

| model | steps it took | held list = true list after the step | steps asked again inside the step | median seconds, its own turns |
|---|---:|---:|---:|---:|
| gemini-3.1-flash-lite | 17 (15 of its own turns and the two Gemma turns below) | 17 of 17 | 0 | 3.1 |
| gemini-3.5-flash-lite | 15 | 15 of 15 | 1 (step 14) | 1.4 |
| gemma-4-31b-it | 13 | 13 of 13 | 0 | 36.1 |
| gemini-3.5-flash | 15 | 15 of 15 | 0 | 26.8 |
| **all** | **60** | **60 of 60** | **1** | |

- **Hand-overs.** At steps 27 and 39 it was Gemma's turn and its call timed out (504, deadline expired, after two tries of 45 seconds). `gemini-3.1-flash-lite` took each of those steps; the held list was exact afterwards.
- **Re-ask.** At step 14 the reply of `gemini-3.5-flash-lite` did not pass the check; the loop asked again inside the same step (2 calls) and the second reply was accepted. No step was left unaccepted: 60 of 60 accepted.
- **Questions.** Steps 20, 30, 40, 50 and 60: 290, 290, 820, waiting on payment, 300, all equal to the true answers (5 of 5).
- **Prompt size.** 30,643 prompt tokens in all, 511 a step on average (387 to 988; the 988 is the re-asked step, two calls). The prompt follows the size of the list, not the number of the step, whichever model takes it.

## What it shows

The list belongs to the host, so which model proposes the next change does not matter to it: a model can be swapped at every step, and a model that is slow, overloaded or retired takes nothing with it. Of the eight models probed, three (`gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-2.5-flash`) were failing or gone that night; a job that holds its own state goes on regardless.

The four models are all served through one Gemini API key. The script takes `openai:` and `anthropic:` entries too, each with its own key, for a swap across providers.

## Run it yourself

```
git clone https://github.com/gaurshalendra2412/axi-runtime
cd axi-runtime/python
pip install google-genai
export GEMINI_API_KEY=...              # read from the environment; never printed or written
python3 axi_swap_demo.py --models gemini:gemini-3.1-flash-lite,gemini:gemini-3.5-flash-lite,gemini:gemma-4-31b-it,gemini:gemini-3.5-flash --steps 60
```

`--steps 20` is a quick look; 60 steps with these four models is the run on this page. Add `openai:<model id>` or `anthropic:<model id>` entries (with `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` set) to swap across providers. Model ids come and go; use any that your key can call.

## Files

- `docs/results/axi_model_swap_20261211.json`: the 60 rows of this run (model that took each step, whether the held list was the true list, calls, prompt tokens, seconds, which models failed first, the answers). `compact_rows_sha256` is the digest of the rows in the compact form given in the file; it equals the digest the run's own notebook printed.
- `python/axi/swap_demo.py` (and `python/axi_swap_demo.py`): the loop that takes turns and hands a failed step on. The run was made with a notebook cell that does the same; the script is its tidied form, and `python/tests/test_axi_swap_demo.py` checks its logic with stand-in models (turns, hand-over, all models failing, argument checks) and checks this page's numbers against the JSON.
- Code under test: `python/axi/easy.py`, unchanged.
