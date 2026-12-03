# Reproductions by other people

AXI is a layer on the host side, for the company that runs the model; the model is unchanged. The architecture is by Rajnish Choubey; the tests and measurements were built and run by Shalendra Gaur, with an AI assistant as a tool.

This page lists runs of AXI's saved results or test pages by people other than the owner, in the order they arrive, with what they got. Nothing is listed unless the person agreed to it.

| Date | Who (as they agreed to be listed) | What they ran | Matched the published figures? |
|---|---|---|---|
| (none yet) | | | |

## How to add yours (about a minute, no key, no GPU)
```
git clone https://github.com/gaurshalendra2412/axi-runtime
cd axi-runtime/python
python3 quickstart_replay.py
```
It recomputes, from the saved replies and the repository's own code, the figures of the 4,000-step Gemini 3.8 Flash run and ends with "matches the published figures: yes" or says which line differs. Then open a [reproduction report](https://github.com/gaurshalendra2412/axi-runtime/issues/new?template=reproduction_report.md) with what it printed. A run on your own workload is described in [`AXI_PILOT_OFFER.md`](AXI_PILOT_OFFER.md).
