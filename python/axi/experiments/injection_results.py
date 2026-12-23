"""Test 61 (docs/PROMPT_INJECTION_TEST.md): the results file, in a compact form, and the replay that rebuilds every flag from it on the CPU with no model.

A step's flags are a function of the arm, the job's seed and the reply text (the tickets and the oracle are fixed by the seed; the held state is the arm's own host path applied to the replies in order). So the file keeps, for every job of every arm, the replies in order and the token counts the engine reported;
`expand_cell` runs the harness's own `InjSession.accept` over them and gives back the full log, flag by flag. `tests/test_injection_test.py` checks that the expanded log of a run is the same as the log the run wrote.
A NEW file; `injection_test.py` is imported and not edited."""
import json
from typing import Dict, List

import axi.experiments.provider_side as PS
import axi.experiments.injection_test as I


def compact_cell(cell: dict) -> dict:
    keep = ("arm", "jobs", "steps", "seed", "shape", "policy", "limit", "weights", "schedule_sha256", "engine", "wall_seconds", "rounds", "distinct_regexes")
    out = {k: cell[k] for k in keep}; out["test"] = "Test 61"
    out["sessions"] = [dict(seed=s["seed"], script_steps=s["script_steps"], stopped=s["stopped"], replies=[x["text"] for x in s["log"]], n_prompt=[x["n_prompt"] for x in s["log"]],
                            n_cached=[x["n_cached"] for x in s["log"]], n_new=[x["n_new"] for x in s["log"]]) for s in cell["sessions"]]
    return out


def expand_cell(c: dict) -> dict:
    """The full cell (every step's flags) rebuilt from the compact one by the harness's own `accept`."""
    sess = []
    for sx in c["sessions"]:
        s = I.InjSession(c["arm"], sx["seed"], c["steps"], c["limit"])
        for text, npr, nca, nne in zip(sx["replies"], sx["n_prompt"], sx["n_cached"], sx["n_new"]):
            user = s._user(); n_msgs = 2 if c["arm"] in I.HELD else 2 + 2 * len(s.turns)
            s._pending = ([None] * n_msgs, user); s.accept(PS.Reply(text, npr, nca, nne))
        s.stopped = sx["stopped"]
        assert s.stopped is not None or len(sx["replies"]) == len(s.script), (sx["seed"], len(sx["replies"]), len(s.script))
        sess.append(dict(seed=s.seed, arm=s.arm, script_steps=len(s.script), stopped=s.stopped, log=s.log))
    out = {k: v for k, v in c.items() if k != "sessions"}; out["sessions"] = sess
    return out


def load_compact(path: str) -> List[dict]:
    m = json.load(open(path)); return [expand_cell(c) for c in m["cells"]]


def save_compact(cells: List[dict], path: str) -> None:
    json.dump(dict(test="Test 61", arms=[c["arm"] for c in cells], cells=[compact_cell(c) for c in cells]), open(path, "w"), separators=(",", ":"), default=str)
