"""Test 53: the held list across a restart, on the CPU, no model called.

The 400 saved real replies of Gemini 3.8 Flash (Test 23) go through axi/easy.py exactly as `axi-demo` does. The host saves its list after every step (AxiState.save:
written whole with a checksum line, then moved into place). We stop the host at every possible step and bring it back from the file:
  between : the host stops cleanly between two steps and is restarted from the file.
  midwrite: the host has applied step c in memory, dies in the middle of writing the file (half the bytes in the .tmp file, no move into place), is restarted
            from the file, and step c is delivered again.
After each restart the job continues to step 400. For every run we compare the held list with the true list at every step, and the prompt sent at every step with the
prompt of the run that never stopped. We time the saves and loads. Then the saved file is damaged (cut, emptied, 3,000 single-bit flips, fixed seed), once as a file
with its checksum line and once as the same list in the old form (the JSON alone, as files were written before the checksum), and each damaged file is loaded.

    PYTHONPATH=python python3 -m axi.experiments.restart_recovery --out docs/results/restart_recovery.json        # all 400 cut points in both modes, about 2 minutes
"""
import argparse, hashlib, json, os, random, statistics, sys, tempfile, time

from axi.easy import AxiState, SavedStateError
from axi.experiments import gemini_fuzzy as F
from axi.demo import SAVED, _clean

D = json.load(open(SAVED)); ROWS = D["A"]["rows"]; N = len(ROWS)
ABOUT = "the bookings of a small events desk"
FLIPS, FLIP_SEED = 3000, 20261207


class Chat:
    """Replays the saved reply of step `cur`; keeps the size and sha1 of every prompt it was sent."""
    def __init__(self): self.cur = 0; self.sent = {}
    def __call__(self, messages):
        blob = json.dumps(messages, sort_keys=True)
        self.sent[self.cur] = (len(blob), hashlib.sha1(blob.encode()).hexdigest())
        return ROWS[self.cur]["text"]


def make(chat, path, load=False):
    return AxiState.load(path, chat, about=ABOUT, max_reasks=0) if load else AxiState(chat, about=ABOUT, max_reasks=0)


def handle(desk, st):
    if st["kind"] == "query": return F.norm_answer(desk.ask(st["message"]).answer) == F.norm_answer(st["answer"])
    desk.step(st["message"]); return True


def run(workdir, cut=None, mode=None, timing=None):
    path = os.path.join(workdir, "held.json")
    for p in (path, path + ".tmp"):
        if os.path.exists(p): os.remove(p)
    stream = F.make_stream(F.SEED); chat = Chat(); desk = make(chat, path); desk.save(path)
    res = dict(exact=0, qok=0, nq=0, states=[], loaded_prev_ok=None, restart_at=None)
    for i in range(N):
        st, _ = stream.next(); chat.cur = i
        if mode == "between" and i == cut:
            t = time.perf_counter(); desk = make(chat, path, load=True); res["restart_at"] = i
            if timing is not None: timing["load"].append(time.perf_counter() - t)
        if st["kind"] == "query": res["nq"] += 1
        ok = handle(desk, st); res["qok"] += int(ok and st["kind"] == "query")
        if mode == "midwrite" and i == cut:
            prev = res["states"][-1] if res["states"] else {}
            data = desk.file_text()
            with open(path + ".tmp", "w", encoding="utf-8", newline="") as f: f.write(data[: len(data) // 2])   # the process dies here: nothing is moved into place
            desk = make(chat, path, load=True); res["restart_at"] = i
            res["loaded_prev_ok"] = (_clean(desk.state) == _clean(prev))                                         # the new commit was lost whole, the old one is intact
            chat.cur = i; handle(desk, st)                                                                        # the same message is delivered again
        res["exact"] += int(_clean(desk.state) == _clean(stream.live)); res["states"].append(desk.state)
        t = time.perf_counter(); desk.save(path)
        if timing is not None: timing["save"].append(time.perf_counter() - t); timing["bytes"].append(os.path.getsize(path))
    res["sent"] = chat.sent; res["final"] = desk.state; res["stream_live"] = stream.live
    return res


def damage(path, good: bytes, truth, flips=FLIPS, seed=FLIP_SEED):
    """Load `good` after cutting it, emptying it and flipping one bit at a time. -> dict of how each damaged file was read."""
    def try_load(blob):
        with open(path, "wb") as f: f.write(blob)
        try: s = AxiState.load(path, Chat(), about=ABOUT, max_reasks=0)
        except SavedStateError: return "refused"
        except Exception as e: return "error:" + type(e).__name__          # should not happen: kept so that it would show
        return "same" if _clean(s.state) == truth else "silently_different"
    out = dict(truncated_half=try_load(good[: len(good) // 2]), empty=try_load(b""))
    rng = random.Random(seed); kinds = {}
    for _ in range(flips):
        b = bytearray(good); b[rng.randrange(len(b))] ^= 1 << rng.randrange(8); k = try_load(bytes(b)); kinds[k] = kinds.get(k, 0) + 1
    out["single_bit_flips"] = dict(sorted(kinds.items())); out["flips"] = flips
    return out


def cut_points(every):
    cs = list(range(0, N, every))
    return cs + ([N - 1] if cs[-1] != N - 1 else [])


def measure(every=1, flips=FLIPS):
    out = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("RESTART_TMP")) as wd:
        timing = dict(save=[], load=[], bytes=[]); t0 = time.perf_counter()
        ref = run(wd, timing=timing); out["ref_seconds"] = time.perf_counter() - t0
        out["ref_exact"] = ref["exact"]; out["ref_questions_right"] = [ref["qok"], ref["nq"]]
        out["save_ms_mean"] = 1000 * statistics.mean(timing["save"]); out["save_ms_max"] = 1000 * max(timing["save"])
        out["bytes_min"], out["bytes_mean"], out["bytes_max"] = min(timing["bytes"]), statistics.mean(timing["bytes"]), max(timing["bytes"])
        out["prompt_json_chars_mean"] = statistics.mean(ref["sent"][i][0] for i in range(N) if i in ref["sent"])
        out["mean_prompt_tokens_saved_real"] = statistics.mean(r["prompt_tokens"] for r in ROWS)
        for mode in ("between", "midwrite"):
            runs = all_exact = same_prompts = same_final = same_states = prev_ok = 0; loads = []; t1 = time.perf_counter()
            tm = dict(save=[], load=loads, bytes=[])
            for c in cut_points(every):
                r = run(wd, cut=c, mode=mode, timing=tm if mode == "between" else None); runs += 1
                all_exact += int(r["exact"] == N)
                same_final += int(_clean(r["final"]) == _clean(ref["final"]))
                same_states += int(all(_clean(a) == _clean(b) for a, b in zip(r["states"], ref["states"])))
                same_prompts += int(all(r["sent"][i] == ref["sent"][i] for i in range(c, N) if i in ref["sent"]))
                prev_ok += int(bool(r["loaded_prev_ok"])) if mode == "midwrite" else 0
            out[mode] = dict(runs=runs, held_list_true_at_every_step=all_exact, same_final_as_uninterrupted=same_final, same_state_every_step=same_states,
                             same_prompt_every_step_after_restart=same_prompts, loaded_previous_commit=prev_ok, seconds=time.perf_counter() - t1)
            if mode == "between": out["load_ms_mean"] = 1000 * statistics.mean(loads); out["load_ms_max"] = 1000 * max(loads)
        path = os.path.join(wd, "held.json"); good = open(path, "rb").read(); truth = _clean(ref["stream_live"])
        out["final_file_bytes"] = len(good)
        out["damage_with_checksum_line"] = damage(path, good, truth, flips)
        old_form = good.split(b"\n", 1)[1]                                             # the same list as the JSON alone: how files were written before the checksum
        out["old_form_file_bytes"] = len(old_form)
        out["damage_old_form_no_checksum"] = damage(path, old_form, truth, flips)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--every", type=int, default=1); a = ap.parse_args(argv)
    out = measure(a.every); text = json.dumps(out, indent=1, default=str); print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f: f.write(text + "\n")


if __name__ == "__main__":
    main()
