"""Test 53, the held list across a restart (docs/RESTART_TEST.md). CPU only, no model called, no key.

  1. a saved list is a checksum line and the JSON; the list loads back the same, in the same order, so the next prompt is the same;
  2. a file written before the checksum existed (the JSON alone) still loads, and the next save gives it a checksum line;
  3. a file that was changed or cut after it was written is refused (SavedStateError), never loaded as a different list;
  4. THE RESTART RUN, on every 20th cut point and the last one (the page's run is all 400): the saved 400 real replies of Gemini 3.8 Flash go through the loop, the host is
     stopped and brought back from the file (clean stop, and a death in the middle of a write), and the held list is the true list at every step, the final list and the
     list at every step equal to the uninterrupted run's, and the prompt sent at every step after the restart is the same, byte for byte;
  5. 3,000 single-bit flips of the saved file: none loads as a different list; the same flips on the old form (JSON alone) are the page's control;
  6. the figures on the page are the ones in docs/results/restart_recovery.json, which the full run wrote.
What it does NOT show: a live model after a restart (the message delivered again may get another reply; the gate decides either way), a power cut or a disk fault (the file is
written whole and moved into place, and the host is stopped inside the process), or any job but the 400-turn stream of Test 23."""
import json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.easy import AxiState, SavedStateError
from axi.experiments import restart_recovery as R

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "restart_recovery.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "RESTART_TEST.md")


def scripted(replies):
    it = iter(replies); return lambda msgs: next(it)


def add(name, **facts): return json.dumps({"ops": [{"op": "add", "name": name, "fields": facts}]})


def small(tmp):
    h = AxiState(scripted([add("A", x=1), add("B", x=2, y="z")])); h.step("1"); h.step("2"); p = os.path.join(tmp, "list.json"); h.save(p); return h, p


def test_a_saved_list_is_a_checksum_line_and_the_json_and_loads_back_the_same():
    with tempfile.TemporaryDirectory() as d:
        h, p = small(d); raw = open(p, "rb").read(); head, body = raw.split(b"\n", 1)
        assert len(head) == 64 and re.fullmatch(rb"[0-9a-f]{64}", head) and json.loads(body) == h.state
        g = AxiState.load(p, scripted([])); assert g.state == h.state and list(g.state) == ["A", "B"] and g.state_text() == h.state_text()


def test_a_file_from_before_the_checksum_still_loads_and_the_next_save_adds_the_line():
    with tempfile.TemporaryDirectory() as d:
        h, p = small(d)
        with open(p, "w", encoding="utf-8") as f: f.write(h.to_json())                    # the old form: the JSON alone
        g = AxiState.load(p, scripted([])); assert g.state == h.state
        g.save(p); assert re.fullmatch(rb"[0-9a-f]{64}", open(p, "rb").read().split(b"\n", 1)[0]); assert AxiState.load(p, scripted([])).state == h.state


def test_a_changed_or_cut_file_is_refused():
    with tempfile.TemporaryDirectory() as d:
        h, p = small(d); good = open(p, "rb").read()
        def refused(blob):
            open(p, "wb").write(blob)
            try: AxiState.load(p, scripted([]))
            except SavedStateError: return True
            return False
        assert refused(good[: len(good) // 2]) and refused(b"") and refused(good[:-1]) and refused(good.replace(b'"x": 1', b'"x": 7'))
        assert refused(good[:10] + bytes([good[10] ^ 1]) + good[11:])                       # one bit in the checksum line
        assert refused(good.split(b"\n", 1)[1][:-1])                                        # the old form, cut: not valid JSON
        assert not refused(good)


def test_the_saved_run_is_the_true_list_at_every_step_after_a_restart():
    out = R.measure(every=20, flips=0)
    assert out["ref_exact"] == 400 and out["ref_questions_right"] == [39, 39]
    for mode in ("between", "midwrite"):
        m = out[mode]; n = m["runs"]; assert n == 21
        for k in ("held_list_true_at_every_step", "same_final_as_uninterrupted", "same_state_every_step", "same_prompt_every_step_after_restart"): assert m[k] == n, (mode, k)
    assert out["midwrite"]["loaded_previous_commit"] == out["midwrite"]["runs"]            # the half-written file was never read: the previous commit was there, whole


def test_no_single_bit_flip_of_the_saved_file_loads_as_a_different_list():
    with tempfile.TemporaryDirectory() as d:
        ref = R.run(d); p = os.path.join(d, "held.json"); good = open(p, "rb").read(); truth = R._clean(ref["stream_live"])
        new = R.damage(p, good, truth, flips=3000); assert new["truncated_half"] == new["empty"] == "refused"
        assert new["single_bit_flips"] == {"refused": 3000}
        old = R.damage(p, good.split(b"\n", 1)[1], truth, flips=3000)                       # the control: the same list without the checksum line
        assert old["single_bit_flips"].get("silently_different", 0) > 1000 and sum(old["single_bit_flips"].values()) == 3000


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read()
    assert r["ref_exact"] == 400 and r["ref_questions_right"] == [39, 39]
    for mode in ("between", "midwrite"):
        m = r[mode]; assert m["runs"] == 400 and all(m[k] == 400 for k in ("held_list_true_at_every_step", "same_final_as_uninterrupted", "same_state_every_step", "same_prompt_every_step_after_restart"))
    assert r["midwrite"]["loaded_previous_commit"] == 400
    assert r["damage_with_checksum_line"]["single_bit_flips"] == {"refused": 3000}
    o = r["damage_old_form_no_checksum"]["single_bit_flips"]; assert sum(o.values()) == 3000
    for token in (f"{o['silently_different']:,}", f"{o['refused']:,}", f"{o['same']}", f"{r['save_ms_mean']:.2f}", f"{r['load_ms_mean']:.2f}", f"{r['final_file_bytes']:,}", f"{r['bytes_mean']:,.0f}"):
        assert token in page, token


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
