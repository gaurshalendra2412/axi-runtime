"""Test 54, a forced stop immediately before and immediately after the commit (docs/FORCED_STOP_TEST.md). CPU only, no model called, no key. Linux (SIGKILL).

  1. the host loop runs in its OWN PROCESS and the parent kills it with SIGKILL while it is blocked immediately before the commit (the new file is complete and not yet moved into
     place; for the journal, after the INSERT and before COMMIT) or immediately after the commit returned (before anything is acknowledged); a fresh process reads what is on disk;
  2. on every 100th step and the last one (the page's run is all 400): both hosts, the file of `AxiState.save` and a plain indexed SQLite journal (WAL, synchronous=FULL), recover the
     previous revision after a kill before the commit and the new one after a kill after it; the held list is the true list at every step to step 400 once the message that was
     never acknowledged is delivered again; the final list and the prompt sent at every step afterwards are those of the run that never stopped;
  3. the controls (not killed, acknowledged) recover the new revision;
  4. the figures on the page are the ones in docs/results/forced_stop.json, which the full run wrote.
What it does NOT show: a power cut or a disk fault (a killed process leaves the operating system's cache intact), Windows, a live model after the restart, or any job but the 400-turn
stream of Test 23."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from axi.experiments import forced_stop as S

RESULT = os.path.join(HERE, "..", "..", "docs", "results", "forced_stop.json")
PAGE = os.path.join(HERE, "..", "..", "docs", "FORCED_STOP_TEST.md")


def test_both_hosts_recover_the_right_revision_after_a_sigkill_before_and_after_the_commit():
    out = S.measure(every=100, control_every=100, workers=2)
    for system in ("axi", "sqlite"):
        for point in ("before", "after"):
            s = out[system][point]; n = s["runs"]
            assert n == 5 and s["errors"] == 0 and s["killed_by_sigkill"] == n, (system, point, s)
            assert s["recovered_the_expected_revision"] == n and s["final_same_as_uninterrupted"] == n, (system, point, s)
        b = out[system]["before"]; assert b["held_true_at_every_step_to_the_end"] == 5 and b["prompts_same_at_every_step_to_the_end"] == 5
        a = out[system]["after"]
        assert a["held_true_at_every_step_after_redelivery"] == 5 and a["prompts_same_after_redelivery"] == 5, a
        assert a["no_redelivery_held_true"] == 5 and a["no_redelivery_prompts_same"] == 5 and a["no_redelivery_final_same"] == 5, a
        c = out[system]["control_not_killed"]
        assert c["acknowledged"] == c["runs"] and c["recovered_the_expected_revision"] == c["runs"] and c["final_same_as_uninterrupted"] == c["runs"], c
    assert out["axi"]["before"]["orphan_tmp_file_left_unread"] == 5         # the complete new file was on disk, was not the file, and was never read


def test_the_host_file_does_not_grow_with_the_steps_and_the_journal_does():
    out = S.measure(every=399, control_every=399, workers=2)
    assert out["axi"]["whole_run_of_400_steps"]["bytes"] < 4000 < out["sqlite"]["whole_run_of_400_steps"]["bytes"]


def test_the_page_quotes_the_saved_result():
    r = json.load(open(RESULT)); page = open(PAGE, encoding="utf-8").read(); n = S.N
    for system in ("axi", "sqlite"):
        for point in ("before", "after"):
            s = r[system][point]
            assert s["runs"] == n and s["errors"] == 0 and s["killed_by_sigkill"] == n and s["recovered_the_expected_revision"] == n and s["final_same_as_uninterrupted"] == n, (system, point)
        b = r[system]["before"]; assert b["held_true_at_every_step_to_the_end"] == n and b["prompts_same_at_every_step_to_the_end"] == n
        a = r[system]["after"]; assert a["held_true_at_every_step_after_redelivery"] == n and a["prompts_same_after_redelivery"] == n
        assert a["no_redelivery_held_true"] == n and a["no_redelivery_prompts_same"] == n and a["no_redelivery_final_same"] == n
        c = r[system]["control_not_killed"]; assert c["acknowledged"] == c["runs"]
    for token in (f"{r['axi']['whole_run_of_400_steps']['bytes']:,}", f"{r['sqlite']['whole_run_of_400_steps']['bytes']:,}",
                  f"{r['axi']['whole_run_of_400_steps']['write_ms_mean']:.2f}", f"{r['sqlite']['whole_run_of_400_steps']['write_ms_mean']:.2f}",
                  f"{r['axi']['before']['recover_ms_median']:.2f}", f"{r['sqlite']['before']['recover_ms_median_last_20_steps']:.1f}"):
        assert token in page, token


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
