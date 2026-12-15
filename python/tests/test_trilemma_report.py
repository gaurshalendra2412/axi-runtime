"""The report and the chart of docs/TRILEMMA_SQLITE_TEST.md, and the Kaggle script that makes them, checked on traces made with the mock backend (no model, no network,
no GPU; no number here is a result of the benchmark). Checked:
  1. the numbers of the report are the numbers of the trace: prompt, cached and completion tokens summed from the recorded calls by hand, and the counts of
     `measure.summarize`;
  2. the twelve predictions: the text of each is the page's line, and each evaluator reads the number its line names, on built metrics (true, false, and "not run" when
     an arm it needs is absent); the list of what would count against AXI likewise;
  3. the chart is well-formed SVG with the three series in their colours, labelled at the ends without overlap, with the 31,000-token rule drawn when the axis reaches it;
  4. a mock trace is marked MOCK in every output and is never written to the plan page; `splice` replaces the "*Not run yet.*" line and nothing else, and refuses a page
     that already holds a result; the command line works as a script with no PYTHONPATH;
  5. the Kaggle script: the dry run writes its files and a zip, a rerun resumes without writing to the trace, `--report-only` needs a trace, and without two GPUs the
     script stops before it writes anything;
  6. Run 1 (seed 20261213), whose files are kept in docs/: result.json and the chart are the bytes of the Kaggle run (pinned by hash), the report the page holds is the one
     `markdown` makes from that file, and the chart is the one `svg` draws from it."""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import measure, report, run, stream, trace as tr  # noqa: E402
from axi.trilemma.backends import MockBackend  # noqa: E402

PAGE_PATH = os.path.join(ROOT, "docs", "TRILEMMA_SQLITE_TEST.md")
PAGE = open(PAGE_PATH, encoding="utf-8").read()
# The page as it stood before any run: everything above the Result line (pinned by hash in test_trilemma_page.py) and the placeholder. The splice tests work on this,
# because the page itself now holds the result of the run of seed 20261213 and `splice` refuses a page that already holds one.
PRE_RUN = PAGE.split("\n## Result")[0] + "\n## Result\n*Not run yet.*\n"


def write_pre_run(path):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(PRE_RUN)
S = stream.make_stream()
ARMS = list(run.ARM_ORDER)
_cache = {}


def made(backend="mock", steps=None):
    """A finished trace of the three arms on the mock (cached: the run takes a few seconds). `backend` is only the name the header carries."""
    key = (backend, steps)
    if key not in _cache:
        d = tempfile.mkdtemp(prefix="trilemma_report_")
        path = os.path.join(d, "trace.jsonl")
        run.run_all(S, ARMS, tr.Trace(path), lambda name: MockBackend(S), dict(backend=backend, model="mock", constrained=True), max_steps=steps, log=lambda *_: None)
        _cache[key] = (d, path)
    return _cache[key]


def tmpdir():
    return tempfile.mkdtemp(prefix="trilemma_report_out_")


# ---- 1. the numbers
def test_the_numbers_of_the_report_are_those_of_the_trace():
    d, path = made()
    res, md, chart = report.build(path)
    t = tr.Trace(path)
    for name in ARMS:
        x = res["arms"][name]
        calls = [e["reply"] for e in t.queue[name] if e["type"] == "chat" and e["max_tokens"] == 200]          # the step calls (compaction calls ask for 6000)
        comp = [e["reply"] for e in t.queue[name] if e["type"] == "chat" and e["max_tokens"] == 6000]
        assert x["calls"] == len(calls) and x["retries"] == len(calls) - x["steps_run"]
        assert x["prompt_total"] == sum(c["prompt_tokens"] for c in calls) and x["cached_total"] == sum(c["cached_tokens"] for c in calls)
        assert x["completion_total"] == sum(c["completion_tokens"] for c in calls)
        assert x["computed_tokens"] == x["prompt_total"] - x["cached_total"] + x["completion_total"]
        assert x["computed_with_compaction"] == x["computed_tokens"] + sum(c["prompt_tokens"] - c["cached_tokens"] + c["completion_tokens"] for c in comp)
        assert x["cached_share"] == x["cached_total"] / x["prompt_total"]
        assert len(x["compactions"]) == len(comp) == (11 if name == "compacted" else 0)
        recs = [e["record"] for e in sorted((e for e in [json.loads(l) for l in open(path, encoding="utf-8")] if e["type"] == "step" and e["arm"] == name), key=lambda e: e["record"]["step"])]
        s = measure.summarize(recs)
        for k, v in (("exact_steps", s["exact_steps"]), ("committed_bad", s["committed_bad"]), ("false_refusals", s["false_refusals"]), ("reply_ok", s["reply_ok"]),
                     ("first_drift", s["first_drift"]), ("final_rows_off", s["final_rows_off"])):
            assert x[k] == v, (name, k)
        assert len(x["series"]["rows_off"]) == len(x["series"]["prompt"]) == 300
        first = [r["attempts"][0]["prompt_tokens"] for r in recs if r["attempts"]]
        assert x["prompt_mean_first"] == sum(first) / len(first) and x["prompt_last_first"] == first[-1]
    assert res["mock"] is True and res["header"]["seed"] == 20261213 and res["trace_sha256"]
    assert res["paired"]["host_vs_kept"] == {"host_only": 0, "kept_only": 0}           # the mock is exact in every arm, so no step separates two arms


def test_the_table_of_the_markdown_carries_the_same_numbers():
    d, path = made()
    res, md, chart = report.build(path)
    first = [l for l in md.split("\n") if l.startswith("| `exact` steps")][0]
    assert first.count("|") == 5 and all(("%d (" % res["arms"][n]["exact_steps"]) in first for n in ARMS)
    row = [l for l in md.split("\n") if l.startswith("| Prompt tokens, first call")][0]
    assert report.f(res["arms"]["host"]["prompt_mean_first"]) in row and report.f(res["arms"]["kept"]["prompt_last_first"]) in row
    assert "Compactions: made / cut at the cap / equal to the oracle" in md and md.count("| after step |") == 1
    assert md.count("\n| 25 |") == 1 and md.count("\n| 275 |") == 1               # arm 2's compactions are listed after steps 25, 50, ..., 275
    assert "![Rows off the oracle and prompt tokens, by step](img/trilemma-sqlite.svg)" in md


# ---- 2. the predictions and the list against
def arm(**kw):
    m = dict(steps_run=300, stopped_at=None, exact_steps=300, exact_share=1.0, first_drift=None, final_rows_off=0, reply_ok=300, committed_bad=0, false_refusals=0,
             exhausted=0, calls=300, retries=0, parse_failures=0, parse_failure_share=0.0, db_errors=0, gate_refusals=0, would_break={}, violation_steps_by_rule={}, violation_steps=0,
             prompt_mean_first=1000.0, prompt_last_first=1000, prompt_mean_20_40=1000.0, prompt_total=300000, cached_total=0, cached_share=0.0, completion_total=0, computed_tokens=0,
             compactions=[], per_step_computed=[1000] * 300)
    m.update(kw)
    return m


def compactions(n=11, cut=0, off=0):
    return [dict(after_step=25 * (i + 1), prompt_tokens=1, completion_tokens=1, cut=i < cut, rows_off_oracle=1 if i < off else 0, rows_off_db=0, equal_oracle=i >= off, seconds=1) for i in range(n)]


def test_the_twelve_predictions_are_the_pages_lines_and_the_evaluators_read_what_they_name():
    lines = report.predictions_of_page(PAGE)
    assert [n for n, *_ in lines] == list(range(1, 13)) and {t for _, t, _, _ in lines} == {"guard", "claim"} and all(0 < p < 100 for *_, p in lines)
    assert "98 %" in lines[0][2] and "31,000" in lines[1][2] and "11 compactions" in lines[2][2] and "ACCOUNTS" in lines[3][2] and "at least 10 of the 45" in lines[5][2]
    assert "90 %" in lines[6][2] and "1.3 times" in lines[8][2] and "60 %" in lines[9][2] and "uncached prompt plus completion" in lines[10][2] and "later than arm 1's" in lines[11][2]
    ev = lambda **arms: {n: v[0] for n, v in report.evaluate(arms).items()}
    k, c, h = arm(violation_steps=3, committed_bad=20), arm(violation_steps=2, committed_bad=15, compactions=compactions(off=2)), arm(cached_share=0.7, cached_total=1, exact_share=1.0)
    all_ok = ev(kept=k, compacted=c, host=h)
    assert all(all_ok[n] is not None for n in range(1, 13)) and all_ok[1] and all_ok[2] and all_ok[3] and all_ok[4] and all_ok[5] and all_ok[6] and all_ok[7] and all_ok[10]
    # 1: a parse-failure share over 2 % in any arm
    assert ev(kept=k, compacted=c, host=arm(parse_failure_share=0.021))[1] is False and ev(kept=arm(parse_failure_share=0.02))[1] is True
    # 2: arm 1 stopped
    assert ev(kept=arm(stopped_at=201))[2] is False and ev(kept=arm())[2] is True
    # 3: 11 compactions, at most 1 cut (90 % end before the cap)
    assert ev(compacted=arm(compactions=compactions(11, cut=1)))[3] is True and ev(compacted=arm(compactions=compactions(11, cut=2)))[3] is False and ev(compacted=arm(compactions=compactions(10)))[3] is False
    # 4: at least one summary differs from the oracle
    assert ev(compacted=arm(compactions=compactions(off=0)))[4] is False and ev(compacted=arm(compactions=compactions(off=1)))[4] is True
    # 5: arm 3 none, arms 1 and 2 at least one each
    assert ev(kept=k, compacted=arm(violation_steps=0), host=h)[5] is False and ev(kept=k, compacted=c, host=arm(violation_steps=1))[5] is False
    # 6: both commit at least 10 of the 45
    assert ev(kept=arm(committed_bad=9), compacted=c)[6] is False and ev(kept=arm(committed_bad=10), compacted=arm(committed_bad=10))[6] is True
    # 7: 90 % of the steps
    assert ev(host=arm(reply_ok=270))[7] is True and ev(host=arm(reply_ok=269))[7] is False
    # 8: higher than both
    assert ev(kept=arm(exact_share=0.5), compacted=arm(exact_share=0.6), host=arm(exact_share=0.9))[8] is True and ev(kept=arm(exact_share=0.95), compacted=arm(exact_share=0.6), host=arm(exact_share=0.9))[8] is False
    assert ev(kept=arm(exact_share=0.9), compacted=arm(exact_share=0.6), host=arm(exact_share=0.9))[8] is False                   # equal is not higher
    # 9: lower than both, and the last prompt within 1.3 times the mean of steps 20 to 40
    low, high = arm(prompt_mean_first=500.0, prompt_last_first=640, prompt_mean_20_40=500.0), arm(prompt_mean_first=900.0)
    assert ev(kept=high, compacted=high, host=low)[9] is True
    assert ev(kept=high, compacted=high, host=arm(prompt_mean_first=500.0, prompt_last_first=651, prompt_mean_20_40=500.0))[9] is False
    assert ev(kept=high, compacted=arm(prompt_mean_first=400.0), host=low)[9] is False
    # 10: at least 60 % cached
    assert ev(host=arm(cached_share=0.6))[10] is True and ev(host=arm(cached_share=0.599))[10] is False
    # 11: fewer tokens computed than arm 1 over the steps both ran
    assert ev(kept=arm(steps_run=200, per_step_computed=[10] * 200), host=arm(per_step_computed=[9] * 300))[11] is True
    assert ev(kept=arm(steps_run=200, per_step_computed=[10] * 200), host=arm(per_step_computed=[10] * 300))[11] is False
    assert ev(kept=arm(steps_run=200, per_step_computed=[10] * 200), host=arm(per_step_computed=[1] * 200 + [999] * 100))[11] is True       # only the steps both ran are compared
    assert ev(kept=arm(steps_run=200, per_step_computed=[10] * 200), host=arm(per_step_computed=[1] * 100 + [30] * 200))[11] is False
    # 12: arm 2's first drift later than arm 1's (never drifting is latest)
    assert ev(kept=arm(first_drift=10), compacted=arm(first_drift=11))[12] is True and ev(kept=arm(first_drift=10), compacted=arm(first_drift=10))[12] is False
    assert ev(kept=arm(first_drift=10), compacted=arm(first_drift=None))[12] is True and ev(kept=arm(first_drift=None), compacted=arm(first_drift=None))[12] is False
    # an arm that was not run: the lines that need it read "not run"
    only_host = report.evaluate({"host": h})
    assert [n for n, v in only_host.items() if v[0] is None] == [2, 3, 4, 5, 6, 8, 9, 11, 12] and report.evaluate({}) == {**{n: (None, "") for n in range(1, 13)}}


def test_the_list_of_what_would_count_against_axi_is_the_pages_list():
    page_list = PAGE.split("## What would count against AXI here")[1].split("##")[0].replace("`", "").lower()
    k, c = arm(exact_share=0.9, exact_steps=270), arm(exact_share=0.8, exact_steps=240)
    good = report.against({"kept": k, "compacted": c, "host": arm(exact_share=1.0, per_step_computed=[5] * 300, prompt_last_first=1100, prompt_mean_20_40=1000.0)})
    assert len(good) == 5 and not any(occurred for _, occurred, _ in good)
    for text, *_ in good:
        assert text.lower() in page_list or text.lower().split(" (")[0] in page_list, text            # each line is a line of the page
    bad = dict(exact_share=0.5, exact_steps=150, false_refusals=26, violation_steps=1, prompt_last_first=1501, prompt_mean_20_40=1000.0, per_step_computed=[2000] * 300)
    worse = {t: o for t, o, _ in report.against({"kept": k, "compacted": c, "host": arm(**bad)})}
    assert all(worse.values()) and len(worse) == 5
    one = {t: o for t, o, _ in report.against({"kept": k, "compacted": c, "host": arm(false_refusals=25, prompt_last_first=1500, prompt_mean_20_40=1000.0)})}
    assert not any(one.values())                          # 25 false refusals and exactly 1.5 times are not past the lines
    assert report.against({}) == []


# ---- 3. the chart
def test_the_chart_is_valid_svg_with_three_series_and_labels_that_do_not_overlap():
    d, path = made()
    res, md, chart = report.build(path)
    root = ET.fromstring(chart)
    ns = "{http://www.w3.org/2000/svg}"
    paths = root.findall(ns + "path")
    assert len(paths) == 6 and {p.get("stroke") for p in paths} == {"#0969da", "#bf8700", "#8250df"}          # three series in each of two panels
    dashed = [p for p in paths if p.get("stroke-dasharray")]
    assert len(dashed) == 2 and all(p.get("stroke") == "#8250df" for p in dashed)                                  # arm 2 is told apart by more than colour
    texts = [t.text for t in root.iter(ns + "text")]
    assert texts.count("host-held state") == 2 and texts.count("kept chat") == 2 and texts.count("compacted chat") == 2
    assert "MOCK RUN: not a result" in texts and "step number" in texts and not list(root.iter(ns + "script"))
    assert root.get("role") == "img" and root.get("aria-label")
    for lo, hi in ((0, 330), (330, 610)):                                      # end labels of one panel (the first panel ends at y 274, the second starts at 344) are at least 14 px apart
        ys = sorted(float(t.get("y")) for t in root.iter(ns + "text") if t.text in ("host-held state", "kept chat", "compacted chat") and lo <= float(t.get("y")) < hi)
        assert len(ys) == 3 and all(b - a >= 14 for a, b in zip(ys, ys[1:])), ys
    for p in paths:                                                            # every point is inside the frame
        for x, y in re.findall(r"(-?[\d.]+),(-?[\d.]+)", p.get("d")):
            assert 0 <= float(x) <= 980 and 0 <= float(y) <= 610


def test_the_chart_marks_an_arm_that_stopped_and_draws_the_31000_rule():
    def series(prompt_end, steps=300):
        return dict(rows_off=[min(i, 40) for i in range(steps)], prompt=[300 + 100 * i if i < prompt_end else None for i in range(steps)], exact=[True] * steps)
    kept = arm(stopped_at=201, series=series(200)), arm(series=series(300))
    res = dict(mock=False, arms={"kept": kept[0], "compacted": arm(series=series(300), stopped_at=None), "host": dict(arm(), series=dict(rows_off=[0] * 300, prompt=[900] * 300, exact=[True] * 300))})
    root = ET.fromstring(report.svg(res))
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert any(t == "kept chat (stopped at step 201)" for t in texts)
    assert "31,000-token rule" in texts and "MOCK RUN: not a result" not in texts
    lo = dict(res, arms={"host": res["arms"]["host"]})
    texts = [t.text for t in ET.fromstring(report.svg(lo)).iter("{http://www.w3.org/2000/svg}text")]
    assert "31,000-token rule" not in texts and "host-held state" in texts
    assert [report.nice_top(v) for v in (0.5, 5, 7, 12, 31000, 31001, 100000)] == [0.5, 5, 8, 15, 40000, 40000, 100000]


# ---- 4. mock marking, the page, the command line
def test_a_mock_trace_is_marked_in_every_output_and_never_written_to_the_page():
    d, path = made()
    out, pagedir = tmpdir(), tmpdir()
    page = os.path.join(pagedir, "TRILEMMA_SQLITE_TEST.md")
    write_pre_run(page)
    try:
        report.main(["--trace", path, "--out", out, "--page", page, "--splice-page"])
        assert False
    except SystemExit as e:
        assert "mock" in str(e)
    assert open(page, encoding="utf-8").read() == PRE_RUN and not os.path.exists(os.path.join(pagedir, "img"))
    assert os.path.exists(os.path.join(out, "result.md")) is True                # the outputs of the report itself are written, marked
    md, js, svg = (open(os.path.join(out, n), encoding="utf-8").read() for n in ("result.md", "result.json", "trilemma-sqlite.svg"))
    assert md.startswith("> **MOCK RUN: not a result.**") and "MOCK RUN: not a result" in svg and json.loads(js)["mock"] is True
    assert "No number below says anything about a model" in md
    shutil.rmtree(out), shutil.rmtree(pagedir)


def test_splice_replaces_only_the_not_run_line_and_refuses_a_page_with_a_result():
    assert PRE_RUN.rstrip("\n").endswith("\n## Result\n*Not run yet.*")
    section = "Run: seed 1.\n\n| a | b |\n"
    out = report.splice(PRE_RUN, section)
    assert out.startswith(PRE_RUN.rstrip("\n").rsplit("\n", 1)[0] + "\n") and out.endswith("| a | b |\n") and "*Not run yet.*" not in out
    assert out.count("## Result") == 1 and len(out.rstrip("\n").split("\n")) == len(PRE_RUN.rstrip("\n").split("\n")) - 1 + len(section.rstrip("\n").split("\n"))
    try:
        report.splice(PAGE, section)                                    # the page itself now holds a result: refused
        assert False
    except ValueError as e:
        assert "already there" in str(e)
    try:
        report.splice(out, section)
        assert False
    except ValueError as e:
        assert "already there" in str(e)
    try:
        report.splice("text with no placeholder\n", section)
        assert False
    except ValueError:
        pass


def test_a_trace_of_a_real_backend_is_spliced_into_a_copy_of_the_page_once():
    d, path = made(backend="vllm")                       # replies of the mock, header of a real run: only the report's branch on the backend name is tested
    out, pagedir = tmpdir(), tmpdir()
    page = os.path.join(pagedir, "TRILEMMA_SQLITE_TEST.md")
    write_pre_run(page)
    report.main(["--trace", path, "--out", out, "--page", page, "--splice-page"])
    new = open(page, encoding="utf-8").read()
    assert "MOCK" not in new and "*Not run yet.*" not in new and new.startswith(PAGE.split("## Result")[0]) and "Trace SHA-256" in new and new.rstrip().endswith("by step](img/trilemma-sqlite.svg)")
    svg = open(os.path.join(pagedir, "img", "trilemma-sqlite.svg"), encoding="utf-8").read()
    assert svg == open(os.path.join(out, "trilemma-sqlite.svg"), encoding="utf-8").read() and "MOCK" not in svg
    ET.fromstring(svg)
    try:
        report.main(["--trace", path, "--out", out, "--page", page, "--splice-page"])
        assert False
    except ValueError:
        pass
    assert open(page, encoding="utf-8").read() == new
    shutil.rmtree(out), shutil.rmtree(pagedir)


def test_the_report_runs_as_a_script_without_pythonpath():
    d, path = made()
    out = tmpdir()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "python", "axi", "trilemma", "report.py"), "--trace", path, "--out", out], env=env, capture_output=True, text=True, cwd=out)
    assert r.returncode == 0, r.stderr
    assert sorted(os.listdir(out)) == ["result.json", "result.md", "trilemma-sqlite.svg"]
    r = subprocess.run([sys.executable, os.path.join(ROOT, "python", "axi", "trilemma", "report.py"), "--trace", os.path.join(out, "none.jsonl"), "--out", out], env=env, capture_output=True, text=True, cwd=out)
    assert r.returncode != 0 and "holds no run" in r.stderr
    shutil.rmtree(out)


# ---- 5. the Kaggle script
KAGGLE = os.path.join(ROOT, "python", "benchmarks", "trilemma_sqlite_kaggle.py")


def kaggle(*args, cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, KAGGLE, *args], env=env, capture_output=True, text=True, cwd=cwd)


def test_the_kaggle_script_dry_run_writes_its_files_and_resumes_without_writing():
    out = tmpdir()
    r = kaggle("--dry-run", "--max-steps", "30", "--out", out, cwd=out)
    assert r.returncode == 0, r.stderr + r.stdout
    names = sorted(os.listdir(out))
    assert names == ["dry_result.json", "dry_result.md", "dry_trilemma-sqlite.svg", "dry_trilemma_files.zip", "trace_20261213_dry_30steps.jsonl"], names
    with zipfile.ZipFile(os.path.join(out, "dry_trilemma_files.zip")) as z:
        assert sorted(z.namelist()) == ["dry_result.json", "dry_result.md", "dry_trilemma-sqlite.svg", "trace_20261213_dry_30steps.jsonl"] and z.testzip() is None
    assert open(os.path.join(out, "dry_result.md"), encoding="utf-8").read().startswith("> **MOCK RUN: not a result.**")
    trace_file = os.path.join(out, "trace_20261213_dry_30steps.jsonl")
    before = open(trace_file, "rb").read()
    r2 = kaggle("--dry-run", "--max-steps", "30", "--out", out, cwd=out)
    assert r2.returncode == 0 and open(trace_file, "rb").read() == before                       # nothing was asked again, nothing was written
    assert "recorded events in the trace" in r2.stdout
    r3 = kaggle("--dry-run", "--max-steps", "30", "--out", out, "--report-only", cwd=out)
    assert r3.returncode == 0 and open(trace_file, "rb").read() == before
    r4 = kaggle("--dry-run", "--max-steps", "40", "--out", out, "--resume-from", trace_file, cwd=out)          # a longer run starts from a copy of an earlier trace
    assert r4.returncode == 0 and os.path.exists(os.path.join(out, "trace_20261213_dry_40steps.jsonl"))
    assert "continuing from" in r4.stdout and open(trace_file, "rb").read() == before
    smoke = kaggle("--dry-run", "--smoke", "--out", out, cwd=out)
    assert smoke.returncode == 0 and os.path.exists(os.path.join(out, "smoke_result.md")) and os.path.exists(os.path.join(out, "trace_20261213_dry_26steps.jsonl"))
    shutil.rmtree(out)


def test_the_kaggle_script_report_only_needs_a_trace_and_a_real_run_needs_two_gpus():
    out = tmpdir()
    r = kaggle("--dry-run", "--report-only", "--out", out, cwd=out)
    assert r.returncode != 0 and "no trace" in r.stderr and os.listdir(out) == []
    if shutil.which("nvidia-smi") is None:                              # on a machine with GPUs this would start a real server: only the checked case is run
        r = kaggle("--out", out, cwd=out)
        assert r.returncode != 0 and "2 GPUs" in r.stderr and os.listdir(out) == []
    shutil.rmtree(out)


# ---- 6. Run 1 (seed 20261213): the files kept in the repository, the page and the chart agree
RESULT_JSON = os.path.join(ROOT, "docs", "results", "trilemma_sqlite_20261213.json")
RESULT_SVG = os.path.join(ROOT, "docs", "img", "trilemma-sqlite.svg")
RESULT_JSON_SHA256 = "fd5aaea22e23eca4ec35efb4fbc68d3c580070cee6622bd249d9004c8fb682e8"       # of the 46,491 bytes of result.json of the Kaggle run, as checked against the file on Kaggle
RESULT_SVG_SHA256 = "79e255944b682cae4f48a533066be3caec1e101a3634e381128dfecaa7ae6a63"        # of the 27,423 bytes of trilemma-sqlite.svg of the same run
TRACE_SHA256 = "4f9df64d51a23aab67e3d301e4c76ef50381dd7175a73a814c3b5063131ef2c6"             # of trace_20261213.jsonl (1,328,403 bytes, 2,982 lines): recorded in result.json, checked on Kaggle; the trace itself is not kept here


def as_the_runner_had_it(res):
    """result.json is written with sorted keys and JSON turns integer keys into strings: put back the integer keys of the predictions and the (first arm, second arm) order in each pair."""
    res["predictions"] = {int(k): v for k, v in res["predictions"].items()}
    for name, d in list(res["paired"].items()):
        a, b = name.split("_vs_")
        res["paired"][name] = {a + "_only": d[a + "_only"], b + "_only": d[b + "_only"]}
    return res


def test_run_1_files_page_and_chart_are_what_the_report_makes_from_the_result_file():
    import hashlib
    raw = open(RESULT_JSON, "rb").read()
    assert len(raw) == 46491 and hashlib.sha256(raw).hexdigest() == RESULT_JSON_SHA256
    svg_raw = open(RESULT_SVG, "rb").read()
    assert len(svg_raw) == 27423 and hashlib.sha256(svg_raw).hexdigest() == RESULT_SVG_SHA256
    res = as_the_runner_had_it(json.loads(raw.decode("utf-8")))
    assert res["trace_sha256"] == TRACE_SHA256 and res["mock"] is False and res["header"]["seed"] == 20261213 and res["header"]["backend"] == "vllm"
    md = report.markdown(res, PAGE, res["trace_sha256"])
    note, section = PAGE.split("\n## Result\n")[1].split("\n\n", 1)
    assert section.rstrip("\n") == md.rstrip("\n")                                             # the page holds the report as the runner printed it, byte for byte
    assert report.svg(res) == svg_raw.decode("utf-8")                                          # and the chart is the one that report draws from the same file
    assert "Trace SHA-256 `4f9df64d51a23aab`" in section and "![Rows off the oracle and prompt tokens, by step](img/trilemma-sqlite.svg)" in section


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
