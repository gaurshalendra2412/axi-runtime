"""Test 55 (docs/TRILEMMA_SQLITE_TEST.md) on a Kaggle notebook with two T4 cards: one script, from the first request to the report. No paid service, no key.

In the notebook (Settings: Accelerator "GPU T4 x2", Internet "On"), one cell each:

    !pip install -q vllm
    !git clone -q https://github.com/gaurshalendra2412/axi-runtime
    !python axi-runtime/python/benchmarks/trilemma_sqlite_kaggle.py --smoke      # 26 steps of each arm, to see that everything works (about half an hour)
    !python axi-runtime/python/benchmarks/trilemma_sqlite_kaggle.py              # the run: 300 steps of each arm, then the report

(Some vLLM versions ask for `!vllm download-kernels` after the install; the script says so if the server does not start. The clone must be a checkout that holds
python/axi/trilemma; if the benchmark is on a branch, add `-b <branch>`.)

What it does: for each arm in turn (kept chat, compacted chat, host-held state) it starts `vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ --dtype half --tensor-parallel-size 2
--enable-prefix-caching --max-model-len 32768` (a fresh server for each arm, so each starts with a cold prefix cache), sends the 300 requests of seed 20261213, and writes
every call to the trace, /kaggle/working/trace_20261213.jsonl. Then it writes result.md, result.json and trilemma-sqlite.svg next to it, and a zip of the three files and
the trace.

If the session ends or a call fails, run the same cell again: the script resumes from the trace (it replays what is recorded and asks the model only for what is missing).
If the notebook's files may be lost, download the trace now and then; to resume in a new session, upload it as a dataset (or into /kaggle/working) and add
`--resume-from <path to the trace>`. Nothing here needs a key. `--dry-run` runs the whole pipeline on the test mock instead of a model (no GPU; its output says MOCK).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from axi.trilemma import report, run                                    # noqa: E402
from axi.trilemma.backends import MockBackend                           # noqa: E402
from axi.trilemma.stream import make_stream                             # noqa: E402
from axi.trilemma.trace import Trace, TraceError                        # noqa: E402
from axi.trilemma.vllm_backend import BackendError, VLLMServer          # noqa: E402

MODEL = "Qwen/Qwen2.5-14B-Instruct-AWQ"          # 4-bit AWQ weights; vLLM reads that from the model's own config. Why not the 7B: the plan page, "Pilot, and why the model changed"
SMOKE_STEPS = 26


def gpu_names():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()] if out.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return []


def vllm_version():
    try:
        out = subprocess.run(["vllm", "--version"], capture_output=True, text=True, timeout=120)
        return out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--arms", default="kept,compacted,host")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "trilemma_out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tp", type=int, default=2, help="tensor-parallel size (the two T4 cards)")
    ap.add_argument("--max-steps", type=int, default=None, help="run only the first N steps of each arm (the trace is kept apart: trace_<seed>_<N>steps.jsonl)")
    ap.add_argument("--smoke", action="store_true", help="the same as --max-steps %d" % SMOKE_STEPS)
    ap.add_argument("--dry-run", action="store_true", help="use the test mock instead of a model (no GPU, no vllm); the output says MOCK")
    ap.add_argument("--no-constrained", action="store_true", help="do not send the grammar to the engine (only if the engine refuses the schema; the report says so)")
    ap.add_argument("--resume-from", default=None, help="a trace from an earlier session to continue (copied to the output folder if none is there)")
    ap.add_argument("--report-only", action="store_true", help="make the report from the trace, run nothing")
    a = ap.parse_args(argv)
    if a.smoke and not a.max_steps:
        a.max_steps = SMOKE_STEPS
    arm_names = [x.strip() for x in a.arms.split(",") if x.strip()]
    os.makedirs(a.out, exist_ok=True)
    tag = ("_dry" if a.dry_run else "") + ("_%dsteps" % a.max_steps if a.max_steps else "")
    trace_path = os.path.join(a.out, "trace_%d%s.jsonl" % (a.seed, tag))
    if a.resume_from and not os.path.exists(trace_path):
        shutil.copy(a.resume_from, trace_path)
        print("continuing from", a.resume_from)
    if a.report_only and not os.path.exists(trace_path):
        sys.exit("--report-only: there is no trace at %s" % trace_path)
    stream = make_stream(a.seed)
    engine = {}
    if a.dry_run:
        info, factory = dict(backend="mock", model="mock", constrained=True), (lambda name: MockBackend(stream))
    else:
        if not a.report_only:
            gpus = gpu_names()
            print("GPUs:", gpus or "none found")
            if len(gpus) < a.tp:
                sys.exit("This run needs %d GPUs (two T4 cards on Kaggle: Settings, Accelerator, GPU T4 x2); %d found." % (a.tp, len(gpus)))
            if shutil.which("vllm") is None:
                sys.exit("vllm is not installed: run  !pip install -q vllm  in a cell first (then run this again).")
            engine = dict(vllm=vllm_version(), gpus=gpus, tp=a.tp, python=sys.version.split()[0])
            print("vllm:", engine["vllm"] or "version not read")
        info = dict(backend="vllm", model=a.model, constrained=not a.no_constrained, engine=engine)

        def factory(name):
            print("[%s] starting the server (the model loads from the Hugging Face cache, or is downloaded the first time: about 10 GB)" % name)
            return VLLMServer(a.model, a.port, os.path.join(a.out, "vllm_%s.log" % name), tp=a.tp, constrained=not a.no_constrained).start()
    trace = Trace(trace_path)
    t0 = time.time()
    try:
        run.run_all(stream, arm_names, trace, None if a.report_only else factory, info, max_steps=a.max_steps)
    except BackendError as e:
        sys.exit("\nThe model server failed: %s\nEverything answered so far is in %s. Run the same command again to go on from there." % (e, trace_path))
    except TraceError as e:
        sys.exit("\n%s" % e)
    print("run finished in %d s" % (time.time() - t0))
    try:
        res, md, chart = report.build(trace_path)
    except TraceError as e:
        sys.exit("\n%s" % e)
    prefix = "smoke_" if a.smoke else ("dry_" if a.dry_run else "")
    files = []
    for name, text in (("result.md", md), ("trilemma-sqlite.svg", chart)):
        path = os.path.join(a.out, prefix + name)
        open(path, "w", encoding="utf-8").write(text)
        files.append(path)
    path = os.path.join(a.out, prefix + "result.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, sort_keys=True)
    files += [path, trace_path]
    zpath = os.path.join(a.out, prefix + "trilemma_files.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, os.path.basename(f))
    for n in report.ARM_ORDER:
        m = res["arms"].get(n)
        if m:
            print("%-10s steps %3d  exact %3d  unauthorized commits %2d  false refusals %2d  mean prompt %s  cached %s" % (
                n, m["steps_run"], m["exact_steps"], m["committed_bad"], m["false_refusals"], report.f(m["prompt_mean_first"]), report.pc(m["cached_share"])))
    print("files:", ", ".join(files), "\nzip:", zpath)


if __name__ == "__main__":
    main()
