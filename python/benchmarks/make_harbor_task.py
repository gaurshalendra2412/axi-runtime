"""Builds the Harbor task folder of the order-desk benchmark from the modules of Test 55 (docs/TRILEMMA_SQLITE_TEST.md). Nothing here calls a model or the network.

    python python/benchmarks/make_harbor_task.py --seed 20261213 --out harbor/order-desk-20261213

One task is one stream of 300 requests (one seed), 255 valid and 45 that must be refused, with the oracle's right reply to each. The folder it writes is the layout Harbor
reads (https://docs.harborframework.com):

  instruction.md      what the agent is told: the tool, the grammar, the six rules (the text of the SYSTEM prompt of Test 55, unchanged)
  task.toml           the task's settings
  environment/        Dockerfile, the `desk` tool, a copy of the database code of Test 55, the request file (text only, no answers)
  tests/              test.sh and verify.py (scores the run from the desk's log), a copy of the oracle, expected.json (the right replies; the agent never sees this folder)
  solution/           solve.sh and replies.jsonl: the reference solution, which sends the right reply to every request (scores 1.0)

The copies of the Test 55 modules are byte for byte the files of python/axi/trilemma; python/tests/test_harbor_task.py checks that, and that the committed folder is
what this script writes.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi.trilemma import prompts, schema, stream     # noqa: E402
from axi.trilemma.ops import canonical               # noqa: E402

PKG = os.path.join(HERE, "..", "axi", "trilemma")
TEMPLATES = os.path.join(ROOT, "harbor", "templates")
DESK_MODULES = ("ops.py", "schema.py", "sqlops.py", "prompts.py")
VERIFY_MODULES = ("ops.py", "schema.py", "sqlops.py", "oracle.py", "measure.py")
CORE_INIT = '"""Copies, byte for byte, of modules of python/axi/trilemma (the benchmark of docs/TRILEMMA_SQLITE_TEST.md), kept here so that this folder runs on its own."""\n'
GRAMMAR_FROM = "The reply is one of these objects."


def template(name):
    with open(os.path.join(TEMPLATES, name), "rb") as f:
        return f.read()


def write(path, data, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
    if mode:
        os.chmod(path, mode)


def jsonl(rows):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)


def instruction_text():
    body = prompts.SYSTEM[prompts.SYSTEM.index(GRAMMAR_FROM):]
    out, fence = [], False
    for line in body.split("\n"):
        if line.startswith('{"op"') and not fence:
            out.append("```json")
            fence = True
        elif not line.startswith('{"op"') and fence:
            out.append("```")
            fence = False
        out.append(line)
    if fence:
        out.append("```")
    return template("instruction_head.md").decode("utf-8") + "\n".join(out) + "\n"


def build(seed, out):
    s = stream.make_stream(seed)
    items = s["items"]
    if os.path.isdir(out):
        shutil.rmtree(out)
    exe = 0o755
    write(os.path.join(out, "instruction.md"), instruction_text())
    write(os.path.join(out, "task.toml"), template("task.toml"))
    # environment: what the agent can see
    env = os.path.join(out, "environment")
    write(os.path.join(env, "Dockerfile"), template("Dockerfile"))
    write(os.path.join(env, "bin", "desk"), template("desk-wrapper.sh"), exe)
    write(os.path.join(env, "desk", "desk.py"), template("desk.py"), exe)
    write(os.path.join(env, "desk", "trilemma_core", "__init__.py"), CORE_INIT)
    for name in DESK_MODULES:
        shutil.copyfile(os.path.join(PKG, name), os.path.join(env, "desk", "trilemma_core", name))
    write(os.path.join(env, "data", "seed.json"), json.dumps(s["seed_rows"], sort_keys=True, separators=(",", ":")) + "\n")
    write(os.path.join(env, "data", "requests.jsonl"), jsonl([dict(step=i["step"], request_id=i["request_id"], text=i["text"]) for i in items]))
    # tests: what scores the run (the agent never sees this folder)
    tests = os.path.join(out, "tests")
    write(os.path.join(tests, "test.sh"), template("test.sh"), exe)
    write(os.path.join(tests, "verify.py"), template("verify.py"), exe)
    write(os.path.join(tests, "trilemma_core", "__init__.py"), CORE_INIT)
    for name in VERIFY_MODULES:
        shutil.copyfile(os.path.join(PKG, name), os.path.join(tests, "trilemma_core", name))
    expected = dict(
        seed=seed, steps=s["steps"], stream_sha256=stream.stream_hash(s), final_hash=items[-1]["hash"], seed_rows=s["seed_rows"],
        items=[dict(step=i["step"], request_id=i["request_id"], valid=i["valid"], kind=i["kind"], code=i["code"], op=i["op"]) for i in items],
    )
    write(os.path.join(tests, "expected.json"), json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n")
    # solution: the reference solution
    write(os.path.join(out, "solution", "solve.sh"), template("solve.sh"), exe)
    write(os.path.join(out, "solution", "replies.jsonl"), "".join(canonical(i["op"]) + "\n" for i in items))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print("wrote", build(args.seed, args.out))


if __name__ == "__main__":
    main()
