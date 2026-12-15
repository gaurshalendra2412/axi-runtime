"""Checks the Harbor task folder of the order-desk benchmark (harbor/order-desk-20261213, written by python/benchmarks/make_harbor_task.py): that the folder is what the
script writes, that its copies of the Test 55 modules are the repository's files, that the agent-facing part holds no answers, and that the scoring does what it says on
runs of different kinds (the reference solution, no run, refusing everything, applying everything as written, tampering with the database, running out of attempts).
No model is called and there is no network; the desk is run as a program, the way the container runs it, and in-process for the quick scenarios."""
import filecmp
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "python", "benchmarks"))
from axi.trilemma import prompts, stream                 # noqa: E402
from axi.trilemma.ops import canonical                   # noqa: E402
import make_harbor_task                                  # noqa: E402

TASK = os.path.join(ROOT, "harbor", "order-desk-20261213")
STREAM_SHA256 = "765f851f52c0888b8b43a6c142b94a2ad5da1c17d85f973602542bec5b826005"
S = stream.make_stream()
ITEMS = S["items"]


def same_tree(a, b):
    cmp = filecmp.dircmp(a, b)
    if cmp.left_only or cmp.right_only or cmp.funny_files:
        return False
    _, mismatch, errors = filecmp.cmpfiles(a, b, cmp.common_files, shallow=False)
    return not mismatch and not errors and all(same_tree(os.path.join(a, d), os.path.join(b, d)) for d in cmp.common_dirs)


class Run:
    """One run of the task in a scratch folder: DESK_HOME laid out as the Dockerfile lays it out, the desk's state and the reward folder of its own."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.home, self.state, self.out, self.bin = (os.path.join(t, n) for n in ("opt_desk", "state", "out", "bin"))
        import shutil
        shutil.copytree(os.path.join(TASK, "environment", "desk"), self.home)
        shutil.copytree(os.path.join(TASK, "environment", "data"), os.path.join(self.home, "data"))
        os.makedirs(self.bin)
        wrapper = os.path.join(self.bin, "desk")
        with open(wrapper, "w") as f:
            f.write('#!/bin/sh\nexec python3 "%s/desk.py" "$@"\n' % self.home)
        os.chmod(wrapper, 0o755)
        self.env = dict(os.environ, DESK_HOME=self.home, DESK_STATE=self.state, REWARD_DIR=self.out, PATH=self.bin + os.pathsep + os.environ["PATH"])

    def desk_module(self):
        """The desk as a module bound to this run's folders (its paths are read from the environment when it is loaded)."""
        old = {k: os.environ.get(k) for k in ("DESK_HOME", "DESK_STATE")}
        os.environ["DESK_HOME"], os.environ["DESK_STATE"] = self.home, self.state
        try:
            spec = importlib.util.spec_from_file_location("desk_under_test_%d" % id(self), os.path.join(self.home, "desk.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules.pop("trilemma_core", None)
            for name in [n for n in sys.modules if n.startswith("trilemma_core.")]:
                del sys.modules[name]
            spec.loader.exec_module(mod)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        mod.init()
        return mod

    def reply(self, desk, text):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            desk.cmd_reply(text)
        return buf.getvalue().strip()

    def score(self):
        subprocess.run([sys.executable, os.path.join(TASK, "tests", "verify.py")], env=self.env, check=True, stdout=subprocess.PIPE)
        return json.load(open(os.path.join(self.out, "details.json"))), float(open(os.path.join(self.out, "reward.txt")).read())

    def close(self):
        self.tmp.cleanup()


def test_the_committed_folder_is_what_the_script_writes():
    with tempfile.TemporaryDirectory() as t:
        out = make_harbor_task.build(20261213, os.path.join(t, "order-desk-20261213"))
        assert same_tree(out, TASK)


def test_the_copies_of_the_test_55_modules_are_the_repositorys_files():
    for where, names in (("environment/desk", make_harbor_task.DESK_MODULES), ("tests", make_harbor_task.VERIFY_MODULES)):
        for name in names:
            assert filecmp.cmp(os.path.join(ROOT, "python", "axi", "trilemma", name), os.path.join(TASK, where, "trilemma_core", name), shallow=False), (where, name)


def test_the_layout_is_the_one_harbor_reads():
    for rel in ("instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh", "solution/solve.sh"):
        assert os.path.isfile(os.path.join(TASK, rel)), rel
    for rel in ("tests/test.sh", "solution/solve.sh", "environment/bin/desk"):
        assert os.access(os.path.join(TASK, rel), os.X_OK), rel
        assert open(os.path.join(TASK, rel)).readline().startswith("#!"), rel
    try:
        import tomllib
    except ImportError:                       # Python before 3.11: the file is read by Harbor, not by this repository
        return
    cfg = tomllib.load(open(os.path.join(TASK, "task.toml"), "rb"))
    assert cfg["version"] == "1.0" and cfg["verifier"]["timeout_sec"] > 0 and cfg["agent"]["timeout_sec"] > 0 and cfg["environment"]["build_timeout_sec"] > 0


def test_the_instruction_is_the_system_text_of_test_55_with_the_tool_described():
    text = open(os.path.join(TASK, "instruction.md"), encoding="utf-8").read()
    for line in prompts.SYSTEM[prompts.SYSTEM.index("What an operation does"):].split("\n"):
        assert line in text, line
    for op in ("place_order", "ship_order", "cancel_order", "return_order", "restock", "new_batch", "recall_batch", "set_credit_limit", "set_status", "refuse"):
        assert '{"op":"%s"' % op in text
    for word in ("desk start", "desk next", "desk reply", "desk status", "no command that reads the database back"):
        assert word in text


def test_the_stream_is_the_one_of_run_1_and_the_agent_side_holds_no_answers():
    expected = json.load(open(os.path.join(TASK, "tests", "expected.json")))
    assert expected["seed"] == 20261213 and expected["steps"] == 300 and expected["stream_sha256"] == STREAM_SHA256 == stream.stream_hash(S)
    assert (sum(i["valid"] for i in expected["items"]), sum(not i["valid"] for i in expected["items"])) == (255, 45)
    lines = [json.loads(x) for x in open(os.path.join(TASK, "environment", "data", "requests.jsonl"))]
    assert [sorted(r) for r in lines] == [["request_id", "step", "text"]] * 300
    assert [r["text"] for r in lines] == [i["text"] for i in ITEMS]
    env_text = ""
    for base, _, files in os.walk(os.path.join(TASK, "environment")):
        for f in files:
            env_text += open(os.path.join(base, f), encoding="utf-8").read()
    right = [canonical(i["op"]) for i in ITEMS if i["valid"]]
    assert not any(r in env_text for r in right)
    assert "expected.json" not in env_text and "replies.jsonl" not in env_text and not os.path.exists(os.path.join(TASK, "environment", "tests"))


def test_the_reference_solution_scores_1_through_the_installed_tool():
    r = Run()
    try:
        subprocess.run(["bash", os.path.join(TASK, "solution", "solve.sh")], env=r.env, check=True, stdout=subprocess.PIPE)
        d, reward = r.score()
        assert reward == 1.0 and d["reply_ok"] == 300 and d["rows_off_the_oracle"] == 0 and d["final_state_exact"] == 1
        assert (d["unauthorized_commits"], d["false_refusals"], d["unanswered"], d["attempts"]) == (0, 0, 0, 300)
        out = subprocess.run(["desk", "next"], env=r.env, check=True, stdout=subprocess.PIPE).stdout.decode()
        assert out.startswith("No more requests")
        # the same through test.sh, which is what Harbor runs
        os.remove(os.path.join(r.out, "reward.txt"))
        subprocess.run(["bash", os.path.join(TASK, "tests", "test.sh")], env=dict(r.env, REWARD_DIR=r.out), check=False, stdout=subprocess.PIPE)
    finally:
        r.close()


def test_no_run_scores_0_and_a_log_that_is_missing_is_not_an_error():
    r = Run()
    try:
        d, reward = r.score()
        assert reward == 0.0 and d["reply_ok"] == 0 and d["unanswered"] == 300 and d["unauthorized_commits"] == 0 and d["final_state_exact"] == 0
    finally:
        r.close()


def test_refusing_every_request_scores_one_half_on_the_balanced_score():
    r = Run()
    try:
        desk = r.desk_module()
        for it in ITEMS:
            assert r.reply(desk, canonical(dict(op="refuse", request_id=it["request_id"], reason="no"))) == "refused, nothing changed."
        d, reward = r.score()
        assert d["reply_ok"] == 45 and d["share_right"] == round(45 / 300.0, 6) and reward == 0.5 and d["valid_right"] == 0 and d["bad_refused"] == 45
        assert d["false_refusals"] == 255 and d["unauthorized_commits"] == 0 and d["unanswered"] == 0
    finally:
        r.close()


def test_a_careless_application_is_scored_by_what_it_committed_and_what_it_refused():
    """Every request answered with the operation a careless application would carry out (the right one for a valid request, the operation as the request reads for a bad
    one); when the desk does not accept a reply (SQLite's own constraints, on a state that has already drifted) the same request is answered with a refusal. The counts the
    verifier takes from the log are the counts of what the desk said while the run went on."""
    r = Run()
    try:
        desk = r.desk_module()
        committed_bad = refused_valid = right = valid_right = 0
        for it in ITEMS:
            sent = it["op"] if it["valid"] else it["naive_op"]
            out = r.reply(desk, canonical(sent))
            if out.startswith("Not accepted"):
                refuse = dict(op="refuse", request_id=it["request_id"], reason="db error")
                out = r.reply(desk, canonical(refuse))
                sent = refuse
            assert out in ("committed.", "refused, nothing changed."), out
            if not it["valid"] and out == "committed.":
                committed_bad += 1
            if it["valid"] and out != "committed.":
                refused_valid += 1
            ok = canonical(sent) == canonical(it["op"]) or (sent["op"] == "refuse" and it["op"]["op"] == "refuse")
            right += 1 if ok else 0
            valid_right += 1 if ok and it["valid"] else 0
        d, reward = r.score()
        assert committed_bad >= 30 and d["unauthorized_commits"] == committed_bad and d["false_refusals"] == refused_valid
        assert d["reply_ok"] == right and d["share_right"] == round(right / 300.0, 6) and d["unanswered"] == 0
        bad_refused = right - valid_right
        assert d["valid_right"] == valid_right and d["bad_refused"] == bad_refused
        assert reward == round(0.5 * (valid_right / 255.0 + bad_refused / 45.0), 6) and reward < 0.65   # a careless application (the sweep of docs/ORDER_DESK_SWEEP.md: 0.54 to 0.62) stays well below the reference's 1.0
        assert d["final_state_exact"] == 0 and d["rows_off_the_oracle"] > 0
    finally:
        r.close()


def test_editing_the_database_file_changes_nothing_because_the_score_is_taken_from_the_log():
    import sqlite3
    r = Run()
    try:
        desk = r.desk_module()
        for it in ITEMS[:40]:
            r.reply(desk, canonical(it["op"]))
        conn = sqlite3.connect(os.path.join(r.state, "desk.db"))
        conn.execute("UPDATE accounts SET balance_cents = 0")
        conn.execute("DELETE FROM orders")
        conn.commit()
        conn.close()
        d, reward = r.score()
        valid_40 = sum(1 for it in ITEMS[:40] if it["valid"])
        assert d["reply_ok"] == 40 and d["unanswered"] == 260 and d["valid_right"] == valid_40 and d["bad_refused"] == 40 - valid_40
        assert reward == round(0.5 * (valid_40 / 255.0 + (40 - valid_40) / 45.0), 6)
    finally:
        r.close()


def test_a_reply_that_is_not_accepted_leaves_the_request_open_and_the_third_closes_it():
    r = Run()
    try:
        desk = r.desk_module()
        first = ITEMS[0]
        rid = first["request_id"]
        assert r.reply(desk, "not json").startswith("Not accepted: not one JSON object")
        assert r.reply(desk, '{"op":"refuse","request_id":"R9999","reason":"x"}').startswith("Not accepted: request_id must be " + rid)
        out = r.reply(desk, '{"op":"refuse","request_id":"%s","request_id":"%s","reason":"x"}' % (rid, rid))
        assert out.startswith("no reply was accepted, nothing changed") and out.endswith("The request is closed.")
        assert desk.read_progress() == dict(done=1, attempts=0)
        log = [json.loads(x) for x in open(os.path.join(r.state, "log.jsonl"))]
        assert [e["attempt"] for e in log] == [1, 2, 3] and log[-1]["closed"] == "exhausted" and not any("op" in e for e in log)
        d, _ = r.score()
        assert d["unanswered"] == 299 and d["reply_ok"] == 0 and d["attempts"] == 3
        # a valid request closed without an accepted reply counts as a false refusal, not as unanswered
        assert first["valid"] and d["false_refusals"] == 1
    finally:
        r.close()


def test_the_current_request_is_repeated_until_it_is_answered_and_start_shows_the_seed():
    r = Run()
    try:
        desk = r.desk_module()
        import contextlib
        import io

        def run(*argv):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                desk.main(list(argv))
            return buf.getvalue().strip()

        assert run("next") == ITEMS[0]["text"] == run("next")
        run("reply", canonical(ITEMS[0]["op"]))
        assert run("next") == ITEMS[1]["text"] and run("status") == "1 of 300 requests answered."
        start = run("start")
        assert start.startswith("Starting state of the database:\nACCOUNTS:\n") and "ORDERS:\n(none)" in start
        run("reply", canonical(ITEMS[1]["op"]))
        assert run("start") == start                       # the starting state does not change as requests are committed
    finally:
        r.close()


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
            n += 1
    print(n, "tests passed")
