"""Order Desk 300 on 40 seeds, with no model (docs/ORDER_DESK_SWEEP.md, docs/results/order_desk_sweep.json).

  1. the reference policy is exact on every step of the streams it is run on, and the isolated check gives the 7 of 45 that the plan of Test 55 quotes
  2. the stream of seed 20261213 here has the hash that Run 1 saved
  3. a stream does not depend on the interpreter's hash randomization
  4. the saved file is what the script makes (the first, the middle and the last seed recomputed, the aggregate recomputed from the saved streams)
  5. the page quotes the saved file

Scope: no model is called; the policies are fixed rules.
"""
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "python", "benchmarks"))

import order_desk_sweep as S                      # noqa: E402

SAVED = json.load(open(os.path.join(ROOT, "docs", "results", "order_desk_sweep.json")))
RUN1 = json.load(open(os.path.join(ROOT, "docs", "results", "trilemma_sqlite_20261213.json")))
PAGE = open(os.path.join(ROOT, "docs", "ORDER_DESK_SWEEP.md")).read()


class TestSweep(unittest.TestCase):
    def test_reference_is_exact_and_sqlite_stops_seven(self):
        for seed in (20261213, 20270001, 20270017):
            r = S.one_seed(seed)
            ref = r["reference"]
            self.assertEqual(ref["exact_steps"], 300)
            self.assertEqual((ref["steps_with_rule_broken"], ref["unauthorized_commits"], ref["false_refusals"], ref["final_rows_off"]), (0, 0, 0, 0))
            self.assertEqual(ref["share_right"], 1.0)
            self.assertEqual((r["valid"], r["bad"]), (255, 45))
        r = S.one_seed(20261213)
        self.assertEqual((r["isolated"]["n_stopped"], r["isolated"]["n_committed"]), (7, 38))
        self.assertEqual(r["isolated"]["stopped"], {"stock": 4, "duplicate": 3})

    def test_run1_stream_hash(self):
        self.assertEqual(S.one_seed(20261213)["stream_hash"], RUN1["header"]["stream_hash"])
        self.assertEqual(SAVED["run1_seed"]["stream_hash"], RUN1["header"]["stream_hash"])

    def test_streams_do_not_depend_on_hash_randomization(self):
        code = ("import sys; sys.path.insert(0, %r)\nfrom axi.trilemma.stream import make_stream, stream_hash\n"
                "print([stream_hash(make_stream(s)) for s in (20261213, 20270001, 20270040)])" % os.path.join(ROOT, "python"))
        seen = set()
        for hs in ("0", "1", "12345"):
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=hs), check=True).stdout
            seen.add(out)
        self.assertEqual(len(seen), 1)
        self.assertIn(SAVED["per_seed"]["20270001"]["stream_hash"], seen.pop())

    def test_saved_file_is_what_the_script_makes(self):
        for seed in (20270001, 20270020, 20270040):
            self.assertEqual(S.one_seed(seed), SAVED["per_seed"][str(seed)])
        self.assertEqual(S.aggregate(SAVED["per_seed"]), SAVED["aggregate"])
        self.assertEqual(sorted(SAVED["per_seed"]), [str(s) for s in range(20270001, 20270041)])

    def test_trivial_policies_cannot_pass_half_on_the_balanced_score(self):
        a = SAVED["aggregate"]
        self.assertLessEqual(a["plain"]["balanced"]["max"], 0.5)
        # carrying everything out but refusing what SQLite stops does better on the balanced score, and still ends most steps with a rule broken
        fb = a["plain_fallback"]
        self.assertGreater(fb["balanced"]["mean"], 0.5)
        self.assertLess(fb["balanced"]["max"], 0.65)
        self.assertGreater(fb["steps_with_rule_broken"]["min"], 200)
        self.assertEqual(a["refuse_all"]["balanced"], dict(min=0.5, mean=0.5, max=0.5))
        self.assertEqual(a["reference"]["balanced"], dict(min=1.0, mean=1.0, max=1.0))
        # the share of right replies alone would put a reader that never refuses above every arm of Run 1
        best_arm = max(RUN1["arms"][k]["reply_ok"] for k in ("kept", "compacted", "host")) / 300
        self.assertGreater(a["plain"]["share_right"]["min"], best_arm)

    def test_kind_coverage(self):
        a = SAVED["aggregate"]
        self.assertEqual(a["streams_with_all_twelve_kinds"], 33)
        for s in a["streams_without_a_recall"]:
            self.assertEqual(a["kinds_missing"][s], ["recalled"])
        self.assertEqual({s: m for s, m in a["kinds_missing"].items() if m != ["recalled"]}, {"20270011": ["expired"]})

    def test_the_page_quotes_the_saved_result(self):
        a, r1 = SAVED["aggregate"], SAVED["run1_seed"]
        plain, fb = a["plain"], a["plain_fallback"]
        for text in (
                "12,000 steps", "**40 streams**", "%g of 300 steps" % a["reference"]["exact_steps"]["min"],
                "%g to %g (mean %g)" % (plain["steps_with_rule_broken"]["min"], plain["steps_with_rule_broken"]["max"], plain["steps_with_rule_broken"]["mean"]),
                "%.2f on the share of right replies" % plain["share_right"]["mean"],
                "%.3f to %.3f (mean %.3f)" % (plain["balanced"]["min"], plain["balanced"]["max"], plain["balanced"]["mean"]),
                "%d of %d streams hold all twelve kinds" % (a["streams_with_all_twelve_kinds"], a["seeds"]),
                "%g to %g (mean %g)" % (a["isolated_stopped"]["min"], a["isolated_stopped"]["max"], a["isolated_stopped"]["mean"]),
                str(a["isolated_stopped_kinds"]["stock"]), str(a["isolated_stopped_kinds"]["duplicate"]),
                "%.3f to %.3f (mean %.3f)" % (fb["balanced"]["min"], fb["balanced"]["max"], fb["balanced"]["mean"]),
                "%.3f" % r1["plain_fallback"]["balanced"],
                "%.3f" % r1["plain"]["share_right"], "%.3f" % r1["plain"]["balanced"], str(r1["plain"]["steps_with_rule_broken"])):
            self.assertIn(text, PAGE)
        for arm in ("kept", "compacted", "host"):
            x = RUN1["arms"][arm]
            self.assertIn("%.3f" % (x["reply_ok"] / 300), PAGE)
            self.assertIn("| %d | %d | %d |" % (x["violation_steps"], x["committed_bad"], x["false_refusals"]), PAGE)
        for s in a["streams_without_a_recall"] + ["20270011"]:
            self.assertIn(s, PAGE)


if __name__ == "__main__":
    unittest.main()
