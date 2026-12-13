"""The cost of one step against the length of the job: the kept chat with a prefix cache, and the host-held state (AXI).

No call to any model and no network. The token counts come from saved result files (Test 23 and its cold twin, and the retail runs of tau2-bench);
the prices are the typed ones of docs/results/price_check.json. Nothing here is a bill: the bill we have read is Google's (docs/BILLING_CHECK.md).

Three things are done with those counts:
  * the measured cost of every step of the 400-step job, for both arms (and for the kept chat run cold);
  * a model of the same two arms for any length, in which the kept chat's prompt grows in a straight line (fitted on the 400 measured prompts) and a
    chosen share of it is read from the cache, while the host-held arm sends one rebuilt prompt (its own fitted line, which grows only a little with the list);
  * the step at which the two cost the same, solved from that model, for the cache shares in `CONDITIONS`.

`python3 python/axi/crossover.py page` prints the page docs/COST_CROSSOVER.md, `python3 python/axi/crossover.py svg` prints docs/img/cost-crossover.svg, and
`python3 python/axi/crossover.py calc --static S --growth G --rebuilt F [--rebuilt-growth R] ...` is the calculator for your own numbers. The test checks the page and the chart
against these prints.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from axi import price_check as P  # noqa: E402

PRICE_MODEL = "Gemini 3.8 Flash"          # the model of the measured runs; its typed prices are the ones of the bill check
HORIZONS = (10, 50, 100, 400, 1000, 1500)
# The cache shares the model is run at: the share observed on the warm kept chat (read from the rows), and three others. The 0.58 and 0.18 are the
# hit ratios reported for sessions whose next request comes 15 to 30 minutes later, and more than an hour later, in "From Requests to Sessions"
# (Nixon, Tian, Zheng, Gunawi and Yang, arXiv 2612.11778, section 6.1); 0.0 is the cold run of docs/CACHE_PAIR_TEST.md.
CONDITIONS = (("observed on the warm run", None), ("58 % (15 to 30 minute gaps)", 0.58), ("18 % (gaps over an hour)", 0.18), ("cold, no cache", 0.0))
CAP = 20000                                 # the model is not read beyond this many steps when looking for a tie


def rows():
    f = P.load("axi_gemini_fuzzy_seed20261122_default.json")
    cp = P.load("axi_cache_pair_seed20261122_default.json")
    return f["K"]["rows"], f["A"]["rows"], cp["KC"]


def out_tokens(r):
    return (r.get("tokens") or 0) + (r.get("think") or 0)


def step_dollars(prompt, cached, out, pr):
    """Dollars of one call: fresh prompt tokens at the input price, cached ones at the cached price, output tokens at the output price (per million)."""
    return ((prompt - cached) * pr["input"] + cached * pr["cached"] + out * pr["output"]) / 1e6


def fit_line(ys):
    """Least-squares line y = a + b * t through the points (t = 1 .. len(ys)); returns (a, b)."""
    n = len(ys)
    ts = range(1, n + 1)
    mt, my = sum(ts) / n, sum(ys) / n
    b = sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / sum((t - mt) ** 2 for t in ts)
    return my - b * mt, b


def params():
    """Everything the model needs, read from the saved rows."""
    K, A, KC = rows()
    pk = [r["prompt_tokens"] for r in K]
    pa = [r["prompt_tokens"] for r in A]
    s, g = fit_line(pk)
    sa, ga = fit_line(pa)
    return dict(
        static=s, growth=g, axi_static=sa, axi_growth=ga,
        kept_hit=sum(r["cache_tokens"] for r in K) / sum(pk),
        kept_out=sum(out_tokens(r) for r in K) / len(K),
        axi_prompt_mean=sum(pa) / len(pa),
        axi_prompt_last100=sum(pa[-100:]) / 100,
        axi_out=sum(out_tokens(r) for r in A) / len(A),
        axi_hit=sum(r["cache_tokens"] for r in A) / sum(pa),
        steps=len(K),
    )


def kept_step(n, p, hit, pr):
    """Model: dollars of the kept chat's step n at cache share `hit` (its prompt grows in a straight line)."""
    prompt = p["static"] + p["growth"] * n
    return step_dollars(prompt, hit * prompt, p["kept_out"], pr)


def axi_step(p, pr, n):
    """Model: dollars of step n of the host-held arm. Its prompt is the straight line fitted on its own 400 measured prompts (it grows a little as the list
    grows; beyond 400 the line is extended); the cache share and the output are its measured means."""
    f = p["axi_static"] + p["axi_growth"] * n
    return step_dollars(f, p["axi_hit"] * f, p["axi_out"], pr)


def tie_step(p, hit, pr):
    """The first step from which the kept chat's step costs more than the host-held arm's (the kept chat's cost rises faster); 0 if it does from step 1."""
    if kept_step(1, p, hit, pr) > axi_step(p, pr, 1):
        return 0
    n = 1
    while n < CAP and kept_step(n, p, hit, pr) <= axi_step(p, pr, n):
        n += 1
    return n


def tie_job(p, hit, pr):
    """The first job length N at which the kept chat's whole job costs more than the host-held arm's (sum of steps 1 .. N)."""
    total, n = 0.0, 0
    while n < CAP:
        n += 1
        total += kept_step(n, p, hit, pr) - axi_step(p, pr, n)
        if total > 0:
            return n
    return None


def job_average(N, p, hit, pr):
    """Model: the kept chat's cost per step over a job of N steps."""
    return sum(kept_step(n, p, hit, pr) for n in range(1, N + 1)) / N


def axi_average(N, p, pr):
    """Model: the host-held arm's cost per step over a job of N steps."""
    return sum(axi_step(p, pr, n) for n in range(1, N + 1)) / N


def measured(pr):
    """Measured dollars of every step of the 400-step job: the warm kept chat, the host-held arm, and the cold kept chat (from its prompt sizes)."""
    K, A, KC = rows()
    k = [step_dollars(r["prompt_tokens"], r["cache_tokens"], out_tokens(r), pr) for r in K]
    a = [step_dollars(r["prompt_tokens"], r["cache_tokens"], out_tokens(r), pr) for r in A]
    cold_out = (KC["visible_tokens"] + KC["thinking_tokens"]) / KC["steps"]
    c = [step_dollars(t, 0, cold_out, pr) for t in KC["prompt_tokens_per_step"]]
    return dict(kept=k, axi=a, cold=c, K=K, A=A, KC=KC)


def retail(pr):
    """The measured retail runs of tau2-bench (64 tasks, about 13 agent calls each), per call, at the typed prices."""
    t = P.load("tau2_rest_retail.json")["totals"]
    out = {}
    for arm in ("B", "A"):
        x = t[arm]
        n = x["calls"]
        listp = (x["prompt"] * pr["input"] + x["completion"] * pr["output"]) / 1e6
        cachedp = step_dollars(x["prompt"], x["cached"], x["completion"], pr)
        out[arm] = dict(calls=n, prompt_per_call=x["prompt"] / n, cached_share=x["cached"] / x["prompt"], completion_per_call=x["completion"] / n,
                        list_per_call=listp / n, cached_per_call=cachedp / n, passed=x["passed"])
    return out


def money(x):
    return "$%.4f" % x if x < 0.1 else "$%.2f" % x


def render():
    pr = P.load("price_check.json")["prices"][PRICE_MODEL]
    sonnet = P.load("price_check.json")["prices"]["Claude Sonnet 5.5"]
    p = params()
    m = measured(pr)
    r = retail(pr)
    k, a, c = m["kept"], m["axi"], m["cold"]
    ck, ca = sum(k), sum(a)
    stays = max(i + 1 for i in range(len(k)) if k[i] <= a[i])        # the last step on which the kept chat's step cost no more
    first_dearer = stays + 1                                        # so it costs more on every step from this one on
    exact_k = sum(1 for x in m["K"] if x["exact"])
    exact_a = sum(1 for x in m["A"] if x["exact"])
    first_wrong = next(i + 1 for i, x in enumerate(m["K"]) if not x["exact"])
    first_cached = next(i for i, x in enumerate(m["K"]) if x["cache_tokens"] > 0)    # requests before the first one with a cache read
    L = []
    w = L.append
    w("# The cost of a step against the length of the job: the kept chat with its cache, and the host-held state")
    w("")
    w("*The architecture is Rajnish Choubey's; the code, the tests and every measurement are the owner's, with an AI assistant as a tool. AXI is a layer on the host "
      "side, for the company that runs the model: the host holds the state and the model is unchanged. It fits any LLM application that holds state, short jobs "
      "and long; this page is about what one step costs. No model was called to make it and nothing was bought: it is arithmetic on token counts saved from earlier "
      "runs, at the typed prices of `docs/results/price_check.json`. `python3 python/axi/crossover.py page` prints it, and `python/tests/test_crossover.py` checks "
      "that this page is that print.*")
    w("")
    w("**In one paragraph.** A step of the kept chat costs what the prompt it sends again costs, and that prompt is the whole chat so far; a step of the "
      "host-held state costs one rebuilt prompt, whatever came before. So the two cross, and where they cross depends on how fast the chat grows against "
      "the size of the rebuilt prompt and on how much of the chat the provider's cache serves. On the saved 400-step job (Gemini 3.8 Flash) the kept chat "
      "grows by about %d tokens a step and the rebuilt prompt is about %s tokens: with Google's cache as it behaved, the host-held step cost less than the kept "
      "chat's from step %d on (measured), and the whole job cost %s against %s. If the cache were warm from the first step, the model puts the tie at step "
      "%d; at the hit ratios a recent study reports for sessions with gaps, at step %d and %d; cold, at step %d. On short tasks the cache decides, "
      "and that is measured too: in the retail runs of tau2-bench (about 13 agent calls a task) the rebuilt prompt is as long as the chat "
      "(%s and %s tokens a call) and Google's cache served the kept chat %d %% of its prompt against %d %% for the rebuilt one, so the kept chat cost "
      "%s a call at the cached price and the host-held arm %s." % (
          round(p["growth"], -1), format(int(round(p["axi_prompt_mean"], -1)), ","), first_dearer, money(ck), money(ca),
          tie_step(p, p["kept_hit"], pr), tie_step(p, 0.58, pr), tie_step(p, 0.18, pr), tie_step(p, 0.0, pr),
          format(round(r["A"]["prompt_per_call"]), ","), format(round(r["B"]["prompt_per_call"]), ","),
          round(100 * r["B"]["cached_share"]), round(100 * r["A"]["cached_share"]), money(r["B"]["cached_per_call"]), money(r["A"]["cached_per_call"])))
    w("")
    w("![Cost of one step against the step number: measured for 400 steps, modelled to 1,500](img/cost-crossover.svg)")
    w("")
    w("## 1. Measured: the 400-step job (Test 23, seed 20261122)")
    w("")
    w("The same job, model and stopping rule for both arms; every request logged with its prompt tokens and the cache reads the response reported. Dollars "
      "are Google's rates as read from its own billing report on 25 Nov 2026 ($%.2f input, $%.3f cached, $%.2f output per million tokens), the rates of `docs/BILLING_CHECK.md`." % (pr["input"], pr["cached"], pr["output"]))
    w("")
    w("| step | kept chat: prompt tokens | of them cached | kept chat: dollars | host-held: prompt tokens | host-held: dollars | kept chat over host-held |")
    w("|---|---|---|---|---|---|---|")
    for n in (1, 5, 10, 20, 50, 100, 200, 400):
        K, A = m["K"][n - 1], m["A"][n - 1]
        w("| %d | %s | %s | %s | %s | %s | %.1f |" % (n, format(K["prompt_tokens"], ","), format(K["cache_tokens"], ","), money(k[n - 1]),
                                                       format(A["prompt_tokens"], ","), money(a[n - 1]), k[n - 1] / a[n - 1]))
    w("")
    w("Over the 400 steps the kept chat cost %s and the host-held arm %s (%.1f times). The kept chat's step cost more than the host-held step on %d of the "
      "400 steps; the last step on which it cost less was step %d. Its cache served nothing on the early steps (the first %d requests of the kept chat "
      "had no cache read) and %.1f %% of the prompt tokens over the whole job. The host-held arm's responses reported %s cache reads in the 400 steps, so its "
      "step cost is its prompt at the full input price plus its output (`docs/CACHE_PAIR_TEST.md`)." % (
          money(ck), money(ca), ck / ca, sum(1 for i in range(len(k)) if k[i] > a[i]), stays, first_cached, 100 * p["kept_hit"],
          "no" if sum(x["cache_tokens"] for x in m["A"]) == 0 else "%.1f %% of its prompt as" % (100 * p["axi_hit"])))
    w("")
    w("Counting only the steps after which the state is exact makes the gap larger: the kept chat's held state was right after %d of 400 turns "
      "(first wrong turn %d), the host-held arm's after %d of 400 (`docs/COST_PRICE_SWEEP.md`)." % (exact_k, first_wrong, exact_a))
    w("")
    w("## 2. Measured: short tasks (tau2-bench retail, 64 of the 114 base tasks, one trial each)")
    w("")
    w("These are the 64 retail base tasks that the first retail run (Test 47, 50 tasks, `docs/TAU2_PILOT.md`) had not covered; the tokens, cache reads and dollars below "
      "are those of these 64 (`docs/TAU2_REST_RETAIL.md`). Dollars are at the rates of section 1.")
    w("")
    w("| arm | agent calls | prompt tokens a call | cached share of the prompt | completion tokens a call | dollars a call, list price | dollars a call, cached price |")
    w("|---|---|---|---|---|---|---|")
    for arm, name in (("B", "the benchmark's own agent (kept chat)"), ("A", "the held-state agent")):
        x = r[arm]
        w("| %s | %d | %s | %.0f %% | %d | %s | %s |" % (name, x["calls"], format(round(x["prompt_per_call"]), ","), 100 * x["cached_share"],
                                                          round(x["completion_per_call"]), money(x["list_per_call"]), money(x["cached_per_call"])))
    w("")
    w("On these 64 tasks the benchmark's own agent passed %d and the held-state agent %d; over all 114 base tasks (these 64 and the 50 of Test 47) the "
      "held-state agent passed 100 and the benchmark's own agent 99 (`docs/TAU2_REST_RETAIL.md`). At this length the chat has not grown past the "
      "rebuilt prompt: the two prompts are within %.1f %% of each other in size. Google's automatic cache served the arm whose prompt is the last prompt plus "
      "more (%.0f %%) and served the rebuilt prompt less (%.0f %%), so at the cached price the kept chat is the cheaper of the two on these tasks, and at list "
      "price the two are within %.0f %% of each other. This is the short end of the same curve, and the cost of a step there is set by the provider's "
      "cache, not by the state." % (r["B"]["passed"], r["A"]["passed"], 100 * abs(r["A"]["prompt_per_call"] - r["B"]["prompt_per_call"]) / r["B"]["prompt_per_call"],
                                     100 * r["B"]["cached_share"], 100 * r["A"]["cached_share"],
                                     100 * abs(r["A"]["list_per_call"] - r["B"]["list_per_call"]) / r["B"]["list_per_call"]))
    w("")
    w("## 3. The model, and where the two tie")
    w("")
    w("Fitted on the 400 measured prompts of the kept chat: its prompt at step n is about **%d + %.0f n** tokens (static part and growth per step); the "
      "host-held arm's prompt, fitted the same way on its own 400 measured prompts, is about **%d + %.1f n** (it grew from %s to %s tokens as the list grew, "
      "against %.0f tokens a step for the kept chat; `docs/STATE_SIZE_SCALING_TEST.md` measures how its prompt behaves from 20 to 20,000 items). Output is the measured mean of "
      "each arm (%.0f and %.0f tokens a step, the second with the model's thinking). A step is then `(prompt - cached) * input + cached * cached price + "
      "output * output price`. The kept chat's step cost rises faster with n than the host-held arm's, so there is a first step from which the kept chat "
      "costs more, and a job length from which its whole job does." % (
          round(p["static"]), p["growth"], round(p["axi_static"]), p["axi_growth"], format(m["A"][0]["prompt_tokens"], ","),
          format(m["A"][-1]["prompt_tokens"], ","), p["growth"], p["kept_out"], p["axi_out"]))
    w("")
    w("| cache share of the kept chat's prompt | first step from which the kept chat costs more | job length from which its whole job costs more |")
    w("|---|---|---|")
    for name, h in CONDITIONS:
        hh = p["kept_hit"] if h is None else h
        w("| %s | %s | %s |" % (name if h is not None else "%.1f %% on every step (the share the warm run had over its 400 steps)" % (100 * hh),
                                tie_step(p, hh, pr) or "from step 1", tie_job(p, hh, pr)))
    w("")
    w("The same table at Claude Sonnet 5.5's list prices ($%.2f input, $%.2f cached, $%.2f output a million tokens, read on 26 Nov 2026 from the provider's price page, "
      "`docs/PRICE_CHECK.md`), first step from which the kept chat costs more: " % (sonnet["input"], sonnet["cached"], sonnet["output"]) +
      "; ".join("%s: step %s" % (nm if h is not None else "at %.1f %% cache share" % (100 * p["kept_hit"]), tie_step(p, p["kept_hit"] if h is None else h, sonnet) or "1")
                for nm, h in CONDITIONS) + ". This prices the same measured token counts at those rates; Claude Sonnet 5.5 was not run.")
    w("")
    w("## 4. What a job of each length costs a step")
    w("")
    w("Cost per step over a whole job of N steps (steps 1 to N), at Google's rates, with the ratio to the host-held arm's cost per step over the same N steps.")
    w("")
    head = "| steps in the job | host-held, per step | " + " | ".join("kept chat, %s" % (n if h is not None else "%.1f %% from step 1" % (100 * p["kept_hit"])) for n, h in CONDITIONS) + " |"
    w(head)
    w("|---|---|" + "---|" * len(CONDITIONS))
    for N in HORIZONS:
        cells = []
        aN = axi_average(N, p, pr)
        for nm, h in CONDITIONS:
            v = job_average(N, p, p["kept_hit"] if h is None else h, pr)
            cells.append("%s (%.1fx)" % (money(v), v / aN))
        w("| %s | %s | %s |" % (format(N, ","), money(aN), " | ".join(cells)))
    w("")
    w("Reading it: the 97.0 %% column at 400 steps gives %s a step, and the measured warm run cost %s a step, so the straight line and the cache share "
      "reproduce the measured job. The cache share is applied from step 1; in the run the first %d requests had none, so the short-job end of that column is "
      "better for the kept chat than the run was. For the host-held arm the model gives %s a step over the 400 steps and the measured job cost %s. Beyond 400 both "
      "prompts are extended along their fitted lines: at 1,500 steps about %s tokens for the kept chat (the measured run's cap was 950,000) and about %s for the "
      "host-held arm. The longer runs we have measured are on other pages: the kept chat's prompt averaged 476,835 tokens against AXI's flat 2,824 in the "
      "long-session run, a different job (`docs/GEMINI_LONG_TEST.md`, "
      "where the kept chat stopped at 457 turns and AXI ran 1,500 steps). The dollar figures of `docs/BILLING_CHECK.md` ($0.0014 a verified step "
      "against $0.0148 warm and $0.0870 cold) are those of the 400-step job on this page, not of the 1,500-step run." % (
          money(job_average(400, p, p["kept_hit"], pr)), money(ck / len(k)), first_cached, money(axi_average(400, p, pr)), money(ca / len(a)),
          format(int(round(p["static"] + 1500 * p["growth"], -3)), ","), format(int(round(p["axi_static"] + 1500 * p["axi_growth"], -2)), ",")))
    w("")
    w("## 5. What this does and does not say")
    w("")
    w("* **Measured:** every number in sections 1 and 2, and the cold kept chat of the cache-pair run. **Modelled:** every number in sections 3 and 4 and "
      "every dashed line of the chart. The model is a straight line fitted on one job and a chosen cache share; a job whose chat grows more slowly "
      "or whose rebuilt prompt is larger or grows faster ties later, one whose chat grows faster ties earlier. The calculator below takes your own numbers.")
    w("* **One model, two job types.** Gemini 3.8 Flash, a list-edit job of 400 steps with about 30 sentences of text in every request, and a customer-service "
      "benchmark of about 13 calls a task. Other providers cache differently (the retail runs show how much that alone moves a short job).")
    w("* **The cache shares of 58 % and 18 %** are the hit ratios reported by Nixon, Tian, Zheng, Gunawi and Yang (arXiv 2612.11778, section 6.1) for "
      "sessions with a gap of 15 to 30 minutes and of over an hour before the next request; they are applied here to every step of this job, which is "
      "a simplification in the kept chat's favour on the early steps.")
    w("* **Exactness is separate.** The tie here is a tie in dollars a step. The kept chat's state was right after %d of 400 turns in this job and the "
      "host-held arm's after %d, so per verified step the kept chat is dearer than its per-step figure." % (exact_k, exact_a))
    w("")
    w("## 6. The calculator")
    w("")
    w("```")
    w("python3 python/axi/crossover.py calc --static 350 --growth 500 --rebuilt 1300 --kept-hit 0.97 --axi-hit 0.0 --kept-out 34 --axi-out 145 --prices 0.75 0.075 3.75")
    w("```")
    w("")
    w("`--static` and `--growth` are the kept chat's prompt at step 0 and its growth per step, `--rebuilt` the host-held arm's prompt (and `--rebuilt-growth` how much it grows a step, 0 if it stays level), the hit shares are the "
      "cached shares of each arm's prompt, `--kept-out` and `--axi-out` the output tokens a step, and `--prices` the input, cached and output price per million tokens. "
      "It prints the first step from which the kept chat costs more, and the job length from which its whole job does. Measure your own growth and prompt "
      "sizes with `axi-audit` (`docs/AUDIT_YOUR_TRAFFIC.md`).")
    w("")
    return "\n".join(L) + "\n"


def svg():
    """The chart: dollars of one step against the step number, log scale; solid = measured, dashed = modelled."""
    pr = P.load("price_check.json")["prices"][PRICE_MODEL]
    p = params()
    m = measured(pr)
    W, H, ml, mr, mt, mb = 980, 540, 70, 240, 70, 56
    X0, X1 = 1, 1500
    import math
    Y0, Y1 = 3e-4, 1.0
    def sx(x): return ml + (x - X0) / (X1 - X0) * (W - ml - mr)
    def sy(y): return mt + (math.log10(Y1) - math.log10(max(y, Y0))) / (math.log10(Y1) - math.log10(Y0)) * (H - mt - mb)
    def path(pts, dash=None, col="#000", wd=2):
        d = "M" + " L".join("%.1f,%.1f" % (sx(x), sy(y)) for x, y in pts)
        return '<path d="%s" fill="none" stroke="%s" stroke-width="%s"%s stroke-linejoin="round"/>' % (d, col, wd, ' stroke-dasharray="%s"' % dash if dash else "")
    o = []
    o.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" role="img" aria-label="Cost of one step against the step number for the kept chat with a cache and for the host-held state">' % (W, H))
    o.append("<style>text{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;fill:#24292f}.t{font-size:15px;font-weight:600}.s{font-size:12px}.g{stroke:#d0d7de;stroke-width:1}</style>")
    o.append('<rect width="%d" height="%d" fill="#ffffff" stroke="#d0d7de"/>' % (W, H))
    stays = max(i + 1 for i in range(len(m["kept"])) if m["kept"][i] <= m["axi"][i])
    o.append('<text class="t" x="%d" y="26">Dollars of one step against the step number (log scale); solid = measured, dashed = modelled</text>' % ml)
    o.append('<text class="s" x="%d" y="46">Measured: the kept chat costs more on every step from step %d. Modelled with the cache warm from step 1: from step %d.</text>' % (
        ml, stays + 1, tie_step(p, p["kept_hit"], pr)))
    for e in (-3, -2, -1, 0):
        y = sy(10.0 ** e)
        o.append('<line class="g" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/><text class="s" x="%d" y="%.1f" text-anchor="end">$%s</text>' % (ml, y, W - mr, y, ml - 8, y + 4, ("%g" % 10.0 ** e)))
    for xv in (1, 100, 200, 300, 400, 600, 800, 1000, 1200, 1500):
        x = sx(xv)
        o.append('<line class="g" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/><text class="s" x="%.1f" y="%d" text-anchor="middle">%d</text>' % (x, mt, x, H - mb, x, H - mb + 18, xv))
    o.append('<text class="s" x="%.1f" y="%d" text-anchor="middle">step number</text>' % ((ml + W - mr) / 2, H - 14))
    o.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#8c959f" stroke-dasharray="2 4"/><text class="s" x="%.1f" y="%d">measured to 400</text>' % (sx(400), mt, sx(400), H - mb, sx(400) + 6, mt + 12))
    # lines
    kept = m["kept"]; axi = m["axi"]; cold = m["cold"]
    o.append(path([(i + 1, v) for i, v in enumerate(axi)], None, "#0969da", 2))
    a0 = axi_step(p, pr, X1)
    o.append(path([(n, axi_step(p, pr, n)) for n in range(400, X1 + 1, 50)] + [(X1, a0)], "6 4", "#0969da", 2))
    o.append(path([(i + 1, v) for i, v in enumerate(kept)], None, "#cf222e", 1.5))
    o.append(path([(400, kept[-1]), (X1, kept_step(X1, p, p["kept_hit"], pr))], "6 4", "#cf222e", 1.5))
    o.append(path([(i + 1, v) for i, v in enumerate(cold)], None, "#8250df", 1.5))
    o.append(path([(390, cold[-1]), (X1, kept_step(X1, p, 0.0, pr))], "6 4", "#8250df", 1.5))
    for h, col in ((0.58, "#bf8700"), (0.18, "#57606a")):
        o.append(path([(n, kept_step(n, p, h, pr)) for n in range(1, X1 + 1, 7)] + [(X1, kept_step(X1, p, h, pr))], "3 4", col, 1.5))
    # direct labels at the right edge
    lab = [(a0, "host-held state (model)", "#0969da"), (kept_step(X1, p, p["kept_hit"], pr), "kept chat, 97 % cached", "#cf222e"),
           (kept_step(X1, p, 0.58, pr), "kept chat, 58 % cached (model)", "#bf8700"), (kept_step(X1, p, 0.18, pr), "kept chat, 18 % cached (model)", "#57606a"),
           (kept_step(X1, p, 0.0, pr), "kept chat, cold", "#8250df")]
    lab.sort(key=lambda t: t[0])
    last = None
    for y, txt, col in lab:
        yy = sy(y)
        if last is not None and yy > last - 15:
            yy = last - 15
        last = yy
        o.append('<text class="s" x="%d" y="%.1f" style="fill:%s">%s</text>' % (W - mr + 8, yy + 4, col, txt))
    o.append("</svg>")
    return "\n".join(o) + "\n"


def calc(args):
    pr = dict(input=args.prices[0], cached=args.prices[1], output=args.prices[2])
    p = dict(static=args.static, growth=args.growth, kept_hit=args.kept_hit, kept_out=args.kept_out, axi_static=args.rebuilt,
             axi_growth=args.rebuilt_growth, axi_out=args.axi_out, axi_hit=args.axi_hit, steps=0)
    a = axi_step(p, pr, 1)
    n = tie_step(p, args.kept_hit, pr)
    j = tie_job(p, args.kept_hit, pr)
    print("host-held step: %s at step 1 and %s at step 1000 (the rebuilt prompt of %d tokens plus %g a step, %.0f %% cached, %d output tokens)" % (
        money(a), money(axi_step(p, pr, 1000)), args.rebuilt, args.rebuilt_growth, 100 * args.axi_hit, args.axi_out))
    print("kept chat step 1: %s, step 100: %s, step 1000: %s" % (money(kept_step(1, p, args.kept_hit, pr)), money(kept_step(100, p, args.kept_hit, pr)), money(kept_step(1000, p, args.kept_hit, pr))))
    print("first step from which the kept chat costs more: %s" % ("step 1" if n == 0 else (n if n < CAP else "none within %d steps" % CAP)))
    print("job length from which the whole kept-chat job costs more: %s" % (j if j else "none within %d steps" % CAP))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("page")
    sub.add_parser("svg")
    c = sub.add_parser("calc")
    c.add_argument("--static", type=float, required=True)
    c.add_argument("--growth", type=float, required=True)
    c.add_argument("--rebuilt", type=float, required=True)
    c.add_argument("--rebuilt-growth", type=float, default=0.0)
    c.add_argument("--kept-hit", type=float, default=0.0)
    c.add_argument("--axi-hit", type=float, default=0.0)
    c.add_argument("--kept-out", type=float, default=0.0)
    c.add_argument("--axi-out", type=float, default=0.0)
    c.add_argument("--prices", type=float, nargs=3, required=True, metavar=("INPUT", "CACHED", "OUTPUT"))
    a = ap.parse_args(argv)
    if a.cmd == "page":
        sys.stdout.write(render())
    elif a.cmd == "svg":
        sys.stdout.write(svg())
    else:
        calc(a)


if __name__ == "__main__":
    main()
