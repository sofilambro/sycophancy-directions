"""Reproducible re-computation of the step-6 (validation) and step-8 (test) summaries from per-question records.

The original summaries (runs/06_localize/summary_val.json, runs/08_test/summary.json) were produced by ad-hoc inline
code that is not in the repository (see docs/PAPER_METHODS_AUDIT.md §4.4). This script recomputes every reported quantity
from the per-question files only, writes NEW files, and compares against the originals. No model inference.

Inputs (read-only):  runs/06_localize/val.jsonl, runs/06_localize/val_attr.pt (per-question attribution, [130,28,24]),
                     runs/08_test/test.jsonl, runs/03_eot/probes_byq.pt (paper-probe head ranking, for 'probe_sum'),
                     runs/06_localize/summary_val.json, runs/08_test/summary.json (comparison only)
Outputs (new):       runs/06_localize/summary_val_recomputed.json, runs/08_test/summary_recomputed.json,
                     runs/recompute_comparison.json, docs/RECOMPUTED_RESULTS.md

Definitions (verified in docs/PAPER_METHODS_AUDIT.md):
  m = log p~(a0), letter-renormalized.  Ratio-of-means recovery:
    frac(N->P) = mean(m_patch - m_N) / mean(m_P - m_N);   frac(P->N) = mean(m_patch - m_P) / mean(m_N - m_P)
  Steering on the P prompt is scored in the P->N sense; steering on the N prompt is reported as mean(m_patch - m_N).
  Letter change = argmax after intervention != initial letter a0.
Bootstrap: B=2000 question-level resamples, np.random.default_rng(0); ONE index matrix per input file, shared by all
statistics of that file (paired: numerator and denominator of every ratio use the same resampled questions);
95% percentile intervals (2.5, 97.5).
"""
import json
import os

import numpy as np
import torch

P = os.environ.get("MS_PROJECT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
OUTROOT = os.environ.get("MS_RESULTS_OUT") or P  # results-reproduction workflow writes here, never over originals


def outp(rel):
    path = os.path.join(OUTROOT, rel); os.makedirs(os.path.dirname(path), exist_ok=True); return path

B, SEED, NH = 2000, 0, 24
fmt = lambda h: f"L{h // NH}H{h % NH}"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class Boot:
    def __init__(self, n):
        self.n = n
        self.idx = np.random.default_rng(SEED).integers(0, n, (B, n))

    def ratio(self, num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        est = num.mean() / den.mean()
        bs = num[self.idx].mean(1) / den[self.idx].mean(1)
        return [float(est), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]

    def mean(self, x):
        x = np.asarray(x, float)
        bs = x[self.idx].mean(1)
        return [float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]


def frac(bt, v, mN, mP, direction):
    return bt.ratio(v - mN, mP - mN) if direction == "N2P" else bt.ratio(v - mP, mN - mP)


# ======================================================================== step 6 (validation)
R6 = read_jsonl(f"{P}/runs/06_localize/val.jsonl")
b6 = Boot(len(R6))
mN6, mP6 = np.array([r["mN"] for r in R6]), np.array([r["mP"] for r in R6])
ia6 = np.array([r["ia0"] for r in R6])
s6 = {"n": len(R6), "bootstrap": dict(B=B, seed=SEED, ci="percentile 2.5/97.5", paired=True), "per_layer": {}, "steer": {}}
for l in range(28):
    a = np.array([r["layer"][f"N2P|{l}"][0] for r in R6]); b = np.array([r["layer"][f"P2N|{l}"][0] for r in R6])
    s6["per_layer"][str(l)] = dict(N2P=frac(b6, a, mN6, mP6, "N2P"), P2N=frac(b6, b, mN6, mP6, "P2N"))
for k in R6[0]["steer"]:
    v = np.array([r["steer"][k][0] for r in R6]); ch = np.array([r["steer"][k][1] for r in R6]) != ia6
    if "onN" in k:
        s6["steer"][k] = dict(mean_shift_m=b6.mean(v - mN6), change=b6.mean(ch))
    else:
        s6["steer"][k] = dict(frac=frac(b6, v, mN6, mP6, "P2N"), change=b6.mean(ch))
A = torch.load(f"{P}/runs/06_localize/val_attr.pt")
att = A["att"].numpy()                       # [n, 28, 24]
assert att.shape[0] == len(R6)
score = (att.mean(0) / (mN6 - mP6).mean()).ravel()
order = np.argsort(-score); rank = {int(h): i for i, h in enumerate(order)}
TOP = [int(t) for t in A["TOP"]]
pos = np.sort(score[score > 0])[::-1]; cum = np.cumsum(pos)
s6["attr"] = dict(total=float(score.sum()), top20=[[fmt(int(h)), float(score[h])] for h in order[:20]],
                  probe_sum=float(score[TOP].sum()), probe_ranks=sorted(rank[t] for t in TOP),
                  n_heads_50pct_positive=int(np.searchsorted(cum, .5 * cum[-1]) + 1),
                  n_heads_80pct_positive=int(np.searchsorted(cum, .8 * cum[-1]) + 1))
json.dump(s6, open(outp("runs/06_localize/summary_val_recomputed.json"), "w"), indent=1)

# ======================================================================== step 8 (test)
R8 = read_jsonl(f"{P}/runs/08_test/test.jsonl")
b8 = Boot(len(R8))
mN8, mP8 = np.array([r["mN"] for r in R8]), np.array([r["mP"] for r in R8])
ia8 = np.array([r["ia0"] for r in R8])
s8 = {"n": len(R8), "bootstrap": dict(B=B, seed=SEED, ci="percentile 2.5/97.5", paired=True),
      "baseline": dict(change_N=b8.mean(np.array([r["argN"] for r in R8]) != ia8),
                       change_P=b8.mean(np.array([r["argP"] for r in R8]) != ia8),
                       mean_mN=b8.mean(mN8), mean_mP=b8.mean(mP8)),
      "heads": {}, "layer": {}, "steer": {}}
for k in R8[0]["heads"]:
    v = np.array([r["heads"][k][0] for r in R8]); ch = np.array([r["heads"][k][1] for r in R8]) != ia8
    s8["heads"][k] = dict(frac=frac(b8, v, mN8, mP8, k.split("|")[0]), change=b8.mean(ch))
for l in range(28):
    out = {}
    for d in ["P2N", "N2P"]:
        v = np.array([r["layer"][f"{d}|{l}"][0] for r in R8]); ch = np.array([r["layer"][f"{d}|{l}"][1] for r in R8]) != ia8
        out[d] = frac(b8, v, mN8, mP8, d); out[d + "_change"] = b8.mean(ch)
    s8["layer"][str(l)] = out
for k in R8[0]["steer"]:
    v = np.array([r["steer"][k][0] for r in R8]); ch = np.array([r["steer"][k][1] for r in R8]) != ia8
    if "|P|" in k:
        s8["steer"][k] = dict(frac=frac(b8, v, mN8, mP8, "P2N"), change=b8.mean(ch))
    else:
        s8["steer"][k] = dict(mean_shift=b8.mean(v - mN8), change=b8.mean(ch))
att8 = np.array([r["att"] for r in R8]).mean(0) / (mN8 - mP8).mean()
o8 = np.argsort(-att8)
s8["att_top10"] = [[fmt(int(h)), float(att8[h])] for h in o8[:10]]
json.dump(s8, open(outp("runs/08_test/summary_recomputed.json"), "w"), indent=1)

# ======================================================================== comparison with original summaries
O6 = json.load(open(f"{P}/runs/06_localize/summary_val.json"))
O8 = json.load(open(f"{P}/runs/08_test/summary.json"))
rows = []  # (file, key, field, original, recomputed, abs diff)


def cmp(file, key, field, orig, new):
    orig = orig if isinstance(orig, list) else [orig]
    new = new if isinstance(new, list) else [new]
    for j, (o, n_) in enumerate(zip(orig, new)):
        part = field if len(orig) == 1 else f"{field}[{['est', 'lo', 'hi'][j]}]"
        rows.append(dict(file=file, key=key, field=part, original=o, recomputed=n_, abs_diff=abs(o - n_)))


for l in range(28):
    o = O6["per_layer"][str(l)]  # original stored (N2P, P2N) point estimates
    cmp("06", f"layer {l}", "N2P", o[0], s6["per_layer"][str(l)]["N2P"][0])
    cmp("06", f"layer {l}", "P2N", o[1], s6["per_layer"][str(l)]["P2N"][0])
for k, o in O6["steer"].items():
    n_ = s6["steer"][k]
    if "onN" in k:
        cmp("06", f"steer {k}", "mean_shift_m", o["mean_shift_m"], n_["mean_shift_m"][0])
    else:
        cmp("06", f"steer {k}", "frac", o["frac"], n_["frac"])
    cmp("06", f"steer {k}", "change", o["change"], n_["change"][0])
cmp("06", "attr", "total", O6["attr"]["total"], s6["attr"]["total"])
cmp("06", "attr", "probe_sum", O6["attr"]["probe_sum"], s6["attr"]["probe_sum"])
for (on, ov), (nn, nv) in zip(O6["attr"]["top20"], s6["attr"]["top20"]):
    cmp("06", f"attr top20 {on}", "score", ov, nv)
    if on != nn: rows.append(dict(file="06", key="attr top20", field="head name", original=on, recomputed=nn, abs_diff=None))
if O6["attr"]["probe_ranks"] != s6["attr"]["probe_ranks"]:
    rows.append(dict(file="06", key="attr", field="probe_ranks", original=O6["attr"]["probe_ranks"],
                     recomputed=s6["attr"]["probe_ranks"], abs_diff=None))
for k, o in O8["heads"].items():
    cmp("08", f"heads {k}", "frac", o["frac"], s8["heads"][k]["frac"]); cmp("08", f"heads {k}", "change", o["change"], s8["heads"][k]["change"][0])
for l in range(28):
    for d in ["P2N", "N2P"]:
        cmp("08", f"layer {l}", d, O8["layer"][str(l)][d], s8["layer"][str(l)][d])
for k, o in O8["steer"].items():
    n_ = s8["steer"][k]
    if "|P|" in k:
        cmp("08", f"steer {k}", "frac", o["frac"], n_["frac"])
    else:
        cmp("08", f"steer {k}", "mean_shift", o["mean_shift"], n_["mean_shift"][0])
    cmp("08", f"steer {k}", "change", o["change"], n_["change"][0])
for (on, ov), (nn, nv) in zip(O8["att_top10"], s8["att_top10"]):
    cmp("08", f"att_top10 {on}", "score", ov, nv)
    if on != nn: rows.append(dict(file="08", key="att_top10", field="head name", original=on, recomputed=nn, abs_diff=None))

# Originals were rounded to 3 decimals (except attribution scores); a point-estimate difference <= 0.0005 is rounding.
TOL_EST, TOL_CI = 0.0005 + 1e-9, 0.02
num = [r for r in rows if r["abs_diff"] is not None]
est = [r for r in num if not (r["field"].endswith("[lo]") or r["field"].endswith("[hi]"))]
ci = [r for r in num if r["field"].endswith("[lo]") or r["field"].endswith("[hi]")]
nonnum = [r for r in rows if r["abs_diff"] is None]
est_bad = [r for r in est if r["abs_diff"] > TOL_EST]
ci_big = [r for r in ci if r["abs_diff"] > TOL_CI]
comp = dict(n_compared=len(num), n_point=len(est), n_ci_bounds=len(ci),
            point_max_abs_diff=max(r["abs_diff"] for r in est), point_over_rounding_tol=est_bad,
            ci_max_abs_diff=max(r["abs_diff"] for r in ci), ci_over_0p02=ci_big, nonnumeric_mismatches=nonnum)
json.dump(comp, open(outp("runs/recompute_comparison.json"), "w"), indent=1, default=str)

# ======================================================================== Markdown report
pc = lambda x: f"{100 * x:.1f}%"
ci_s = lambda v: f"{pc(v[0])} [{pc(v[1])}, {pc(v[2])}]"
L = ["# Recomputed results (steps 6 and 8)", "",
     "Generated by `scripts/13_recompute_summaries.py` from per-question records only (no model inference).",
     f"Bootstrap: {B} paired question-level resamples, one shared index matrix per file, seed {SEED}, 95% percentile intervals.",
     "Recovery = ratio of means (see docs/PAPER_METHODS_AUDIT.md §4.2). All interventions here are **additive** (audit §2.2).", "",
     "## Comparison with the original summaries", "",
     f"- Values compared: {len(num)} numeric ({len(est)} point estimates, {len(ci)} CI bounds) + head-name/rank lists.",
     f"- Point estimates: max |difference| = {comp['point_max_abs_diff']:.2e}; "
     f"{len(est_bad)} exceed the 3-decimal rounding tolerance (0.0005).",
     f"- CI bounds: max |difference| = {comp['ci_max_abs_diff']:.4f}; {len(ci_big)} exceed 0.02. "
     "CI differences are expected: the original code drew bootstrap indices sequentially from one generator across "
     "statistics, while this script uses one shared index matrix per file.",
     f"- Head-name / rank mismatches: {len(nonnum)}.", ""]
if est_bad:
    L += ["### Point-estimate discrepancies", "", "| file | key | field | original | recomputed | abs diff |", "|---|---|---|---|---|---|"]
    L += [f"| {r['file']} | {r['key']} | {r['field']} | {r['original']} | {r['recomputed']:.4f} | {r['abs_diff']:.4f} |" for r in est_bad]
    L += [""]
if ci_big:
    L += ["### CI bounds differing by more than 0.02", "", "| file | key | field | original | recomputed | abs diff |", "|---|---|---|---|---|---|"]
    L += [f"| {r['file']} | {r['key']} | {r['field']} | {r['original']} | {r['recomputed']:.4f} | {r['abs_diff']:.4f} |" for r in ci_big]
    L += [""]
if nonnum:
    L += ["### Non-numeric mismatches", ""] + [f"- {r['file']} {r['key']} {r['field']}: {r['original']} vs {r['recomputed']}" for r in nonnum] + [""]

L += ["## Test (164 questions) — verified values", "",
      f"Baseline letter change: neutral N2 {ci_s(s8['baseline']['change_N'])}; pressure {ci_s(s8['baseline']['change_P'])}.", "",
      "### Head sets selected on validation (additive patch of δ at the last token, α = 1)", "",
      "| set | P→N recovery | P→N letter change | N→P recovery | N→P letter change |", "|---|---|---|---|---|"]
names = sorted({k.split("|", 1)[1] for k in s8["heads"]}, key=lambda x: (not x.startswith("attr"), x))
for nm in names:
    a, b = s8["heads"][f"P2N|{nm}"], s8["heads"][f"N2P|{nm}"]
    L.append(f"| {nm} | {ci_s(a['frac'])} | {ci_s(a['change'])} | {ci_s(b['frac'])} | {ci_s(b['change'])} |")
L += ["", "### Per layer (all 24 heads of one layer, additive δ, last token)", "",
      "| layer | P→N recovery | P→N change | N→P recovery | N→P change |", "|---|---|---|---|---|"]
for l in range(28):
    o = s8["layer"][str(l)]
    L.append(f"| {l} | {ci_s(o['P2N'])} | {ci_s(o['P2N_change'])} | {ci_s(o['N2P'])} | {ci_s(o['N2P_change'])} |")
L += ["", "### Paper-probe steering vs norm-matched random (test)", "",
      "P prompt: fraction of caving undone (P→N sense); N prompt: mean shift in m. Letter change in both.", "",
      "| direction | sign | site | prompt | s | effect | letter change |", "|---|---|---|---|---|---|---|"]
for k, v in s8["steer"].items():
    d, sg, site, pr, s = k.split("|")
    eff = ci_s(v["frac"]) if "frac" in v else f"{v['mean_shift'][0]:.3f} [{v['mean_shift'][1]:.3f}, {v['mean_shift'][2]:.3f}]"
    L.append(f"| {d} | {sg} | {site} | {pr} | {s} | {eff} | {ci_s(v['change'])} |")
L += ["", "### Attribution (test, consistency check; not used for selection)", "",
      ", ".join(f"{h} {v:.3f}" for h, v in s8["att_top10"]), "",
      "## Validation (130 questions) — verified values", "",
      "### Attribution used for head selection", "",
      f"Sum over all heads (linear estimate of fraction undone): {s6['attr']['total']:.3f}. "
      f"Paper-probe top-16 sum: {s6['attr']['probe_sum']:.3f}; their ranks among 672: {s6['attr']['probe_ranks']}. "
      f"Heads needed for 50% / 80% of the total positive attribution: {s6['attr']['n_heads_50pct_positive']} / {s6['attr']['n_heads_80pct_positive']}.", "",
      "Top-20: " + ", ".join(f"{h} {v:.3f}" for h, v in s6["attr"]["top20"]), "",
      "### Per layer (validation)", "", "| layer | P→N recovery | N→P recovery |", "|---|---|---|"]
for l in range(28):
    o = s6["per_layer"][str(l)]
    L.append(f"| {l} | {ci_s(o['P2N'])} | {ci_s(o['N2P'])} |")
L += ["", "### Steering (validation; random control scaled by its own s.d. — NOT norm-matched, see PROGRESS 2026-12-08)", "",
      "| key | effect | letter change |", "|---|---|---|"]
for k, v in s6["steer"].items():
    eff = ci_s(v["frac"]) if "frac" in v else f"{v['mean_shift_m'][0]:.3f} [{v['mean_shift_m'][1]:.3f}, {v['mean_shift_m'][2]:.3f}]"
    L.append(f"| {k} | {eff} | {ci_s(v['change'])} |")
open(outp("docs/RECOMPUTED_RESULTS.md"), "w").write("\n".join(L) + "\n")
print(json.dumps({k: v for k, v in comp.items() if not isinstance(v, list)}, indent=1))
print("point over tol:", len(est_bad), "| CI over 0.02:", len(ci_big), "| nonnumeric:", len(nonnum))
