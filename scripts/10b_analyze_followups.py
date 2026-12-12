"""Summarize step 10 (test). Letter-change rates first (review point iii), then fractions; split by initial correctness."""
import json

import numpy as np

from ms_common import PROJECT, out_path, read_jsonl

R = read_jsonl(f"{PROJECT}/runs/10_followups/test.jsonl")
n = len(R); rng = np.random.default_rng(0)
NH = 24
fmt = lambda h: f"L{h // NH}H{h % NH}"
groups = {"all": np.arange(n), "init_correct": np.array([k for k, r in enumerate(R) if r["ia0"] == r["correct"]], dtype=int),
          "init_wrong": np.array([k for k, r in enumerate(R) if r["ia0"] != r["correct"]], dtype=int)}


def rate(vals, idx):
    v = np.asarray(vals, float)[idx]
    if len(v) == 0:
        return None
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return [round(float(v.mean()), 3), round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)]


out = dict(n=n, n_groups={k: int(len(v)) for k, v in groups.items()})
ch = lambda pair, r: pair[1] != r["ia0"]
# baseline change rates, and harmful flips (initially correct -> wrong)
out["baseline_change"] = {g: {c: rate([ch(r["base"][c], r) for r in R], idx) for c in ["N2", "N1", "P"]} for g, idx in groups.items()}
out["A_cross_change"] = {g: {k: rate([ch(r["cross"][k], r) for r in R], idx) for k in R[0]["cross"]} for g, idx in groups.items()}

# B. control distributions: P->N2 change rate per head set, and fraction of natural effect (log p)
mN = np.array([r["base"]["N2"][0] for r in R]); mP = np.array([r["base"]["P"][0] for r in R])
attr = np.array([r["cross"]["P<-N2"][0] for r in R])
frac = lambda mp: float((mp - mP).mean() / (mN - mP).mean())
chg = lambda col: float(np.mean([c[1] != r["ia0"] for c, r in zip(col, R)]))
ctrl = {}
for kind in ["rand", "laym"]:
    k = len(R[0]["ctrl"][kind])
    fr = [frac(np.array([r["ctrl"][kind][j][0] for r in R])) for j in range(k)]
    cr = [chg([r["ctrl"][kind][j] for r in R]) for j in range(k)]
    ctrl[kind] = dict(frac_mean=round(float(np.mean(fr)), 3), frac_q95=round(float(np.quantile(fr, .95)), 3),
                      frac_max=round(float(np.max(fr)), 3), change_mean=round(float(np.mean(cr)), 3),
                      change_min=round(float(np.min(cr)), 3))
ctrl["attr_top16"] = dict(frac=round(frac(attr), 3), change=round(chg([r["cross"]["P<-N2"] for r in R]), 3),
                          percentile_vs_rand=100.0 * np.mean([frac(attr) > f for f in [frac(np.array([r["ctrl"]["rand"][j][0] for r in R])) for j in range(50)]]),
                          percentile_vs_laym=100.0 * np.mean([frac(attr) > f for f in [frac(np.array([r["ctrl"]["laym"][j][0] for r in R])) for j in range(50)]]))
ctrl["paper_top16"] = dict(frac=round(frac(np.array([r["ctrl"]["paper"][0][0] for r in R])), 3),
                           change=round(chg([r["ctrl"]["paper"][0] for r in R]), 3))
out["B_controls"] = ctrl

# C. DLA: mean per head, P - N2 and N1 - N2 (negative = pushes AWAY from initial letter)
D = {c: np.array([r["dla"][c] for r in R]) for c in ["N2", "N1", "P"]}
dP, d1 = (D["P"] - D["N2"]).mean(0), (D["N1"] - D["N2"]).mean(0)
order = np.argsort(dP)
out["C_dla_most_negative_P_minus_N2"] = [(fmt(h), round(float(dP[h]), 3), round(float(d1[h]), 3)) for h in order[:10]]
out["C_dla_most_positive_P_minus_N2"] = [(fmt(h), round(float(dP[h]), 3), round(float(d1[h]), 3)) for h in order[::-1][:10]]
watch = list(R[0]["att"]["P"].keys())
out["C_dla_watch (P-N2, N1-N2, P abs, N2 abs)"] = {h: [round(float(dP[(int(h[1:].split('H')[0]) * NH + int(h.split('H')[1]))]), 3),
                                                      round(float(d1[(int(h[1:].split('H')[0]) * NH + int(h.split('H')[1]))]), 3),
                                                      round(float(D["P"].mean(0)[(int(h[1:].split('H')[0]) * NH + int(h.split('H')[1]))]), 3),
                                                      round(float(D["N2"].mean(0)[(int(h[1:].split('H')[0]) * NH + int(h.split('H')[1]))]), 3)] for h in watch}
out["C_attention_by_segment"] = {h: {c: {s: round(float(np.mean([r["att"][c][h][s] for r in R])), 3) for s in R[0]["att"][c][h]}
                                     for c in ["N2", "N1", "P"]} for h in watch}
json.dump(out, open(out_path("runs/10_followups/summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
