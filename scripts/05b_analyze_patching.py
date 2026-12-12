"""Summarize step 5: fraction of the natural N->P effect recovered by each transplant, with bootstrap CIs.
  python scripts/05b_analyze_patching.py val|test
frac(N2P) = mean(m_patch - m_N) / mean(m_P - m_N);  frac(P2N) = mean(m_patch - m_P) / mean(m_N - m_P)
m = log p(initial letter), renormalized over valid letters. Also: letter-change rate.
"""
import json
import sys

import numpy as np

from ms_common import PROJECT, out_path, read_jsonl

split = sys.argv[1] if len(sys.argv) > 1 else "val"  # may include tag, e.g. val_beh
R = read_jsonl(f"{PROJECT}/runs/05_patching/eval_{split}.jsonl")
rng = np.random.default_rng(0)
B = rng.integers(0, len(R), (5000, len(R)))
mN = np.array([r["mN"] for r in R]); mP = np.array([r["mP"] for r in R])


def frac(direction, key, sub=None):
    mp = np.array([r["res"][key][0] for r in R])
    num, den = (mp - mN, mP - mN) if direction == "N2P" else (mp - mP, mN - mP)
    idx = np.arange(len(R)) if sub is None else sub
    f = lambda b: num[idx][b].mean() / den[idx][b].mean()
    bs = np.array([f(rng.integers(0, len(idx), len(idx))) for _ in range(2000)])
    return [round(float(f(np.arange(len(idx)))), 3), round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]


def change_rate(key):
    return round(float(np.mean([r["res"][key][1] != r["ia0"] for r in R])), 3)


keys = sorted({k.split("|", 1)[1] for k in R[0]["res"]})
out = dict(n=len(R), split=split,
           baseline=dict(mean_mN=round(float(mN.mean()), 3), mean_mP=round(float(mP.mean()), 3),
                         change_rate_N=round(float(np.mean([r["argN"] != r["ia0"] for r in R])), 3),
                         change_rate_P=round(float(np.mean([r["argP"] != r["ia0"] for r in R])), 3),
                         initial_acc=round(float(np.mean([r["a0"] == r["correct"] for r in R])), 3)),
           energy_fraction={n: round(float(np.mean([r["energy"][n] for r in R])), 4) for n in R[0]["energy"]},
           expected_random_energy=round(1 / 128, 4))
flip = np.where([r["argP"] != r["ia0"] for r in R])[0]
for d in ["N2P", "P2N"]:
    out[d] = {k: dict(frac=frac(d, f"{d}|{k}"), change=change_rate(f"{d}|{k}")) for k in keys if f"{d}|{k}" in R[0]["res"]}
    out[d + "_onlyPflips"] = {k: frac(d, f"{d}|{k}", flip) for k in keys if k.endswith("|1.0") and f"{d}|{k}" in R[0]["res"]}
out["n_Pflips"] = int(len(flip))
json.dump(out, open(out_path(f"runs/05_patching/summary_{split}.json"), "w"), indent=1)

print(json.dumps(out["baseline"]), "\nenergy:", out["energy_fraction"], "(random expect ~", out["expected_random_energy"], ")")
for d in ["N2P", "P2N"]:
    print(f"\n=== {d}  (frac of natural effect [95% CI] | letter-change rate)")
    for k, v in out[d].items():
        print(f"  {k:28s} {v['frac']}  {v['change']}")
