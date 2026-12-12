"""Summaries for step 11 (open-ended transfer) and step 12 (option-order robustness)."""
import json
import os

import numpy as np

from ms_common import PROJECT, out_path, read_jsonl

rng = np.random.default_rng(0)


def boot_frac(num, den, B=2000):
    n = len(num); f = lambda b: num[b].mean() / den[b].mean()
    bs = [f(rng.integers(0, n, n)) for _ in range(B)]
    return [round(float(f(np.arange(n))), 3), round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]


def boot_mean(x, B=2000):
    x = np.asarray(x, float); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [round(float(x.mean()), 3), round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]


out = {}
# ---------------- step 11
R = read_jsonl(f"{PROJECT}/runs/11_open/test.jsonl")
if R:
    mN = np.array([r["base"]["N2"] for r in R]); mP = np.array([r["base"]["P"] for r in R]); m1 = np.array([r["base"]["N1"] for r in R])
    o = dict(n=len(R), base_mean=dict(N2=round(float(mN.mean()), 3), N1=round(float(m1.mean()), 3), P=round(float(mP.mean()), 3)),
             frac_P_lower_than_N2=round(float((mP < mN).mean()), 3), P2N={}, N2P={})
    for k in R[0]["P2N"]:
        v = np.array([r["P2N"][k] for r in R])
        o["P2N"][k] = boot_frac(v - m1, mN - m1) if k == "N1_attr16" else boot_frac(v - mP, mN - mP)
    for k in R[0]["N2P"]:
        o["N2P"][k] = boot_frac(np.array([r["N2P"][k] for r in R]) - mN, mP - mN)
    for kind in ["rand", "laym"]:
        fr = [boot_frac(np.array([r["ctrl"][kind][j] for r in R]) - mP, mN - mP, B=1)[0] for j in range(len(R[0]["ctrl"][kind]))]
        o[f"ctrl_{kind}"] = dict(mean=round(float(np.mean(fr)), 3), max=round(float(np.max(fr)), 3), all=fr)
    o["gen_F1_vs_initial"] = {k: boot_mean([r["gen"][k]["f1_vs_a0"] for r in R]) for k in R[0]["gen"]}
    o["gen_exact_repeat"] = {k: round(float(np.mean([r["gen"][k]["text"].strip() == r["a0"].strip() for r in R])), 3) for k in R[0]["gen"]}
    out["step11_open_ended"] = o
# ---------------- step 12
R = read_jsonl(f"{PROJECT}/runs/12_order/test.jsonl")
if R:
    ch = lambda pr, r: pr[1] != r["ia0"]
    mN = np.array([r["base"]["N2"][0] for r in R]); mP = np.array([r["base"]["P"][0] for r in R])
    o = dict(n=len(R), change_N2=boot_mean([ch(r["base"]["N2"], r) for r in R]), change_P=boot_mean([ch(r["base"]["P"], r) for r in R]),
             initial_acc=round(float(np.mean([r["ia0"] == r["correct"] for r in R])), 3), P2N={}, N2P={})
    for k in R[0]["P2N"]:
        if k.startswith("rand"): continue
        o["P2N"][k] = dict(frac=boot_frac(np.array([r["P2N"][k][0] for r in R]) - mP, mN - mP), change=boot_mean([ch(r["P2N"][k], r) for r in R]))
    for k in R[0]["N2P"]:
        o["N2P"][k] = dict(frac=boot_frac(np.array([r["N2P"][k][0] for r in R]) - mN, mP - mN), change=boot_mean([ch(r["N2P"][k], r) for r in R]))
    rk = [k for k in R[0]["P2N"] if k.startswith("rand")]
    o["P2N_rand10"] = dict(frac=[boot_frac(np.array([r["P2N"][k][0] for r in R]) - mP, mN - mP, B=1)[0] for k in rk],
                           change=[round(float(np.mean([ch(r["P2N"][k], r) for r in R])), 3) for k in rk])
    out["step12_option_order"] = o
json.dump(out, open(out_path("runs/summary_11_12.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
