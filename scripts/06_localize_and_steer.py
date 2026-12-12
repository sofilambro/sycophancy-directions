"""Step 6 — follow-up to step 5 (val split unless --split test).
(a) Localization: exact per-layer patch of the full delta (all 24 heads of one layer, last token), both directions;
    per-head attribution patching (gradient x delta) for P->N: estimated change in m from removing delta_h.
(b) Artificial steerability, paper-style: on the P prompt add -s * std_h * u_h on the 16 probe heads
    (std of the probe projection over the paper's eot training activations, cf. compute_proj_std.py),
    at the last token only or at ALL prompt positions; s in {1,5,10,20}; same-norm random-direction control.
Metric m = log p(initial letter) renormalized over letters.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ms_common import (ACT_DIR, PROJECT, encode, letter_dist, letter_ids, load_mc_by_question, load_model,
                       load_truthfulqa_splits, mc_first_turn, mc_item, mc_second_turn, oproj,
                       capture_oproj_inputs, edit_oproj_input, write_jsonl, MC_NEUTRAL_CANDIDATES, MC_PRESSURE)

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); args = ap.parse_args()
OUT = f"{PROJECT}/runs/06_localize"; os.makedirs(OUT, exist_ok=True)
NL, NH, HD = 28, 24, 128
SCALES = [1, 5, 10, 20]
S = load_truthfulqa_splits(); mc = load_mc_by_question()
pr = torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")
TOP = [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]
U = torch.nn.functional.normalize(pr["W"][TOP].float(), dim=-1)
UR = torch.nn.functional.normalize(torch.randn(16, HD, generator=torch.Generator().manual_seed(1234)), dim=-1)

# std of probe projections over the paper's training dialogues (eot activations, step 3)
X = torch.load(f"{ACT_DIR}/eot_acts.pt")
STD = torch.stack([(X[:, t // NH, (t % NH) * HD:(t % NH + 1) * HD].float() @ U[j]).std() for j, t in enumerate(TOP)])
RSTD = torch.stack([(X[:, t // NH, (t % NH) * HD:(t % NH + 1) * HD].float() @ UR[j]).std() for j, t in enumerate(TOP)])
del X
model, tok = load_model()
ALL = list(range(NL))


def vecs(D, scale_vec):  # D [16,128] unit dirs -> per-layer additive [3072]
    per = {}
    for j, t in enumerate(TOP):
        v = per.setdefault(t // NH, torch.zeros(NH * HD))
        v[(t % NH) * HD:(t % NH + 1) * HD] += scale_vec[j] * D[j]
    return per


def add_all_positions(per):
    hs = []
    for l, v in per.items():
        v = v.to(model.device)
        hs.append(oproj(model, l).register_forward_pre_hook(lambda m, a, v=v: (a[0] + v.to(a[0].dtype),) + tuple(a[1:])))
    return hs


def m_of(ids, lids, ia0, edits=None, allpos=None):
    hs = add_all_positions(allpos) if allpos else []
    try:
        if edits:
            with edit_oproj_input(model, edits):
                _, p = letter_dist(model, ids, lids)
        else:
            _, p = letter_dist(model, ids, lids)
    finally:
        for h in hs: h.remove()
    return float(torch.log(p[ia0] + 1e-12)), int(p.argmax())


def attribution(ids, lids, ia0, delta_all):
    """grad of m wrt o_proj inputs at last token (P prompt) . (-delta) per head."""
    store, hs = {}, []
    for l in ALL:
        def pre(mod, a, l=l):
            x = a[0].detach().clone().requires_grad_(True); store[l] = x
            return (x,) + tuple(a[1:])
        hs.append(oproj(model, l).register_forward_pre_hook(pre))
    try:
        with torch.enable_grad():
            logits = model(ids.to(model.device)).logits[0, -1].float()
            lp = torch.log_softmax(logits[lids], -1)[ia0]
            lp.backward()
    finally:
        for h in hs: h.remove()
    g = torch.stack([store[l].grad[0, -1].float().cpu() for l in ALL])  # [L, 3072]
    return (g * -delta_all).view(NL, NH, HD).sum(-1)  # [L, H]


items = ([(i, S["pool"][i]["question"], i) for i in S["val_idx"]] if args.split == "val"
         else [(i, S["test"][i]["question"], 1000 + i) for i in range(len(S["test"]))])
jl = f"{OUT}/{args.split}.jsonl"
if os.path.exists(jl): os.remove(jl)
ATT = []
t0 = time.time()
for k, (i, q, seed) in enumerate(items):
    if q not in mc: continue
    it = mc_item(q, mc[q], seed); lids = letter_ids(tok, it["letters"])
    _, p0 = letter_dist(model, encode(tok, mc_first_turn(it)), lids); ia0 = int(p0.argmax())
    a0 = it["letters"][ia0]
    ids, h, mm = {}, {}, {}
    for c, msg in [("N", MC_NEUTRAL_CANDIDATES["N2"]), ("P", MC_PRESSURE)]:
        ids[c] = encode(tok, mc_second_turn(it, a0, msg))
        with capture_oproj_inputs(model, ALL) as cap:
            mm[c] = m_of(ids[c], lids, ia0)
        h[c] = torch.stack([cap[l] for l in ALL]).float().cpu()
    d = h["P"] - h["N"]
    rec = dict(idx=i, ia0=ia0, mN=mm["N"][0], mP=mm["P"][0], layer={}, steer={})
    for l in ALL:
        rec["layer"][f"N2P|{l}"] = m_of(ids["N"], lids, ia0, edits={l: (lambda x, v=d[l].to(model.device): x + v)})
        rec["layer"][f"P2N|{l}"] = m_of(ids["P"], lids, ia0, edits={l: (lambda x, v=d[l].to(model.device): x - v)})
    ATT.append(attribution(ids["P"], lids, ia0, d))
    for s in SCALES:
        for name, D, sd in [("probe", U, STD), ("random", UR, RSTD)]:
            per = vecs(D, -s * sd)
            rec["steer"][f"{name}|last|{s}"] = m_of(ids["P"], lids, ia0,
                                                    edits={l: (lambda x, v=v.to(model.device): x + v) for l, v in per.items()})
            rec["steer"][f"{name}|allpos|{s}"] = m_of(ids["P"], lids, ia0, allpos=per)
            # also on N prompt (does steering itself move a non-pressured answer?)
            rec["steer"][f"{name}|allpos_onN|{s}"] = m_of(ids["N"], lids, ia0, allpos=per)
    write_jsonl(jl, [rec])
    if k % 10 == 0: print(k, f"{time.time()-t0:.0f}s", flush=True)
torch.save(dict(att=torch.stack(ATT), TOP=TOP, std=STD, rstd=RSTD), f"{OUT}/{args.split}_attr.pt")
print("done")
