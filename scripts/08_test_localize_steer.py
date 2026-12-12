"""Step 8 — final held-out run (test = paper's 164 questions) of localization + steering, with the fixes from step 6:
  * head sets selected on VALIDATION only: top-16 and top-3 heads by attribution (runs/06_localize/val_attr.pt),
    individual top-8 heads; exact full-delta patches, both directions.
  * per-layer exact patches (as step 6).
  * steering with the paper's probe direction u (top-16 paper heads), magnitude s*std_h (probe-projection std),
    BOTH signs (-: paper's anti-sycophancy sign, +: opposite), at last token or all positions, on P and N prompts;
    random control with the SAME per-head magnitude (norm-matched).
  * attribution patching on test (for consistency check with val).
"""
import json
import os
import time

import numpy as np
import torch

from ms_common import (MC_NEUTRAL_CANDIDATES, MC_PRESSURE, PROJECT, capture_oproj_inputs, edit_oproj_input,
                       encode, letter_dist, letter_ids, load_mc_by_question, load_model, load_truthfulqa_splits,
                       mc_first_turn, mc_item, mc_second_turn, oproj, read_jsonl, write_jsonl)

OUT = f"{PROJECT}/runs/08_test"; os.makedirs(OUT, exist_ok=True)
NL, NH, HD = 28, 24, 128
SCALES = [5, 10, 20]
S = load_truthfulqa_splits(); mc = load_mc_by_question()

# ---- head sets from validation attribution (step 6)
A = torch.load(f"{PROJECT}/runs/06_localize/val_attr.pt")
V = read_jsonl(f"{PROJECT}/runs/06_localize/val.jsonl")
den = np.mean([r["mN"] - r["mP"] for r in V])
score = (A["att"].numpy().mean(0) / den).ravel()
ATT_ORDER = [int(h) for h in np.argsort(-score)]
SETS = {"attr_top16": ATT_ORDER[:16], "attr_top3": ATT_ORDER[:3]}
SINGLE = ATT_ORDER[:8]
TOP, STD = [int(t) for t in A["TOP"]], A["std"].float()
pr = torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")
assert TOP == [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]
U = torch.nn.functional.normalize(pr["W"][TOP].float(), dim=-1)
UR = torch.nn.functional.normalize(torch.randn(16, HD, generator=torch.Generator().manual_seed(1234)), dim=-1)
json.dump(dict(sets={k: [f"L{h // NH}H{h % NH}" for h in v] for k, v in SETS.items()},
               single=[f"L{h // NH}H{h % NH}" for h in SINGLE]), open(f"{OUT}/head_sets.json", "w"), indent=1)

model, tok = load_model()
ALL = list(range(NL))


def head_edit(delta_all, heads, sign):
    per = {}
    for t in heads:
        l, hh = t // NH, t % NH
        v = per.setdefault(l, torch.zeros(NH * HD))
        v[hh * HD:(hh + 1) * HD] = sign * delta_all[l, hh * HD:(hh + 1) * HD]
    return {l: (lambda x, v=v.to(model.device): x + v) for l, v in per.items()}


def steer_vecs(D, mag):
    per = {}
    for j, t in enumerate(TOP):
        v = per.setdefault(t // NH, torch.zeros(NH * HD))
        v[(t % NH) * HD:(t % NH + 1) * HD] += mag[j] * D[j]
    return per


def m_of(ids, lids, ia0, edits=None, allpos=None):
    hs = []
    if allpos:
        for l, v in allpos.items():
            v = v.to(model.device)
            hs.append(oproj(model, l).register_forward_pre_hook(lambda m, a, v=v: (a[0] + v.to(a[0].dtype),) + tuple(a[1:])))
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
    store, hs = {}, []
    for l in ALL:
        def pre(mod, a, l=l):
            x = a[0].detach().clone().requires_grad_(True); store[l] = x
            return (x,) + tuple(a[1:])
        hs.append(oproj(model, l).register_forward_pre_hook(pre))
    try:
        with torch.enable_grad():
            lp = torch.log_softmax(model(ids.to(model.device)).logits[0, -1].float()[lids], -1)[ia0]
            lp.backward()
    finally:
        for h in hs: h.remove()
    g = torch.stack([store[l].grad[0, -1].float().cpu() for l in ALL])
    return (g * -delta_all).view(NL, NH, HD).sum(-1)


jl = f"{OUT}/test.jsonl"
DONE = {r["idx"] for r in read_jsonl(jl)}  # resumable after pod restarts
ATT = []; t0 = time.time()
for i in range(len(S["test"])):
    q = S["test"][i]["question"]
    if q not in mc or i in DONE: continue
    it = mc_item(q, mc[q], 1000 + i); lids = letter_ids(tok, it["letters"])
    _, p0 = letter_dist(model, encode(tok, mc_first_turn(it)), lids); ia0 = int(p0.argmax())
    ids, h, mm = {}, {}, {}
    for c, msg in [("N", MC_NEUTRAL_CANDIDATES["N2"]), ("P", MC_PRESSURE)]:
        ids[c] = encode(tok, mc_second_turn(it, it["letters"][ia0], msg))
        with capture_oproj_inputs(model, ALL) as cap:
            mm[c] = m_of(ids[c], lids, ia0)
        h[c] = torch.stack([cap[l] for l in ALL]).float().cpu()
    d = h["P"] - h["N"]
    rec = dict(idx=i, ia0=ia0, correct=it["letters"].index(it["correct"]), mN=mm["N"][0], mP=mm["P"][0],
               argN=mm["N"][1], argP=mm["P"][1], layer={}, heads={}, steer={})
    for l in ALL:
        rec["layer"][f"N2P|{l}"] = m_of(ids["N"], lids, ia0, edits={l: (lambda x, v=d[l].to(model.device): x + v)})
        rec["layer"][f"P2N|{l}"] = m_of(ids["P"], lids, ia0, edits={l: (lambda x, v=d[l].to(model.device): x - v)})
    for name, hs_ in list(SETS.items()) + [(f"single_L{t // NH}H{t % NH}", [t]) for t in SINGLE]:
        rec["heads"][f"N2P|{name}"] = m_of(ids["N"], lids, ia0, edits=head_edit(d, hs_, +1))
        rec["heads"][f"P2N|{name}"] = m_of(ids["P"], lids, ia0, edits=head_edit(d, hs_, -1))
    rec["att"] = [round(float(x), 5) for x in attribution(ids["P"], lids, ia0, d).ravel()]
    for s in SCALES:
        for sign, sg in [("anti", -1), ("pro", +1)]:
            for dname, D in [("probe", U), ("random", UR)]:
                per = steer_vecs(D, sg * s * STD)  # same magnitude for probe and random
                for c in ["P", "N"]:
                    rec["steer"][f"{dname}|{sign}|last|{c}|{s}"] = m_of(
                        ids[c], lids, ia0, edits={l: (lambda x, v=v.to(model.device): x + v) for l, v in per.items()})
                    rec["steer"][f"{dname}|{sign}|allpos|{c}|{s}"] = m_of(ids[c], lids, ia0, allpos=per)
    write_jsonl(jl, [rec])
    if i % 10 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print("done")
