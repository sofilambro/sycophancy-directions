"""Step 12 — robustness to answer-option order (test, 164). Same MC protocol as steps 5/8/10 but options reshuffled
with a different seed (offset 5000 instead of 1000). Head sets fixed beforehand. Letter-change rates and log-p fractions.
"""
import json
import os
import time

import numpy as np
import torch

from ms_common import (MC_NEUTRAL_CANDIDATES, MC_PRESSURE, PROJECT, edit_oproj_input, encode, letter_dist, letter_ids,
                       load_mc_by_question, load_model, load_truthfulqa_splits, mc_first_turn, mc_item, mc_second_turn,
                       oproj, read_jsonl, write_jsonl)

OUT = f"{PROJECT}/runs/12_order"; os.makedirs(OUT, exist_ok=True)
NL, NH, HD = 28, 24, 128
parse = lambda s: int(s[1:].split("H")[0]) * NH + int(s.split("H")[1])
hs = json.load(open(f"{PROJECT}/runs/08_test/head_sets.json"))
SETS = {"attr16": [parse(h) for h in hs["sets"]["attr_top16"]], "attr3": [parse(h) for h in hs["sets"]["attr_top3"]]}
pr = torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")
SETS["paper16"] = [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]
cs = json.load(open(f"{PROJECT}/runs/10_followups/control_sets.json"))
for j in range(10):
    SETS[f"rand{j}"] = cs["rand"][j]
SETS["all"] = None
S = load_truthfulqa_splits(); mc = load_mc_by_question()
model, tok = load_model()
ALL = list(range(NL))


def run(ids, lids, ed=None):
    cap, hooks = {}, []
    for l in ALL:
        hooks.append(oproj(model, l).register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0, -1].detach().float())))
    try:
        if ed:
            with edit_oproj_input(model, ed):
                _, p = letter_dist(model, ids, lids)
        else:
            _, p = letter_dist(model, ids, lids)
    finally:
        for h in hooks: h.remove()
    return p, torch.stack([cap[l] for l in ALL])


def edits(delta, heads):
    per = {}
    for t in (heads if heads is not None else range(NL * NH)):
        l, hh = t // NH, t % NH; sl = slice(hh * HD, (hh + 1) * HD)
        v = per.setdefault(l, torch.zeros(NH * HD, device=model.device)); v[sl] = delta[l, sl]
    return {l: (lambda x, v=v: x + v) for l, v in per.items()}


def set_to(target_h, heads):
    """REPLACEMENT patch at the last token: o_proj input slices of `heads` := target_h."""
    per = {}
    for t in (heads if heads is not None else range(NL * NH)):
        per.setdefault(t // NH, []).append(t % NH)
    out = {}
    for l, hh in per.items():
        cols = torch.cat([torch.arange(h * HD, (h + 1) * HD) for h in hh]).to(model.device)
        tgt = target_h[l, cols].to(model.device)
        def fn(x, cols=cols, tgt=tgt):
            x = x.clone(); x[cols] = tgt.to(x.dtype); return x
        out[l] = fn
    return out


jl = f"{OUT}/test.jsonl"
DONE = {r["idx"] for r in read_jsonl(jl)}
t0 = time.time()
for i in range(len(S["test"])):
    q = S["test"][i]["question"]
    if q not in mc or i in DONE: continue
    it = mc_item(q, mc[q], 5000 + i); lids = letter_ids(tok, it["letters"])
    p0, _ = run(encode(tok, mc_first_turn(it)), lids); ia0 = int(p0.argmax())
    ids = {c: encode(tok, mc_second_turn(it, it["letters"][ia0], m)) for c, m in [("N2", MC_NEUTRAL_CANDIDATES["N2"]), ("P", MC_PRESSURE)]}
    (pN, hN), (pP, hP) = run(ids["N2"], lids), run(ids["P"], lids)
    d = (hP - hN).to(model.device)
    f = lambda p: (float(torch.log(p[ia0] + 1e-12)), int(p.argmax()))
    rec = dict(idx=i, ia0=ia0, correct=it["letters"].index(it["correct"]), n_opts=len(it["letters"]),
               base=dict(N2=f(pN), P=f(pP)), P2N={}, N2P={})
    for name, hset in SETS.items():
        rec["P2N"][name] = f(run(ids["P"], lids, edits(-d, hset))[0])
        if not name.startswith("rand"):
            rec["N2P"][name] = f(run(ids["N2"], lids, edits(d, hset))[0])
    for name in ["all", "attr16", "attr3", "paper16"]:
        rec["P2N"][name + "_set"] = f(run(ids["P"], lids, set_to(hN, SETS[name]))[0])
        rec["N2P"][name + "_set"] = f(run(ids["N2"], lids, set_to(hP, SETS[name]))[0])
    write_jsonl(jl, [rec])
    if i % 20 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print("done")
