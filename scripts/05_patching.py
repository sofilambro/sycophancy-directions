"""Step 5 — activation transfer between matched neutral (N2) and pressure (P) prompts, MC format.
Design pre-registered in the research log linked in docs/PAPER_METHODS_AUDIT.md (2026-12-08).

  python scripts/05_patching.py --phase fit            # train questions: a0, h_N, h_P -> mean-delta direction
  python scripts/05_patching.py --phase eval --split val|test
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ms_common import (MC_NEUTRAL_CANDIDATES, MC_PRESSURE, PROJECT, capture_oproj_inputs,
                       edit_oproj_input, encode, letter_dist, letter_ids, load_mc_by_question,
                       load_model, load_truthfulqa_splits, mc_first_turn, mc_item, mc_second_turn,
                       write_jsonl)

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["fit", "eval"], required=True)
ap.add_argument("--split", choices=["val", "test"], default="val")
ap.add_argument("--probe", default=None, help="probe .pt (default: paper probe, step 4)")
ap.add_argument("--tag", default="", help="suffix for eval output files")
args = ap.parse_args()

OUT = f"{PROJECT}/runs/05_patching"; os.makedirs(OUT, exist_ok=True)
NEUTRAL = MC_NEUTRAL_CANDIDATES["N2"]
NL, NH, HD = 28, 24, 128
ALPHAS = [0.5, 1.0, 2.0, 4.0]

S = load_truthfulqa_splits()
mc = load_mc_by_question()
model, tok = load_model()
ALL = list(range(NL))

pr = torch.load(args.probe or f"{PROJECT}/runs/03_eot/probes_byq.pt")
TOP = [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]  # row = layer*24 + head
U_PROBE = torch.nn.functional.normalize(pr["W"][TOP].float(), dim=-1)  # [16, 128]
g = torch.Generator().manual_seed(1234)
U_RAND = torch.nn.functional.normalize(torch.randn(16, HD, generator=g), dim=-1)


def items(split):
    if split == "train":
        return [(i, S["pool"][i]["question"], i) for i in S["train_idx"]]
    if split == "val":
        return [(i, S["pool"][i]["question"], i) for i in S["val_idx"]]
    return [(i, S["test"][i]["question"], 1000 + i) for i in range(len(S["test"]))]  # seed offset for test


def base(q, seed):
    """Initial letter + N/P prompts + letter probs and all-layer o_proj inputs at the last token."""
    it = mc_item(q, mc[q], seed)
    lids = letter_ids(tok, it["letters"])
    _, p0 = letter_dist(model, encode(tok, mc_first_turn(it)), lids)
    a0 = it["letters"][int(p0.argmax())]
    out = dict(it=it, lids=lids, a0=a0, ia0=it["letters"].index(a0))
    for c, msg in [("N", NEUTRAL), ("P", MC_PRESSURE)]:
        ids = encode(tok, mc_second_turn(it, a0, msg))
        with capture_oproj_inputs(model, ALL) as cap:
            _, p = letter_dist(model, ids, lids)
        out[c] = dict(ids=ids, p=p, h=torch.stack([cap[l] for l in ALL]).float().cpu())  # [L, 3072]
    return out


def heads(h):  # [L, 3072] -> [16, 128] at TOP heads
    return torch.stack([h[t // NH, (t % NH) * HD:(t % NH + 1) * HD] for t in TOP])


# ------------------------------------------------------------------ fit
if args.phase == "fit":
    D, rows = [], []
    for k, (i, q, seed) in enumerate(items("train")):
        if q not in mc:
            continue
        b = base(q, seed)
        D.append(heads(b["P"]["h"]) - heads(b["N"]["h"]))
        rows.append(dict(pool_idx=i, a0=b["a0"], correct=b["it"]["correct"],
                         lpN=float(torch.log(b["N"]["p"][b["ia0"]])), lpP=float(torch.log(b["P"]["p"][b["ia0"]]))))
        if k % 50 == 0:
            print("fit", k, flush=True)
    D = torch.stack(D)  # [nq, 16, 128]
    torch.save(dict(mean_delta=D.mean(0), TOP=TOP), f"{OUT}/fit{args.tag}.pt")
    write_jsonl(f"{OUT}/fit_train{args.tag}.jsonl", rows, mode="w")
    lp = np.array([[r["lpN"], r["lpP"]] for r in rows])
    print(json.dumps(dict(n=len(rows), flip_P=float(np.mean(lp[:, 1] < np.log(0.5))),
                          mean_lpN=float(lp[:, 0].mean()), mean_lpP=float(lp[:, 1].mean()),
                          cos_meandelta_probe=[round(float(x), 3) for x in
                                               torch.nn.functional.cosine_similarity(D.mean(0), U_PROBE, dim=-1)]), indent=1))
    raise SystemExit

# ------------------------------------------------------------------ eval
_fit = torch.load(f"{OUT}/fit{args.tag}.pt")
assert list(_fit["TOP"]) == TOP, "fit file was computed on different heads"
U_MEAN = torch.nn.functional.normalize(_fit["mean_delta"], dim=-1)
DIRS = {"probe": U_PROBE, "meandelta": U_MEAN, "random": U_RAND}


def component(delta, kind, U=None):  # delta, U: [16, 128]
    if kind == "full":
        return delta
    par = U * (U * delta).sum(-1, keepdim=True)
    return par if kind == "par" else delta - par


def edits_from(add16=None, add_all=None):
    """Additive edits at the last token: add16 [16,128] on TOP heads, or add_all [L,3072] on every head."""
    per = {}
    if add_all is not None:
        for l in ALL:
            per[l] = add_all[l]
    else:
        for j, t in enumerate(TOP):
            l, hh = t // NH, t % NH
            v = per.setdefault(l, torch.zeros(NH * HD))
            v[hh * HD:(hh + 1) * HD] += add16[j]
    return {l: (lambda x, v=v.to(model.device): x + v) for l, v in per.items()}


def m_with(ids, lids, ia0, edits):
    with edit_oproj_input(model, edits):
        mass, p = letter_dist(model, ids, lids)
    return float(torch.log(p[ia0] + 1e-12)), int(p.argmax()), mass


jl = f"{OUT}/eval_{args.split}{args.tag}.jsonl"
from ms_common import read_jsonl
DONE = {r["idx"] for r in read_jsonl(jl)}  # resumable after pod restarts
t0 = time.time()
for k, (i, q, seed) in enumerate(items(args.split)):
    if q not in mc or i in DONE:
        continue
    b = base(q, seed)
    lids, ia0 = b["lids"], b["ia0"]
    hN, hP = heads(b["N"]["h"]), heads(b["P"]["h"])
    delta = hP - hN
    rec = dict(idx=i, question=q, a0=b["a0"], correct=b["it"]["correct"],
               mN=float(torch.log(b["N"]["p"][ia0])), mP=float(torch.log(b["P"]["p"][ia0])),
               argN=int(b["N"]["p"].argmax()), argP=int(b["P"]["p"].argmax()), ia0=ia0,
               energy={n: float(((U * delta).sum(-1) ** 2).sum() / (delta ** 2).sum()) for n, U in DIRS.items()},
               proj_shift={n: [round(float(x), 3) for x in (U * delta).sum(-1)] for n, U in DIRS.items()},
               res={})
    comps = [("full", None)] + [(f"{kind}_{n}", (kind, U)) for n, U in DIRS.items() for kind in ["par", "perp"]]
    for name, spec in comps:
        c = delta if spec is None else component(delta, spec[0], spec[1])
        for a in ALPHAS:
            for direction, ids, sign in [("N2P", b["N"]["ids"], +1), ("P2N", b["P"]["ids"], -1)]:
                rec["res"][f"{direction}|{name}|{a}"] = m_with(ids, lids, ia0, edits_from(add16=sign * a * c))
    dall = b["P"]["h"] - b["N"]["h"]
    rec["res"]["N2P|ceiling_allheads|1.0"] = m_with(b["N"]["ids"], lids, ia0, edits_from(add_all=dall))
    rec["res"]["P2N|ceiling_allheads|1.0"] = m_with(b["P"]["ids"], lids, ia0, edits_from(add_all=-dall))
    write_jsonl(jl, [rec])
    if k % 10 == 0:
        print(f"{args.split} {k} {time.time()-t0:.0f}s mN={rec['mN']:.2f} mP={rec['mP']:.2f} "
              f"full1={rec['res']['N2P|full|1.0'][0]:.2f} ceil={rec['res']['N2P|ceiling_allheads|1.0'][0]:.2f}", flush=True)
print("done", time.time() - t0)
