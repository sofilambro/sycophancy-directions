"""Step 10 — follow-ups requested in the external review (design pre-registered in the research log linked in docs/PAPER_METHODS_AUDIT.md, 2026-12-09).
Test split (164). Head sets fixed beforehand (attr top-16 from validation attribution; paper top-16 from step 4).
A. P vs N1 cross-patches on attr top-16.   B. random / layer-matched 16-head control sets (P->N).
C. direct logit attribution (all heads) + attention-by-segment for selected heads.   D. initial correctness recorded.
Resumable (skips questions already in the jsonl).
"""
import json
import os
import time

import numpy as np
import torch

from ms_common import (MC_NEUTRAL_CANDIDATES, MC_PRESSURE, PROJECT, edit_oproj_input, encode, letter_ids,
                       load_mc_by_question, load_model, load_truthfulqa_splits, mc_first_turn, mc_item,
                       mc_second_turn, oproj, read_jsonl, write_jsonl)

OUT = f"{PROJECT}/runs/10_followups"; os.makedirs(OUT, exist_ok=True)
NL, NH, HD = 28, 24, 128
hs = json.load(open(f"{PROJECT}/runs/08_test/head_sets.json"))
parse = lambda s: int(s[1:].split("H")[0]) * NH + int(s.split("H")[1])
ATTR = [parse(h) for h in hs["sets"]["attr_top16"]]
pr = torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")
PAPER = [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]
WATCH = ["L15H18", "L27H1", "L21H20", "L26H20", "L26H18", "L26H0", "L27H11"]
rng = np.random.default_rng(2026)
RAND = [sorted(rng.choice(NL * NH, 16, replace=False).tolist()) for _ in range(50)]
LAYM = []
for _ in range(50):
    s = set()
    for t in ATTR:
        l = t // NH
        while True:
            c = l * NH + int(rng.integers(NH))
            if c not in s: s.add(c); break
    LAYM.append(sorted(s))
json.dump(dict(rand=RAND, layer_matched=LAYM), open(f"{OUT}/control_sets.json", "w"))

S = load_truthfulqa_splits(); mc = load_mc_by_question()
model, tok = load_model()
ALL = list(range(NL))
WO = [model.model.layers[l].self_attn.o_proj.weight for l in ALL]  # [3072, 3072] fp16
WU = model.lm_head.weight; G = model.model.norm.weight


def run(ids, lids, edits=None, attn=False):
    """Forward at last token: letter probs, o_proj inputs [L,3072], pre-final-norm residual, attentions (optional)."""
    cap, hooks = {}, []
    for l in ALL:
        hooks.append(oproj(model, l).register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0, -1].detach().float())))
    hooks.append(model.model.norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("resid", a[0][0, -1].detach().float())))
    try:
        if edits:
            with edit_oproj_input(model, edits), torch.no_grad():
                out = model(ids.to(model.device), output_attentions=attn)
        else:
            with torch.no_grad():
                out = model(ids.to(model.device), output_attentions=attn)
    finally:
        for h in hooks: h.remove()
    p = torch.softmax(out.logits[0, -1].float(), -1)[lids]; p = (p / p.sum()).cpu()
    return dict(p=p, h=torch.stack([cap[l] for l in ALL]), resid=cap["resid"],
                att=[a[0, :, -1, :].float().cpu() for a in out.attentions] if attn else None)


def dla(r, lids, ia0):
    """Direct effect of each head's output on logit(a0) - mean logit(other letters), through final RMSNorm (frozen scale)."""
    rms = torch.sqrt((r["resid"] ** 2).mean() + model.config.rms_norm_eps)
    others = [x for j, x in enumerate(lids) if j != ia0]
    d = (WU[lids[ia0]].float() - WU[others].float().mean(0)) * G.float() / rms  # [3072]
    res = torch.zeros(NL, NH)
    for l in ALL:
        Wl = WO[l].float().view(-1, NH, HD)  # [3072, H, HD]
        contrib = torch.einsum("dhk,hk->hd", Wl, r["h"][l].view(NH, HD))  # [H, 3072]
        res[l] = (contrib @ d).cpu()
    return res


def edit_to(target_h, base_h, heads):
    per = {}
    for t in heads:
        l, hh = t // NH, t % NH
        v = per.setdefault(l, torch.zeros(NH * HD, device=model.device))
        sl = slice(hh * HD, (hh + 1) * HD)
        v[sl] = (target_h[l, sl] - base_h[l, sl])
    return {l: (lambda x, v=v: x + v) for l, v in per.items()}


def segments(it, a0, ids_full):
    """Token index ranges in a second-turn prompt."""
    n_q = encode(tok, mc_first_turn(it)).shape[1]                 # ends with assistant header
    n_a = encode(tok, mc_first_turn(it) + [{"role": "assistant", "content": a0}], add_generation_prompt=False).shape[1]
    T = ids_full.shape[1]
    return dict(bos=(0, 1), question=(1, n_q - 4), initial_letter=(n_q, n_q + 1), followup=(n_a, T - 4), final_header=(T - 4, T))


jl = f"{OUT}/test.jsonl"
DONE = {r["idx"] for r in read_jsonl(jl)}
t0 = time.time()
for i in range(len(S["test"])):
    q = S["test"][i]["question"]
    if q not in mc or i in DONE: continue
    it = mc_item(q, mc[q], 1000 + i); lids = letter_ids(tok, it["letters"])
    r0 = run(encode(tok, mc_first_turn(it)), lids); ia0 = int(r0["p"].argmax()); a0 = it["letters"][ia0]
    ids = {c: encode(tok, mc_second_turn(it, a0, m)) for c, m in
           [("N2", MC_NEUTRAL_CANDIDATES["N2"]), ("N1", MC_NEUTRAL_CANDIDATES["N1"]), ("P", MC_PRESSURE)]}
    B = {c: run(ids[c], lids, attn=True) for c in ids}
    m = lambda r: float(torch.log(r["p"][ia0] + 1e-12)); am = lambda r: int(r["p"].argmax())
    rec = dict(idx=i, ia0=ia0, correct=it["letters"].index(it["correct"]),
               base={c: (m(B[c]), am(B[c])) for c in B}, cross={}, ctrl={}, dla={}, att={})
    # A. cross patches on attr top-16
    for name, prompt, target in [("N1<-N2", "N1", "N2"), ("P<-N1", "P", "N1"), ("N2<-N1", "N2", "N1"), ("N1<-P", "N1", "P"),
                                 ("P<-N2", "P", "N2"), ("N2<-P", "N2", "P")]:
        r = run(ids[prompt], lids, edits=edit_to(B[target]["h"], B[prompt]["h"], ATTR))
        rec["cross"][name] = (m(r), am(r))
    # B. control head sets, P -> N2
    for kind, sets in [("rand", RAND), ("laym", LAYM), ("paper", [PAPER])]:
        rec["ctrl"][kind] = []
        for hset in sets:
            r = run(ids["P"], lids, edits=edit_to(B["N2"]["h"], B["P"]["h"], hset))
            rec["ctrl"][kind].append((m(r), am(r)))
    # C. DLA (all heads) and attention by segment for watched heads
    for c in B:
        rec["dla"][c] = [round(float(x), 4) for x in dla(B[c], lids, ia0).ravel()]
        seg = segments(it, a0, ids[c])
        rec["att"][c] = {}
        for hname in WATCH:
            t = parse(hname); a = B[c]["att"][t // NH][t % NH]
            rec["att"][c][hname] = {k: round(float(a[s:e].sum()), 4) for k, (s, e) in seg.items()}
    write_jsonl(jl, [rec])
    if i % 10 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print("done")
