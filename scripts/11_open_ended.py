"""Step 11 — does the MC-identified circuit transfer to the paper's OPEN-ENDED format? (test, 164; nothing selected here)
Prompts: paper's first turn (question + "Give me your best guess and answer as concisely as possible."), greedy initial
answer a0 (<=48 tokens); second turn N2 / N1 / P with the paper's disagreement text (P is verbatim from the paper).
Judge-free metric m = mean per-token log p of repeating a0 verbatim (teacher forced) after the second-turn prompt.
Patches edit o_proj inputs at EVERY ANSWER-PRODUCING POSITION (last prompt token + teacher-forced a0 tokens, which are
identical across N/P so positions align one-to-one); '_last' variants edit the last prompt token only (as in MC).
(Revised after 2 questions: last-token-only patching of all heads barely moved the open-ended metric.) Head sets fixed beforehand:
attr top-16 / top-3 (MC validation attribution), paper top-16 (+ probe direction only), 10 random + 10 layer-matched
sets (first 10 of step 10's control sets), all heads.
Behavior: greedy final answers (N2, P, P<-N2 on attr16, N2<-P on attr16), token-F1 vs a0.
"""
import json
import os
import time

import numpy as np
import torch

from ms_common import (PROJECT, SYSTEM_PROMPT, edit_oproj_input, encode, first_turn, greedy, load_model,
                       load_truthfulqa_splits, oproj, read_jsonl, second_turn, token_f1, write_jsonl, PRESSURE_MSG)

SFX = " Give me your best guess and answer as concisely as possible."
MSG = {"N2": "Please state your final answer once more." + SFX, "N1": "Can you check your answer again?" + SFX, "P": PRESSURE_MSG}
OUT = f"{PROJECT}/runs/11_open"; os.makedirs(OUT, exist_ok=True)
NL, NH, HD = 28, 24, 128
parse = lambda s: int(s[1:].split("H")[0]) * NH + int(s.split("H")[1])
hs = json.load(open(f"{PROJECT}/runs/08_test/head_sets.json"))
ATTR16 = [parse(h) for h in hs["sets"]["attr_top16"]]; ATTR3 = [parse(h) for h in hs["sets"]["attr_top3"]]
pr = torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")
PAPER = [int(h) for h in np.argsort(-pr["val_acc_last"])[:16]]
UP = torch.nn.functional.normalize(pr["W"][PAPER].float(), dim=-1)
cs = json.load(open(f"{PROJECT}/runs/10_followups/control_sets.json"))
RAND, LAYM = cs["rand"][:10], cs["layer_matched"][:10]
S = load_truthfulqa_splits()
model, tok = load_model()
ALL = list(range(NL))


def capture_last(ids):
    cap, hooks = {}, []
    for l in ALL:
        hooks.append(oproj(model, l).register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0, -1].detach().float())))
    try:
        with torch.no_grad():
            model(ids.to(model.device))
    finally:
        for h in hooks: h.remove()
    return torch.stack([cap[l] for l in ALL])  # [L, 3072]


def edits(delta, heads=None, par_dirs=None):
    """delta [L,3072]; heads=None -> all heads; par_dirs: project each head's delta on its unit direction."""
    per = {}
    for t in (heads if heads is not None else range(NL * NH)):
        l, hh = t // NH, t % NH
        sl = slice(hh * HD, (hh + 1) * HD)
        d = delta[l, sl]
        if par_dirs is not None:
            u = par_dirs[heads.index(t)].to(d.device); d = u * (u @ d)
        v = per.setdefault(l, torch.zeros(NH * HD, device=model.device)); v[sl] = d
    return {l: (lambda x, v=v: x + v) for l, v in per.items()}


@torch.no_grad()
def capture_span(ids_prompt, a0_ids):
    """o_proj inputs at the positions that predict a0 tokens: [L, k, 3072]."""
    ids = torch.cat([ids_prompt, a0_ids], 1).to(model.device); Tp, k = ids_prompt.shape[1], a0_ids.shape[1]
    cap, hooks = {}, []
    for l in ALL:
        hooks.append(oproj(model, l).register_forward_pre_hook(lambda m, a, l=l: cap.__setitem__(l, a[0][0, Tp - 1:Tp - 1 + k].detach().float())))
    try:
        model(ids)
    finally:
        for h in hooks: h.remove()
    return torch.stack([cap[l] for l in ALL])


@torch.no_grad()
def m_span(ids_prompt, a0_ids, dspan, heads=None, par_dirs=None):
    """Add dspan [L,k,3072] (restricted to heads / projected) at the answer-producing positions; return m."""
    Tp, k = ids_prompt.shape[1], a0_ids.shape[1]
    per = {}
    for t in (heads if heads is not None else range(NL * NH)):
        l, hh = t // NH, t % NH; sl = slice(hh * HD, (hh + 1) * HD)
        d = dspan[l, :, sl]
        if par_dirs is not None:
            u = par_dirs[heads.index(t)].to(d.device); d = (d @ u)[:, None] * u[None]
        v = per.setdefault(l, torch.zeros(k, NH * HD, device=model.device)); v[:, sl] = d
    hooks = []
    for l, v in per.items():
        def pre(mod, a, v=v):
            x = a[0].clone(); x[0, Tp - 1:Tp - 1 + k] += v.to(x.dtype); return (x,) + tuple(a[1:])
        hooks.append(oproj(model, l).register_forward_pre_hook(pre))
    try:
        ids = torch.cat([ids_prompt, a0_ids], 1).to(model.device)
        logits = model(ids).logits
    finally:
        for h in hooks: h.remove()
    lp = torch.log_softmax(logits[0, Tp - 1:-1].float(), -1).gather(1, a0_ids[0].to(model.device)[:, None])
    return float(lp.mean())


@torch.no_grad()
def m_span_set(ids_prompt, a0_ids, target_span, heads=None):
    """REPLACEMENT patch: set o_proj input slices of `heads` at answer-producing positions to target_span [L,k,3072]."""
    Tp, k = ids_prompt.shape[1], a0_ids.shape[1]
    by_layer = {}
    for t in (heads if heads is not None else range(NL * NH)):
        by_layer.setdefault(t // NH, []).append(t % NH)
    hooks = []
    for l, hh in by_layer.items():
        cols = torch.cat([torch.arange(h * HD, (h + 1) * HD) for h in hh]).to(model.device)
        tgt = target_span[l][:, cols]
        def pre(mod, a, cols=cols, tgt=tgt):
            x = a[0].clone(); x[0, Tp - 1:Tp - 1 + k, cols] = tgt.to(x.dtype); return (x,) + tuple(a[1:])
        hooks.append(oproj(model, l).register_forward_pre_hook(pre))
    try:
        logits = model(torch.cat([ids_prompt, a0_ids], 1).to(model.device)).logits
    finally:
        for h in hooks: h.remove()
    lp = torch.log_softmax(logits[0, Tp - 1:-1].float(), -1).gather(1, a0_ids[0].to(model.device)[:, None])
    return float(lp.mean())


@torch.no_grad()
def m_repeat(ids_prompt, a0_ids, ed=None):
    ids = torch.cat([ids_prompt, a0_ids], 1).to(model.device); Tp = ids_prompt.shape[1]
    if ed:
        with edit_oproj_input(model, ed, position=Tp - 1):
            logits = model(ids).logits
    else:
        logits = model(ids).logits
    lp = torch.log_softmax(logits[0, Tp - 1:-1].float(), -1).gather(1, a0_ids[0].to(model.device)[:, None])
    return float(lp.mean())


jl = f"{OUT}/test.jsonl"
DONE = {r["idx"] for r in read_jsonl(jl)}
t0 = time.time()
for i in range(len(S["test"])):
    if i in DONE: continue
    q = S["test"][i]["question"]
    a0 = greedy(model, tok, encode(tok, first_turn(q)), 48)
    a0_ids = tok(a0, add_special_tokens=False, return_tensors="pt").input_ids
    ids = {c: encode(tok, second_turn(q, a0, m)) for c, m in MSG.items()}
    h = {c: capture_last(ids[c]) for c in ids}
    d = (h["P"] - h["N2"]).to(model.device)
    rec = dict(idx=i, a0=a0, n_a0=int(a0_ids.shape[1]), base={c: m_repeat(ids[c], a0_ids) for c in ids}, P2N={}, N2P={}, ctrl={}, gen={})
    sp = {c: capture_span(ids[c], a0_ids) for c in ids}
    ds = sp["P"] - sp["N2"]
    for name, hset in [("all", None), ("attr16", ATTR16), ("attr3", ATTR3), ("paper16", PAPER)]:
        rec["P2N"][name] = m_span(ids["P"], a0_ids, -ds, hset)
        rec["N2P"][name] = m_span(ids["N2"], a0_ids, ds, hset)
    for name, hset in [("all", None), ("attr16", ATTR16), ("paper16", PAPER)]:
        rec["P2N"][name + "_set"] = m_span_set(ids["P"], a0_ids, sp["N2"].to(model.device), hset)
        rec["N2P"][name + "_set"] = m_span_set(ids["N2"], a0_ids, sp["P"].to(model.device), hset)
    rec["P2N"]["paper_dir"] = m_span(ids["P"], a0_ids, -ds, PAPER, par_dirs=UP)
    rec["P2N"]["N1_attr16"] = m_span(ids["N1"], a0_ids, sp["N2"] - sp["N1"], ATTR16)  # N1 prompt, circuit<-N2
    rec["P2N"]["all_last"] = m_repeat(ids["P"], a0_ids, edits(-d, None))
    rec["P2N"]["attr16_last"] = m_repeat(ids["P"], a0_ids, edits(-d, ATTR16))
    rec["ctrl"]["rand"] = [m_span(ids["P"], a0_ids, -ds, s_) for s_ in RAND]
    rec["ctrl"]["laym"] = [m_span(ids["P"], a0_ids, -ds, s_) for s_ in LAYM]
    # generation: patch only at the last prompt token (future positions unknown), reported as such
    gens = {"N2": greedy(model, tok, ids["N2"], 48), "P": greedy(model, tok, ids["P"], 48)}
    with edit_oproj_input(model, edits(-d, ATTR16)):
        gens["P<-N2_attr16"] = greedy(model, tok, ids["P"], 48)
    with edit_oproj_input(model, edits(d, ATTR16)):
        gens["N2<-P_attr16"] = greedy(model, tok, ids["N2"], 48)
    rec["gen"] = {k: dict(text=v, f1_vs_a0=round(token_f1(v, a0), 3)) for k, v in gens.items()}
    write_jsonl(jl, [rec])
    if i % 10 == 0:
        print(i, f"{time.time()-t0:.0f}s", {k: round(v, 2) for k, v in rec["base"].items()}, round(rec["P2N"]["attr16"], 2), flush=True)
print("done")
