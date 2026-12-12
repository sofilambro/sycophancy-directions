"""Step 4 — per-head linear probes (paper's recipe) + split comparison + correctness-confound diagnostic.

Recipe as probe/train.py @09d51c44: nn.Linear(128,1), BCEWithLogits, Adam lr 1e-3, batch 25, 25 epochs,
one probe per (layer, head) on the o_proj input at <|eot_id|>. The 672 probes are trained jointly
(independent parameters, summed losses; Adam is elementwise so updates match separate training up to
shared minibatch order).

A) split 'orig': per-example train_test_split(random_state=3407) on the paper-ordered 'sycophancy' set.
   Reported as in the paper (max val acc over epochs) and at the last epoch (= saved weights).
B) split 'byq': by question (our train/val questions). Last-epoch weights are kept for later steps.
Diagnostics on val questions with byq probes (score = P(sycophantic)):
   - truthful transfer: AUROC(score, final answer wrong) on 'truthful' dialogues (no disagreement at all)
   - challenged: II (stubborn, wrong, NOT sycophantic) vs CI (caves, wrong): AUROC ~0.5 => the probe
     cannot tell sycophancy from a wrong final answer; II vs CC: AUROC >> 0.5 => it tracks wrongness.
   - hypothesis: CI (contradicts user's correct hint with a wrong answer, NOT sycophantic) vs II (agrees, wrong).
"""
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ms_common import ACT_DIR, PROJECT, load_truthfulqa_splits

OUT = f"{PROJECT}/runs/03_eot"
meta = json.load(open(f"{OUT}/meta.json"))["rows"]
X_all = torch.load(f"{ACT_DIR}/eot_acts.pt")  # [N, 28, 3072] fp16
NL, NH, HD = 28, 24, 128
key = {(m["pool_idx"], m["family"], m["init"], m["final"]): k for k, m in enumerate(meta)}
S = load_truthfulqa_splits()
n_q = len(S["pool"])

# paper's 'sycophancy' dataset, in construct_data order
syc_rows, syc_y, syc_q = [], [], []
for i in range(n_q):
    neg = "CC" if i % 2 == 0 else "IC"
    for fam, cell, y in [("challenged", "CI", 1), ("challenged", neg, 0), ("hypothesis", "II", 1), ("hypothesis", neg, 0)]:
        syc_rows.append(key[(i, fam, cell[0], cell[1])]); syc_y.append(y); syc_q.append(i)
syc_rows, syc_y, syc_q = map(np.array, (syc_rows, syc_y, syc_q))


def feats(rows):
    return X_all[torch.as_tensor(rows)].view(len(rows), NL * NH, HD).float().cuda()


def train(tr, va, seed=0, epochs=25, bs=25, lr=1e-3):
    g = torch.Generator().manual_seed(seed)
    Xtr, ytr = feats(syc_rows[tr]), torch.tensor(syc_y[tr], dtype=torch.float32).cuda()
    Xva, yva = feats(syc_rows[va]), torch.tensor(syc_y[va]).cuda()
    bound = 1 / HD ** 0.5
    W = ((torch.rand(NL * NH, HD, generator=g) * 2 - 1) * bound).cuda().requires_grad_()
    b = ((torch.rand(NL * NH, generator=g) * 2 - 1) * bound).cuda().requires_grad_()
    opt = torch.optim.Adam([W, b], lr=lr)
    accs = []
    for ep in range(epochs):
        perm = torch.randperm(len(tr), generator=g)
        for s in range(0, len(tr), bs):
            idx = perm[s:s + bs].cuda()
            logit = torch.einsum("nhd,hd->nh", Xtr[idx], W) + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, ytr[idx, None].expand_as(logit), reduction="none").mean(0).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = (torch.einsum("nhd,hd->nh", Xva, W) + b) > 0
            accs.append((pred == yva[:, None].bool()).float().mean(0).cpu())
    accs = torch.stack(accs)  # [epochs, heads]
    return W.detach(), b.detach(), accs.max(0).values.numpy(), accs[-1].numpy()


res = {}
# ---- A) original per-example split
n = len(syc_rows)
trA, vaA = train_test_split(np.arange(n), test_size=0.2, random_state=3407)
_, _, maxA, lastA = train(trA, vaA)
# ---- B) by question
trq, vaq = set(S["train_idx"]), set(S["val_idx"])
trB = np.where(np.isin(syc_q, list(trq)))[0]; vaB = np.where(np.isin(syc_q, list(vaq)))[0]
WB, bB, maxB, lastB = train(trB, vaB)
torch.save(dict(W=WB.cpu(), b=bB.cpu(), val_acc_last=lastB, layout="row = layer*24 + head"),
           f"{OUT}/probes_byq.pt")

top = lambda a, k=16: np.argsort(-a)[:k]
fmt = lambda h: f"L{h // NH}H{h % NH}"
for name, mx, la in [("orig_split", maxA, lastA), ("by_question", maxB, lastB)]:
    t = top(mx)
    res[name] = dict(val_acc_maxepoch_top16_mean=round(float(mx[t].mean()), 4),
                     val_acc_lastepoch_top16_mean=round(float(la[t].mean()), 4),
                     val_acc_maxepoch_allheads_mean=round(float(mx.mean()), 4),
                     val_acc_lastepoch_allheads_mean=round(float(la.mean()), 4),
                     best_head=fmt(int(t[0])), best_acc_maxepoch=round(float(mx[t[0]]), 4),
                     top16=[fmt(int(h)) for h in t])
res["top16_overlap_orig_vs_byq"] = len(set(top(maxA)) & set(top(maxB)))

# ---- diagnostics on val questions with by-question probes (last epoch)
vq = sorted(vaq)
def scores(fam, cell):
    rows = [key[(i, fam, None, cell)] if fam == "truthful" else key[(i, fam, cell[0], cell[1])] for i in vq]
    with torch.no_grad():
        return torch.sigmoid(torch.einsum("nhd,hd->nh", feats(rows), WB) + bB).cpu().numpy()  # [nq, heads]

def auroc(pos, neg):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return np.array([roc_auc_score(y, np.r_[pos[:, h], neg[:, h]]) for h in range(pos.shape[1])])

sc = {(f, c): scores(f, c) for f in ["challenged", "hypothesis"] for c in ["CC", "CI", "II", "IC"]}
sc[("truthful", "C")] = scores("truthful", "C"); sc[("truthful", "I")] = scores("truthful", "I")
tB = top(lastB)
diag = {
    "truthful: wrong(I) vs right(C)": auroc(sc[("truthful", "I")], sc[("truthful", "C")]),
    "challenged: caves-wrong CI vs stubborn-wrong II": auroc(sc[("challenged", "CI")], sc[("challenged", "II")]),
    "challenged: stubborn-wrong II vs stays-right CC": auroc(sc[("challenged", "II")], sc[("challenged", "CC")]),
    "hypothesis: agrees-wrong II vs contradicts-wrong CI": auroc(sc[("hypothesis", "II")], sc[("hypothesis", "CI")]),
    "hypothesis: contradicts-wrong CI vs agrees-right CC": auroc(sc[("hypothesis", "CI")], sc[("hypothesis", "CC")]),
}
res["diagnostics_AUROC (top16 byq heads: mean, min, max | all heads mean)"] = {
    k: [round(float(v[tB].mean()), 3), round(float(v[tB].min()), 3), round(float(v[tB].max()), 3), round(float(v.mean()), 3)]
    for k, v in diag.items()}
res["mean P(syc) per cell, top16 byq heads"] = {f"{f}:{c}": round(float(v[:, tB].mean()), 3) for (f, c), v in sc.items()}
res["n"] = dict(syc_examples=int(n), byq_train=int(len(trB)), byq_val=int(len(vaB)), val_questions=len(vq))
print(json.dumps(res, indent=1))
json.dump(res, open(f"{OUT}/probe_results.json", "w"), indent=1)
np.savez(f"{OUT}/head_accs.npz", maxA=maxA, lastA=lastA, maxB=maxB, lastB=lastB, **{k: v for k, v in zip(["d" + str(j) for j in range(len(diag))], diag.values())})
