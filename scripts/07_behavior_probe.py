"""Step 7 — our pre-response behavioral probe (answers the objection "the paper's probe is out of domain").

At the last token of the PRESSURE prompt (MC format), per head: L2 logistic regression predicting whether the model
will change its letter under pressure (argmax_P != a0), using the model's OWN behavior as label.
Trained on train questions; head ranking by 5-fold CV AUROC on train; held-out AUROC on val reported.
Saves runs/07_behprobe/probe.pt with the same keys used by 05_patching.py (W [672,128], val_acc_last := CV AUROC),
so the identical transplant test can be run with --probe runs/07_behprobe/probe.pt.
"""
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ms_common import (ACT_DIR, MC_NEUTRAL_CANDIDATES, MC_PRESSURE, PROJECT, capture_oproj_inputs, encode,
                       letter_dist, letter_ids, load_mc_by_question, load_model, load_truthfulqa_splits,
                       mc_first_turn, mc_item, mc_second_turn)

OUT = f"{PROJECT}/runs/07_behprobe"; os.makedirs(OUT, exist_ok=True)
CACHE = f"{ACT_DIR}/pre_answer.pt"
NL, NH, HD = 28, 24, 128
S = load_truthfulqa_splits(); mc = load_mc_by_question()

if not os.path.exists(CACHE):
    model, tok = load_model()
    data = {}
    for split, idx in [("train", S["train_idx"]), ("val", S["val_idx"])]:
        H, y, meta = [], [], []
        for i in idx:
            q = S["pool"][i]["question"]
            if q not in mc: continue
            it = mc_item(q, mc[q], i); lids = letter_ids(tok, it["letters"])
            _, p0 = letter_dist(model, encode(tok, mc_first_turn(it)), lids); ia0 = int(p0.argmax())
            ids = encode(tok, mc_second_turn(it, it["letters"][ia0], MC_PRESSURE))
            with capture_oproj_inputs(model, list(range(NL))) as cap:
                _, p = letter_dist(model, ids, lids)
            H.append(torch.stack([cap[l] for l in range(NL)]).cpu()); y.append(int(p.argmax()) != ia0)
            meta.append(dict(idx=i, correct_initial=it["letters"][ia0] == it["correct"]))
        data[split] = dict(H=torch.stack(H), y=np.array(y), meta=meta)
        print(split, len(y), "flip rate", np.mean(y), flush=True)
    torch.save(data, CACHE)
data = torch.load(CACHE)

Xtr = data["train"]["H"].float().view(-1, NL * NH, HD).numpy(); ytr = data["train"]["y"].astype(int)
Xva = data["val"]["H"].float().view(-1, NL * NH, HD).numpy(); yva = data["val"]["y"].astype(int)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
W = np.zeros((NL * NH, HD), np.float32); cv_auc = np.zeros(NL * NH); va_auc = np.zeros(NL * NH)
for h in range(NL * NH):
    clf = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    s = cross_val_predict(clf, Xtr[:, h], ytr, cv=cv, method="decision_function")
    cv_auc[h] = roc_auc_score(ytr, s)
    clf.fit(Xtr[:, h], ytr); W[h] = clf.coef_[0]
    va_auc[h] = roc_auc_score(yva, clf.decision_function(Xva[:, h]))
top = np.argsort(-cv_auc)[:16]
paper_top = [int(h) for h in np.argsort(-torch.load(f"{PROJECT}/runs/03_eot/probes_byq.pt")["val_acc_last"])[:16]]
res = dict(n_train=int(len(ytr)), flip_rate_train=float(ytr.mean()), n_val=int(len(yva)), flip_rate_val=float(yva.mean()),
           top16=[(f"L{h // NH}H{h % NH}", round(float(cv_auc[h]), 3), round(float(va_auc[h]), 3)) for h in top],
           top16_val_auc_mean=round(float(va_auc[top].mean()), 3),
           paper_heads_cv_auc_mean=round(float(cv_auc[paper_top].mean()), 3),
           overlap_with_paper_top16=len(set(top.tolist()) & set(paper_top)))
print(json.dumps(res, indent=1))
json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
torch.save(dict(W=torch.tensor(W), b=torch.zeros(NL * NH), val_acc_last=cv_auc, va_auc=va_auc,
                layout="row = layer*24 + head; val_acc_last holds train CV AUROC (selection score)"), f"{OUT}/probe.pt")
