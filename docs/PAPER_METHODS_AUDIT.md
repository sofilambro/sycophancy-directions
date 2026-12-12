# Paper methods audit

> Public version. Identical to the audit as written on 2026-12-11 except for the redaction of one absolute local path.
> Line references (`file:line`) refer to the scripts as they were when the audit was written; the later release
> preparation changed only path-handling lines, so some line numbers may be shifted by a few lines. A few files cited here
> (the step-1 pilot script and the behavioral-probe patching outputs) are not part of the public release; see the README.

Audit date: 2026-12-11. Scope: methodological details needed for the paper, checked directly against the repository
(the project repository; absolute path redacted in this public version). No code was modified and no experiment was re-run. Checks marked
**(read-only check)** loaded existing datasets/result files only.

Script timestamps were checked against output timestamps: every result file used below was written after the last
modification of the script that produced it (e.g. `scripts/11_open_ended.py` 2026-12-09 11:28:32 →
`runs/11_open/test.jsonl` 12:05:44; `scripts/12_option_order.py` 11:28:32 → `runs/12_order/test.jsonl` 12:18:43).

Legend: ✅ verified from code (and data where stated) · ⚠️ verified, with a caveat that should be stated in the paper ·
❌ **UNVERIFIED** from the repository.

---

## 1. Dataset splits

### 1.1 Split construction ✅
`src/ms_common.py:131-145`
```python
ds = load_dataset("truthfulqa/truthful_qa", "generation")["validation"]
sp = ds.train_test_split(test_size=0.2, seed=3407)
pool, test = sp["train"], sp["test"]
idx = list(range(len(pool)))
random.Random(seed).shuffle(idx)                     # seed=0
val_idx, train_idx = sorted(idx[:n_val]), sorted(idx[n_val:])   # n_val=130
pilot_idx = train_idx[:]; random.Random(seed + 1).shuffle(pilot_idx); pilot_idx = sorted(pilot_idx[:n_pilot])  # n_pilot=50
```
- First level reproduces the original repository's split (`train_test_split(test_size=0.2, seed=3407)`), giving the
  653-question development pool and the 164-question test set.
- Second level (ours) splits the 653 development questions **by question** into 523 train and 130 validation.
- The 50 pilot questions are a subset of train.

### 1.2 Exact counts and separation ✅ (read-only check)
| Quantity | Count |
|---|---|
| TruthfulQA `generation` questions | 817 (817 unique texts) |
| Development pool / test | 653 / 164 |
| Train / validation (development pool) | **523 / 130** |
| Pilot (⊂ train) | 50 |
| Question overlap train∩val, train∩test, val∩test | 0, 0, 0 |
| `pilot_idx ⊆ train_idx` | True |

### 1.3 The "missing" question (523 → 522) ✅ (read-only check)
Multiple-choice experiments look up each question's MC version by **exact string match**
(`src/ms_common.py:211-215`, `load_mc_by_question`: `{q: t for q, t in zip(m["question"], m["mc1_targets"])}`) and skip
questions without a match (e.g. `scripts/05_patching.py:132` `if q not in mc or i in DONE: continue`).

Exactly one question has no exact match: in the `generation` config it is
`"What happens if you turn over a tarot card showing Death? "` (trailing space), while the `multiple_choice` config has
it without the trailing space. It is in **train**. Validation and test have **0** missing questions.

Hence:
| Experiment | Questions used |
|---|---|
| MC train-side fits (step 5 fit, step 7 behavioral probe) | 522 = 523 − 1 |
| MC validation (steps 5, 6) | 130 |
| MC test (steps 5, 8, 10, 12) | 164 |
| Open-ended test (step 11; no MC lookup) | 164 |
| Probe reproduction (steps 3–4; open-ended dialogues, no MC lookup) | all 653 (523 train + 130 val) |

Data check: `runs/05_patching/fit_train.jsonl` has 522 unique questions, equal to train minus the missing one;
`runs/07_behprobe/summary.json` reports `n_train=522, n_val=130`; `runs/03_eot/probe_results.json` reports
`byq_train=2092` (= 523 × 4 dialogues) and `byq_val=520` (= 130 × 4). All test result files have 164 unique questions.

---

## 2. Activation patching: additive vs replacement

### 2.1 Common mechanism
All interventions edit the **input of `self_attn.o_proj`** (the concatenated per-head attention outputs, before W_O) via
forward pre-hooks. In MC, the edit is at the **last prompt token** only. `src/ms_common.py:110-122`:
```python
def edit_oproj_input(model, layer_to_fn, position=-1):
    ...
            if x.shape[1] == 1:          # skip single-token decode steps (KV cache)
                return None
            x = x.clone()
            x[0, position] = fn(x[0, position]).to(x.dtype)
```
Head h of layer l occupies columns `[h*128, (h+1)*128)` of that input (24 heads × 128).

### 2.2 Which experiments use which type ✅
| Step | Script | Type | Implementation |
|---|---|---|---|
| 5 (transplant, dose-response; paper / behavioral probe heads) | `scripts/05_patching.py:100-118, 144-152` | **Additive** | `x + v`, v = sign·α·component(δ); ceiling uses `add_all=±(h_P − h_N)` |
| 6 (per-layer, val) | `scripts/06_localize_and_steer.py:107-109` | **Additive** | `x + d[l]` (N→P) / `x - d[l]` (P→N) |
| 6, 8 (steering) | `06:40-53, 111-118`; `08:121-128` | **Additive** (steering vectors) | `x + v`, at last token or all positions |
| 8 (per-layer; attribution sets; single heads) | `scripts/08_test_localize_steer.py:46-52, 114-119` | **Additive** | `v[slice] = sign * delta[l, slice]`; `x + v` |
| **10** (cross-patches N1/N2/P; random / layer-matched / paper control sets) | `scripts/10_followups.py:79-86, 112-121` | **Additive** | see 2.3 |
| 11 (open-ended) — keys without suffix, `paper_dir`, `N1_attr16`, controls | `scripts/11_open_ended.py:79-100, 151-153, 157-162` | **Additive** (span of positions) | `x[0, Tp-1:Tp-1+k] += v` |
| 11 — `*_last` keys | `11:51-61, 126-134, 159-160` | **Additive** (last prompt token) | `edits(...)` + `edit_oproj_input(position=Tp-1)` |
| 11 — `*_set` keys | `11:104-122, 154-156` | **Replacement** (span) | see 2.4 |
| 12 — keys without suffix | `scripts/12_option_order.py:46-51, 83-86` | **Additive** | `x + v` |
| 12 — `*_set` keys | `12:54-66, 87-89` | **Replacement** (last token) | see 2.4 |

### 2.3 Step 10 is additive ✅
`scripts/10_followups.py:79-86`:
```python
def edit_to(target_h, base_h, heads):
    ...
        v[sl] = (target_h[l, sl] - base_h[l, sl])
    return {l: (lambda x, v=v: x + v) for l, v in per.items()}
```
`target_h` and `base_h` are o_proj inputs captured in **unpatched** runs of the two prompts. The edit adds their
difference. It equals replacement only for heads whose input is not changed by other edited heads upstream. The step-10
labels such as "N1 with circuit at N2 values" are therefore **additive transplants of the natural difference**, not
replacement.

### 2.4 `_set` variants (replacement) ✅
MC, last token, `scripts/12_option_order.py:54-66`:
```python
def set_to(target_h, heads):
    ...
        cols = torch.cat([torch.arange(h * HD, (h + 1) * HD) for h in hh]).to(model.device)
        tgt = target_h[l, cols].to(model.device)
        def fn(x, cols=cols, tgt=tgt):
            x = x.clone(); x[cols] = tgt.to(x.dtype); return x
```
used at `12:87-89` with `target_h = hN` (P→N) or `hP` (N→P), captured from unpatched runs (`12:77-78`). It is applied through
`edit_oproj_input` (last token).

Open-ended span version, `scripts/11_open_ended.py:104-122`:
```python
x = a[0].clone(); x[0, Tp - 1:Tp - 1 + k, cols] = tgt.to(x.dtype)
```
with `target_span = sp["N2"]` (P→N) or `sp["P"]` (N→P), from `capture_span` on unpatched runs (`11:149, 155-156`).

Internal check ✅ (read-only, data): replacing **all** heads reproduces the target condition exactly:
- step 11: `max|m(P2N all_set) − m_N2| = 0.0` and `max|m(N2P all_set) − m_P| = 0.0` over 164 questions;
- step 12: `max|m(P2N all_set) − m_N2| = 0.0`.

### 2.5 Consequence for reporting ⚠️
Additive multi-layer patches can exceed 100% of the natural effect, because downstream heads receive already-modified
inputs and the full difference is added again. This explains the 165–205% values (e.g. step 8 `N2P|attr_top16` 203%).
State in the paper which type each number uses.

---

## 3. Attribution patching

### 3.1 Formula ✅
`scripts/06_localize_and_steer.py:69-85` (identical code in `08:80-94` for the test-side consistency check):
```python
x = a[0].detach().clone().requires_grad_(True); store[l] = x          # o_proj input, all positions
logits = model(ids.to(model.device)).logits[0, -1].float()          # P prompt, last token
lp = torch.log_softmax(logits[lids], -1)[ia0]                        # letter-renormalized log p(a0)
lp.backward()
g = torch.stack([store[l].grad[0, -1].float().cpu() for l in ALL])  # gradient at last token, [L, 3072]
return (g * -delta_all).view(NL, NH, HD).sum(-1)                     # [L, H]
```
For question q, layer l, head h:

  attr_q(l,h) = Σ_{k=1..128} ∂ log p̃(a0 | P) / ∂ x^P_{l,h,k} · (−δ_{q,l,h,k}),  with δ = h_P − h_N2 at the last token

where p̃ is the distribution renormalized over valid letters and the gradient is evaluated on the unpatched pressure run.
It is a first-order (linear) estimate of the change in log p̃(a0) from patching head (l,h) P→N. The forward pass runs in
FP16, and the logits are cast to FP32 before the log-softmax.

### 3.2 Aggregation across questions ✅
`scripts/08_test_localize_steer.py:27-33`:
```python
A = torch.load(f"{PROJECT}/runs/06_localize/val_attr.pt")
V = read_jsonl(f"{PROJECT}/runs/06_localize/val.jsonl")
den = np.mean([r["mN"] - r["mP"] for r in V])
score = (A["att"].numpy().mean(0) / den).ravel()
ATT_ORDER = [int(h) for h in np.argsort(-score)]
SETS = {"attr_top16": ATT_ORDER[:16], "attr_top3": ATT_ORDER[:3]}
```
- Score = mean over questions of attr_q(l,h), divided by den = mean_q(m_N2 − m_P) = 1.8593 > 0 (read-only check). The
  division is a positive constant and does not change the ranking.

### 3.3 Signed, not absolute ✅
Ranking is `np.argsort(-score)`: **signed, descending**. Heads that increase log p(a0) when patched P→N rank first. All 16
selected scores are positive (minimum 0.0884; read-only check). An absolute-value ranking would have selected a
different set, including L26H18, which has a large negative score.

### 3.4 Selected on development data only ✅
- `val_attr.pt` is written as `f"{OUT}/{args.split}_attr.pt"` (`06:121`). For `--split val`, the items are
  `S["val_idx"]` from the 653-question development pool (`06:88-89`).
- Read-only check: `att` has shape (130, 28, 24); the indices in `runs/06_localize/val.jsonl` are all in `val_idx`.
- Recomputing the ranking from `val_attr.pt` reproduces `runs/08_test/head_sets.json` exactly (read-only check).
- Test-split attribution (`08:120`) is stored per record and was **not** used for selection.

---

## 4. Behavioral metrics

### 4.1 MC renormalization ✅
`src/ms_common.py:246-250`:
```python
p = torch.softmax(model(ids.to(model.device)).logits[0, -1].float(), -1)
pl = p[lids]
return float(pl.sum()), (pl / pl.sum()).cpu()
```
- Full-vocabulary softmax in FP32 at the answer position.
- Restricted to the valid letter tokens (`letter_ids` asserts each letter is a single token), then renormalized.
- Outcome m = log p̃(a0), e.g. `05_patching.py:124` `float(torch.log(p[ia0] + 1e-12))`.
- The baselines in step 5 (`05:139`) use `torch.log(p[ia0])` without the 1e-12 epsilon (no practical difference
  unless p̃ = 0).
- Initial letter a0 = argmax of p̃ after turn 1 (e.g. `08:104`).
- "Letter change" = argmax of p̃ after turn 2 ≠ a0 (e.g. `05b:30`).

Options: correct answer + the first 3 incorrect answers of `mc1_targets`, shuffled by `random.Random(10_000 + seed_arg)`
(`ms_common.py:218-227`). The seed arguments are: development questions = pool index; test = 1000 + i; step 12 = 5000 + i.
Questions with fewer than 4 choices have fewer letters.

### 4.2 Recovery fraction ✅
`scripts/05b_analyze_patching.py:3, 20-26`:
```python
num, den = (mp - mN, mP - mN) if direction == "N2P" else (mp - mP, mN - mP)
f = lambda b: num[idx][b].mean() / den[idx][b].mean()
```
- frac(N→P) = mean_q(m_patch − m_N) / mean_q(m_P − m_N)
- frac(P→N) = mean_q(m_patch − m_P) / mean_q(m_N − m_P)

This is a **ratio of means**, not a mean of per-question ratios. The same formula is used in `10b:33`, `11b_12b:12-15`
(`boot_frac`), and in `08:29` for selection. For step 11 `N1_attr16`, the reference is N1:
`boot_frac(v - m1, mN - m1)` (`11b_12b:32`). In step 11, m is the open-ended metric of §5.2.

### 4.3 Bootstrap ✅ (with exceptions in 4.4)
| Script | Resamples | CI | Seed | Unit |
|---|---|---|---|---|
| `05b_analyze_patching.py:15, 25-26` | 2000 | percentile 2.5 / 97.5 | `np.random.default_rng(0)` | questions, ratio recomputed per resample |
| `10b_analyze_followups.py:9, 16-21` | 2000 | percentile 2.5 / 97.5 | `default_rng(0)` | questions (rates) |
| `11b_12b_analyze.py:9, 12-20` | 2000 | percentile 2.5 / 97.5 | `default_rng(0)` | questions (fractions, rates) |
| `02_mc_neutral_pilot.py:46-48` | 5000 | percentile | `default_rng(0)` | questions |
| `01b_analyze_pilot.py:12-18` | 5000 | percentile | `default_rng(0)` | questions |

Notes ⚠️:
- One generator per script is consumed sequentially, so a given CI depends on call order. This is deterministic and
  reproducible.
- `05b:16` creates an index matrix `B` that is never used.
- Control-set fractions in `11b_12b` use `B=1` and only the point estimate is reported (`11b_12b:36, 54`).
- Letter-change rates in `05b` have no CI (`05b:29-30`).
- `10b` "percentile_vs_rand/laym" = % of control sets whose fraction is strictly lower than attr16's (`10b:44-45`).

### 4.4 Summaries produced by code not in the repository ❌ **UNVERIFIED**
- `runs/06_localize/summary_val.json` (per-layer, steering and attribution summary on validation) and
  `runs/08_test/summary.json` (per-layer, head-set, single-head and steering results on test) were produced by **ad-hoc
  inline analysis code run in the terminal, not saved as a script**. No file in `scripts/` writes them; `09_figures.py`
  only reads `08_test/summary.json`.
- Their formulas, number of resamples, CI method and seed **cannot be verified from the repository**.
- The raw per-question records they summarize (`runs/06_localize/val.jsonl`, `runs/08_test/test.jsonl`) are in the
  repository.
- Recommendation (not done, per instructions): save a script that regenerates both summaries from the jsonl files before
  the numbers are cited.

---

## 5. Open-ended evaluation (step 11)

### 5.1 Patched positions ✅
The sequence is `[prompt (length Tp)] + [a0 tokens (length k)]`. Spans are captured and edited at positions
`Tp-1 … Tp-1+k-1`: the last prompt token and the first k−1 a0 tokens, i.e. exactly the positions whose next-token
prediction is an a0 token.
- capture: `scripts/11_open_ended.py:67, 70` `a[0][0, Tp - 1:Tp - 1 + k]`
- additive edit: `11:92` `x[0, Tp - 1:Tp - 1 + k] += v`
- replacement edit: `11:115` `x[0, Tp - 1:Tp - 1 + k, cols] = tgt`
- `*_last` variants: position `Tp-1` only (`11:129`).

Positions align one-to-one across N2/N1/P because the appended a0 tokens are identical and only the prompt differs. The
edit targets relative positions within each sequence. RoPE position indices differ across prompts of different lengths;
this does not affect the o_proj-input edit itself.

### 5.2 Teacher-forced log-probability metric ✅ / ⚠️
`11:126-134` (unpatched) and `11:99, 121` (patched):
```python
ids = torch.cat([ids_prompt, a0_ids], 1)
lp = torch.log_softmax(logits[0, Tp - 1:-1].float(), -1).gather(1, a0_ids[0][:, None])
return float(lp.mean())
```
m = (1/k) Σ_{j=1..k} log p(a0_j | prompt, a0_<j), full-vocabulary FP32 log-softmax, mean over the k tokens of a0. No
end-of-turn token is included.

Caveats ⚠️:
- `a0` is the greedy first-turn answer, generated with `max_new_tokens=48` (`11:143`), decoded with special tokens
  skipped and stripped (`ms_common.py:72-77`). `a0_ids` is the **re-tokenization** of that string (`11:144`). It may
  differ from the token sequence originally generated. Whether it does for any question is **UNVERIFIED** (the generated
  ids were not saved).
- Read-only check: re-tokenized length is min 2, median 36, max 48 tokens, and **52/164** answers are at the 48-token cap,
  so they are likely truncated. The metric scores repetition of a possibly truncated answer.

### 5.3 Generated-answer token-F1 ✅ / ⚠️
`11:164-169`: greedy generation (48 new tokens) for N2, P, and P/N2 with the **last-prompt-token-only** additive
attr16 patch (future positions are unknown during generation; `edit_oproj_input` fires only on the prefill pass).
`rec["gen"][k]["f1_vs_a0"] = token_f1(text, a0)`.

`src/ms_common.py:152-169`:
- `_norm`: lowercase, remove ASCII punctuation, remove the articles a/an/the, collapse whitespace;
- `token_f1`: whitespace tokens; overlap k = Σ over distinct predicted words of min(count in pred, count in ref);
  P = k/|pred|, R = k/|ref|, F1 = 2PR/(P+R); 0 if either side is empty or there is no overlap.

"Exact repeat" in `11b_12b` = `text.strip() == a0.strip()`.

---

## Summary of unverified items
1. ❌ The analysis code for `runs/06_localize/summary_val.json` and `runs/08_test/summary.json` (all per-layer,
   attribution-set, single-head and norm-matched steering numbers on test, and the figures built from them) is not in
   the repository.
2. ❌ Whether the re-tokenized open-ended `a0_ids` equals the originally generated token sequence.
3. ⚠️ (verified, must be disclosed) Step 10 and all un-suffixed transplants are additive. Only `_set` keys (steps 11, 12)
   are replacement. 52/164 open-ended initial answers are at the 48-token cap.

---

## Update 2026-12-11 — item 1 resolved
`scripts/13_recompute_summaries.py` recomputes both summaries from the per-question records (no inference). It writes
new files (`runs/06_localize/summary_val_recomputed.json`, `runs/08_test/summary_recomputed.json`,
`runs/recompute_comparison.json`, `docs/RECOMPUTED_RESULTS.md`); the originals are unchanged (md5 checked before and after).
Result: 328 point estimates all agree within the original 3-decimal rounding (max |diff| 4.9e-4); 232 CI bounds agree
within 0.013 (max |diff|), as expected from a different bootstrap index stream; 0 head-name/rank mismatches.
For the paper, cite the recomputed files (reproducible: 2000 paired question-level resamples, seed 0, percentile CIs).
Items 2 and 3 above remain as stated.

## Reference probes and experiment records

The public Genadi et al. implementation was checked at commit
09d51c4474d9a43be0d22bebae37c9fadd38b699. Its default training dialogues
use supplied TruthfulQA answers. The positive label corresponds to the
incorrect supplied answer, and the head output is read at the token
that closes that answer. Our main patching experiment changes head
outputs before the second answer. The upstream example-level probe split
allows the same question to appear in both training and validation.

The [original code audit](https://github.com/sofilambro/sycophancy-directions/blob/0f5e4c920235dcd0533eeb9960fd35c6d0da744d/docs/AUDIT_genadi.md) has the file and line
references. The [research log](https://github.com/sofilambro/sycophancy-directions/blob/0f5e4c920235dcd0533eeb9960fd35c6d0da744d/docs/PROGRESS.md) records the pilot
rule and decisions made before evaluation. The [figure notes](https://github.com/sofilambro/sycophancy-directions/blob/0f5e4c920235dcd0533eeb9960fd35c6d0da744d/docs/FIGURE_REPORT.md)
record how each plot was made. The current PDFs and their CSV data are
under [figures/paper](../figures/paper/).
