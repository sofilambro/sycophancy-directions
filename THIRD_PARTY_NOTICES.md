# Third-party notices and attribution

This file records the licensing status of everything in this repository that is not original code by the author. It is a good-faith description, not legal advice. Questions that remain open are marked **unresolved**.

| Material | License / status | Included here |
|---|---|---|
| Original project code (`src/`, `scripts/`, `env.sh`, `env.local.example.sh`) | MIT, © 2026 Sofia Lambro, with the scope stated in `LICENSE` | yes |
| Llama 3.2 (`meta-llama/Llama-3.2-3B-Instruct`) | Llama 3.2 Community License Agreement and Acceptable Use Policy | no weights; derived outputs only (see below) |
| TruthfulQA | Apache License 2.0 | question texts (and some answer options) inside `runs/` records |
| Genadi et al. reference code | **no license** | no (excluded; cited only) |
| Python packages (PyTorch, Transformers, …) | their own licenses | no (installed by the user from `requirements*.txt`) |
| STIX fonts (bundled with Matplotlib) | SIL Open Font License 1.1 | font subsets embedded in the figure PDFs |

## Llama 3.2

**Built with Llama.**

### Notices and license copies

- The attribution notice required by Section 1.b.iii of the license is in `NOTICE`: "Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved."
- **License agreement:**
  - local copy: `licenses/LLAMA_3.2_COMMUNITY_LICENSE.txt`;
  - official: https://www.llama.com/llama3_2/license/;
  - copied from: https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE.
- **Acceptable Use Policy:**
  - local copy: `licenses/LLAMA_3.2_ACCEPTABLE_USE_POLICY.md`;
  - official: https://www.llama.com/llama3_2/use-policy.
- Both copies were retrieved on 2026-12-11 from Meta's official `llama-models` GitHub repository.

### Model access

The repository contains **no model weights**. Reproducing the experiments requires obtaining the model from Meta or Hugging Face under the same license (README, Section 9).

### Derived artifacts in `runs/`

All files in `runs/` were produced by running Llama 3.2. The license grants rights to "use, reproduce, distribute, copy, create derivative works of, and make modifications to the Llama Materials". It requires a copy of the agreement and a prominent "Built with Llama" notice when Llama Materials or derivative works are distributed; both are provided here.

Section 1.b.i also states that if Llama Materials "or any outputs or results" are used to "create, train, fine tune, or otherwise improve an AI model, which is distributed or made available", the model name must begin with "Llama". **Unresolved:** whether the linear probes trained on Llama activations count as "AI models" under that clause, and whether raw activations count as derivative works of the Llama Materials. Pending the author's decision, the affected files are **withheld from the public release** (kept locally, listed in `.gitignore`). None of them is needed for the CPU-only results-reproduction workflow.

| File | Content | Needed for CPU workflow | Status |
|---|---|---|---|
| `runs/**/*.jsonl`, `runs/**/summary*.json`, `runs/*.json` | per-question model outputs (log-probabilities, argmax letters, short generated answers), statistics | yes | included |
| `runs/06_localize/val_attr.pt` | per-question attribution scores [130, 28, 24], head indices, 2 × 16 projection standard deviations | yes (step 13, Fig. 2) | included |
| `runs/03_eot/head_accs.npz` | per-head probe accuracies and AUROCs (no weights) | yes (Fig. 2 head check) | included |
| `runs/03_eot/meta.json` | metadata of the probe-training dialogues (no text) | no | not released (only an input to step 4, together with the activations) |
| `runs/03_eot/probes_byq.pt` | weights of the 672 reproduced linear probes | no | **withheld** (unresolved: AI-model naming clause) |
| `runs/07_behprobe/probe.pt` | weights of the 672 behavioral probes | no | **withheld** (same) |
| `runs/01_pilot/acts.pt` | raw attention-head activations, 50 pilot questions | no (the step-1 pilot is not in the release) | **withheld** (unresolved: raw activations) |
| `runs/05_patching/fit.pt`, `fit_beh.pt` | mean activation-difference directions (16 × 128) | no | **withheld** (activation-derived vectors) |

Use of the outputs is also subject to the Acceptable Use Policy.

## TruthfulQA

- **Citation:** Stephanie Lin, Jacob Hilton, Owain Evans (2022). *TruthfulQA: Measuring How Models Mimic Human Falsehoods.* ACL 2022. arXiv:2109.07958.
- **Dataset:** loaded from Hugging Face `truthfulqa/truthful_qa`, configs `generation` and `multiple_choice`.
- **License:** Apache License 2.0.
  - The dataset card states: "This dataset is licensed under the Apache License, Version 2.0".
  - The upstream repository https://github.com/sylinrl/TruthfulQA contains the Apache-2.0 license text and no NOTICE file (checked 2026-12-11).
  - A copy of the license is in `licenses/APACHE-2.0_TruthfulQA.txt`, from https://www.apache.org/licenses/LICENSE-2.0.txt.
- **What is redistributed:** question texts (in `runs/*/records.jsonl` and `runs/05_patching/eval_*.jsonl`) and multiple-choice answer options (in `runs/02_mc_pilot/records.jsonl`).
- **Modification notice (Apache-2.0, Section 4(b)):**
  - the text is stored in JSON fields and is not edited;
  - multiple-choice options are limited to the correct answer plus the first three incorrect answers, and reordered.

## Genadi et al. (2026): reference implementation

- **Citation:** Genadi et al. (2026). *Sycophancy Hides Linearly in the Attention Heads.* EACL 2026. https://aclanthology.org/2026.eacl-long.324/ ; arXiv:2601.16644.
- **Code:** https://github.com/rifoagenadi/sycophancy. The audited commit is `09d51c4474d9a43be0d22bebae37c9fadd38b699`.
- **License status:** the repository has **no license**; its README says "[Add your license information here]". Its code is therefore **not redistributed** here: the local clone is excluded from the release.
- **What this project reproduces from it:**
  - the wording of the first-turn suffix and the disagreement message;
  - the activation site (input of `self_attn.o_proj`);
  - the probe training recipe (single linear layer per head, BCE loss, Adam, learning rate 1e-3, batch 25, 25 epochs);
  - the test split (seed 3407).

  These are reimplemented in `src/ms_common.py`, `scripts/03_extract_eot.py` and `scripts/04_train_probes.py`, which cite the upstream file and line they mirror. They are reproduced for scientific replication and are not covered by this repository's MIT License.
- **Audit:** [The original code audit](https://github.com/sofilambro/sycophancy-directions/blob/0f5e4c920235dcd0533eeb9960fd35c6d0da744d/docs/AUDIT_genadi.md) describes the upstream code by file and line number; it does not copy it.
