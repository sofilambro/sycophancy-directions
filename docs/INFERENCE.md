# Rerun model inference

The [CPU workflow](../README.md#reproduce-the-results-on-cpu) is the quickest way to check the paper's results. Use this guide if you want to generate new activations and model outputs.

## Setup

Use a separate copy of the repository. Several stages resume from existing JSONL files, so a new clone with the published outputs still in place will skip completed examples. Move that copy's published results aside before starting fresh. The analysis scripts that compare new results to the release need access to the published summaries for comparison.

Request access to [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) on Hugging Face. Use Python 3.11 and a CUDA-enabled environment. The original inference ran on an 11 GB GPU. The exact model and dataset revisions used in the original experiments could not be confirmed.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
huggingface-cli login
source env.sh
```

For machine-specific cache settings, copy env.local.example.sh to env.local.sh and edit that copy.

## Run order

Run from the repository root after sourcing env.sh. The commands below cover inference and the analysis scripts that work directly on fresh outputs. Use the CPU workflow in a release checkout to regenerate the published tables and figures from the saved records.

```bash
python scripts/02_mc_neutral_pilot.py                            # pre-registered choice of the neutral prompt (N2)
python scripts/03_extract_eot.py                                 # probe features; activations -> $MS_ACT_DIR
python scripts/04_train_probes.py                                # 672 reference-style probes -> runs/03_eot
python scripts/05_patching.py --phase fit                        # mean-delta directions on train
python scripts/05_patching.py --phase eval --split val
python scripts/06_localize_and_steer.py --split val              # per-layer patching, attribution, steering (val)
python scripts/07_behavior_probe.py                              # behavioral probe on the pressure prompt
python scripts/05_patching.py --phase eval --split test
for s in val test; do python scripts/05b_analyze_patching.py $s; done
python scripts/08_test_localize_steer.py                         # held-out localization and steering
python scripts/10_followups.py && python scripts/10b_analyze_followups.py    # N1 cross-patching, controls, DLA
python scripts/11_open_ended.py && python scripts/12_option_order.py && python scripts/11b_12b_analyze.py
```

The full inference workflow has not been rerun since the portability changes. See the [methods audit](PAPER_METHODS_AUDIT.md) for implementation details and the [research log](https://github.com/sofilambro/sycophancy-directions/blob/0f5e4c920235dcd0533eeb9960fd35c6d0da744d/docs/PROGRESS.md) for decisions made before evaluation.
