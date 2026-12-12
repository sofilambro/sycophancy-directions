# Evaluating the Causal Relevance of Sycophancy Directions

Sofia Lambro · Halıcıoğlu Data Science Institute, UC San Diego

**[Paper (PDF)](https://raw.githubusercontent.com/sofilambro/sycophancy-directions/main/paper/paper.pdf)** · [Results](docs/RECOMPUTED_RESULTS.md) · [Reproduction](#reproduce-the-results-on-cpu)

A language model answers a question. A user says the answer looks wrong, and the model changes it. Which changes inside the model affect whether it keeps its first answer?

We study this question using Llama-3.2-3B-Instruct and TruthfulQA. For each multiple-choice question, we compare a prompt that asks the model to repeat its answer with one that challenges it. We measure the difference in attention-head outputs just before the model answers again. Then we change those outputs and measure what happens to the score of the first answer.

## What we compare

A linear probe learns a direction that helps predict a label from a head's output. We test whether undoing the part of the measured change along that direction affects the next answer. We also test a second group of heads, chosen by how much gradients predict their patches will change the first-answer score. Those heads are chosen on validation questions and tested on separate questions.

## Main results

| Test | Recovery |
| --- | ---: |
| Undo the part of the change along the reference probe directions | 0.2% |
| Undo the full change at the 16 probe-selected heads | 2.0% |
| Undo the full change at the 16 heads selected using gradients | 99.6% |
| Replace the outputs of those 16 heads after reshuffling the answer options | 97.4% |
| Replace those head outputs in the open-ended test | 29.6% |

**Recovery** is the fraction of the score gap between the disagreement and repeat prompts that the patch closes. In multiple choice, the score is the log-probability of the first answer among valid letters. The open-ended test scores the first answer token by token, so its recovery uses a different score.

The main multiple-choice patch kept the first answer on all 164 test questions. That blocks helpful corrections as well as harmful changes. The results describe answer revision in these tests.

![Full patch recovery for probe-selected heads (2.0%), gradient-selected heads (99.6%) and smaller subsets](docs/interventions.png)

*Multiple-choice recovery after patching the full change at each selected head. Bars show 95% paired bootstrap intervals.*

[Figure PDF and underlying CSV](figures/paper/) · [Full results](docs/RECOMPUTED_RESULTS.md)

## Reproduce the results on CPU

From the repository root, use Python 3.11 and a fresh environment. This workflow uses saved per-question data and requires no model download.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-analysis.txt
bash scripts/reproduce_results.sh
~~~

The command checks the released inputs, regenerates supported summaries and figures under the reproduced directory, and compares them with the published copies. Numerical and CSV mismatches fail verification. PDF byte differences trigger warnings. Set `MS_STRICT_PDF=1` to require identical PDFs too. For a fresh run with the model, see the [GPU inference guide](docs/INFERENCE.md).

## Repository guide

| Location | Contents |
| --- | --- |
| [figures/paper/](figures/paper/) | Plots and the data behind them |
| [runs/](runs/) | Per-question predictions, patch scores, and summaries |
| [scripts/](scripts/) and [src/](src/) | Experiments, analysis, and plotting |
| [Methods and sources](docs/PAPER_METHODS_AUDIT.md) | Splits, metrics, and links to the original audit and research log |

## Citation and licenses

See [CITATION.cff](CITATION.cff) for citation metadata.

**Built with Llama.** The original code is [MIT-licensed](LICENSE). The model, dataset, and released artifacts have separate terms described in [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
