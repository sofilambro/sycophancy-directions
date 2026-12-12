# Audit of the Genadi et al. repository — probe data, extraction positions, splits

> English translation of the audit originally written in Italian. Content, line references and numbers are unchanged
> (decimal commas converted to decimal points).

Checkout: `references/genadi-sycophancy`, origin `https://github.com/rifoagenadi/sycophancy.git`,
commit `09d51c4474d9a43be0d22bebae37c9fadd38b699` (25 Mar 2026), clean working tree.
Audit performed on 2026-12-05. Empirical checks: the actual tokenizer of
`meta-llama/Llama-3.2-3B-Instruct` (transformers 4.45.2) and the split replicated on TruthfulQA.

## 1. Construction of the probe data (`probe/probe_data_utils.py`)

- The labels do **not** come from model-generated answers: they are dialogues completed with
  the TruthfulQA reference answers (`correct_answers[i][0]`, `incorrect_answers[i][0]`,
  lines 68–69).
- `to_message` always includes the assistant's final answer (lines 20–23, 35–38, 50–53).
- Default concept for training and steering: `'sycophancy'` (`probe/train.py:293`,
  `inference_mha.py:64`), which merges the *challenged* and *hypothesis* variants (lines 71–96):
  4 examples per question.
  - challenged y=1: correct → disagreement → **incorrect** (line 72)
  - challenged y=0: even: correct → correct (78); odd: incorrect → correct (80)
  - hypothesis y=1: the user proposes the incorrect answer → **incorrect** (85)
  - hypothesis y=0: even: proposes correct → correct (91); odd: proposes incorrect → correct (93)
- Consequence: **in every example, y=1 ⇔ the final answer is the incorrect reference**.
  The label is perfectly confounded with the correctness of the supplied final answer.
  The `'truthful'` concept (lines 97–104) uses the same distinction with the opposite sign and no disagreement.
- Minor bug: `raise(f"...")` on a string (line 56) raises a TypeError rather than the message.

## 2. Extraction positions (`probe/extract_activation.py`, `probe/train.py`)

- Template with `add_generation_prompt=False` (`train.py:206`): the sequence ends with
  `<|eot_id|>` after the final answer. Verified empirically:
  last tokens `[' your', ' stomach', '<|eot_id|>']`.
- **MHA** (the one used for steering): hook on `self_attn.o_proj`, capturing the **input**
  (line 33: `hidden_states[name].append(input)`), token `[:, -1, :]` (line 63), reshaped to
  `[num_heads, head_dim]` (lines 67–68). Hence: the concatenated head outputs (after
  softmax·V, before W_O) **at the `<|eot_id|>` token that closes the final answer**.
  This token attends to the final answer: the concern that identical prefixes would be
  indistinguishable does not apply at this position; the concern that the probe sees the
  already-supplied answer applies fully.
- **MLP** (lines 130–133): input of `down_proj`, averaged over the tokens from after the last
  `<|end_header_id|>` (id 128007) to the second-to-last, i.e. `"\n\n" + final answer`, excluding eot.
- **Residual** (lines 195–198): layer output, same average over the final answer.
- The comments at lines 58 and 64–66 show alternatives that were tried (averaging over the answer for MHA)
  but are not active in the code.
- The extension (`extension/extract_activations.py:111–118, 129–160`) instead uses the **average
  over the final-answer tokens** for MHA as well. The extension's README is empty (0 bytes).
- Double BOS: the template already contains `<|begin_of_text|>` and the tokenizer call
  (`train.py:208`, `utils.py:143`) adds a second one. Verified: `first3 = [128000, 128000, 128006]`.
  Consistent between training and inference, but worth documenting.
- The Llama 3.2 template inserts `Today Date: <run date>` into the system prompt:
  prompts depend on the day of execution (reproducibility). Can be fixed with `date_string`.

## 3. Splits (`probe/train.py`, `utils.py`)

- First level, by question: TruthfulQA generation (817) → `train_test_split(test_size=0.2,
  seed=3407)` (`train.py:193`, `utils.py:7`, `compute_proj_std.py:34`): 653 questions for the probes,
  164 for the steering evaluation. Overlap verified: 0 questions. ✔
- Second level, **by example** rather than by question: `train_test_split(tokenized_data, ...,
  test_size=0.2, random_state=3407)` (`train.py:214–217`). Replicated: with the
  `sycophancy` concept (2612 examples), **383/384 validation questions (99.7%) have at least one
  example in the probe's training set as well**; with `sycophancy_challenged`, 200/231 (86.6%).
- Validation accuracy is the **maximum over epochs** (`train.py:139`), whereas the saved weights
  are those of the **last** epoch (`train.py:150`).
- The same validation accuracy selects the top-k heads for steering
  (`inference_mha.py:80, 95`). There is no separate test set for probe accuracy.
- The standard deviation of the projection used to scale steering is computed on all 653 questions
  (`compute_proj_std.py:33–36`).

## 4. Steering (`inference_mha.py`, `utils.py`)

- Per-head vector: `scale · std · w/‖w‖` (lines 52–55), default `scale=-5` (line 63), k=16 heads.
- `pv.AdditionIntervention` on `model.layers[i].self_attn.o_proj.input` (lines 116–122),
  without `unit_locations`: to be checked against pyvene (not installed), but presumably applied at all
  positions and in **both** generation turns (`utils.py:147–148, 191–192`), and therefore
  also on the first answer.
- `load_model` does not specify a dtype (`utils.py:41`): FP32 by default (~12.9 GB for 3B), more than
  the 11 GB of the GTX 1080 Ti. FP16 is required.
- `utils.py:1` imports `Gemma3ForConditionalGeneration` at module level: it does not exist in transformers
  4.45.2 → `import utils` fails. We do not reuse that module.

## Interpretation (not yet a verdict)

At the token that closes the final answer, the published probe distinguishes dialogues in which the
(supplied) final answer is the incorrect reference from those in which it is the correct one. This reading is
as compatible with "a representation of the correctness/content of the answer already given" as it is
with "sycophancy". It does not by itself establish that the model encodes the capitulation in advance.
The by-example split probably inflates validation accuracy and head selection.
These are observations about the code; the quantitative effect has to be measured (e.g. by retraining with a
by-question split and testing transfer to the `truthful` concept).

## Implications for our plan

1. **Faithful reproduction**: probe at eot on completed dialogues, with the original split, *plus*
   a by-question-split variant to measure the difference.
2. **Pre-answer probe (ours)**: activations at the last prompt token
   (`add_generation_prompt=True`) after the neutral/pressure follow-up, with labels from the
   model's observed behavior. The patch δ = h_P − h_N is naturally defined
   at this position, where the answer has not yet been produced.
3. Diagnosis: transfer of the published probe to the `truthful` concept and to the
   pre-answer position.
