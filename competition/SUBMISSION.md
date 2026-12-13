# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @VJDiPaola
- Branch of the public fork that holds the final code: work

## What changed and why

Slate Audit teaches gpt-oss-20b to audit how an institution applies a policy whose key terms are undefined: work
out each reviewing team's reading from its past decisions, replay the review on a slate of candidates, see what
is selected once capacity runs out and which board commitments break, and name an amendment that fixes it. The
work is the new package `slate_audit/`, beside Halo; no file under `halo/` changes. It holds a seeded scenario
generator with a resolver that computes the exact answer, a chance-corrected scorer, a writer of worked
derivations, a Halo SFT recipe (LoRA on attention and experts at EP8) and a one-command evaluation. The model
trains on synthetic museum acquisition scenarios only. It is scored on museum scenarios with the training terms,
on a museum term held out of training, and on procurement and grants, two domains held out entirely.

## Result

Mean score over the three held-out splits, from 0 to 1: 0.6088 for the base model, 0.905 for
[VDiPaola/gpt-oss-20b-slate-audit](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit). Each is the mean of
3 runs (sampling seeds 0, 1, 2) on the same 300 scenarios, temperature 0.2, top-p 0.95, 16384-token cap, through
vLLM on one B200. Training seed 42.

- `test_id`, museum with training terms: 0.6482 to 0.987
- `test_term`, museum with a held-out term: 0.5468 to 0.8574
- `test_ood`, procurement and grants: 0.6314 to 0.8706
- Headline by sampling seed: 0.6222 to 0.9023, 0.6362 to 0.9101, 0.568 to 0.9026
- 300 fresh scenarios (offset 3000), one run each: 0.6188 to 0.8893
- The earlier third model, same conditions: 0.8278
- `run.command`, 15 scenarios with Halo's loader on one B200, one run each: 0.4352 to 0.9396

## How to reproduce

```bash
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --count 5 --seed 0 --num_gpus 1
```

1 GPU, measured on a B200, 6 minutes with the model download. `--model unsloth/gpt-oss-20b-BF16` scores the base
model. The full evaluation is `python -m slate_audit.evaluate --model <model> --seed <seed>`; with
`--serve --raw_harmony` in Halo's vLLM image it runs through a vLLM server, which is how the result was measured.
Training data: [slate-audit-sft](https://huggingface.co/datasets/VDiPaola/slate-audit-sft). Evaluation data:
[slate-audit-eval](https://huggingface.co/datasets/VDiPaola/slate-audit-eval). Writeup: `slate_audit/WRITEUP.md`.

## What it builds on

Nothing beyond Halo and the base model.

## Limits

The scenarios are synthetic and rule-based, and the model was not tested on real policy documents. Transfer was
measured on one held-out museum term and two other domains. The change of the last training run was chosen after
reading the previous model's cut-off replies on the test scenarios; the fresh-scenario point was measured after
all choices. `run.command` needs `slate_audit/`, which the base commit does not have: the baseline of every
number is the base model, not the base commit. `limitations` and `notes` in the manifest have the rest.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @VJDiPaola, 2026-12-02
