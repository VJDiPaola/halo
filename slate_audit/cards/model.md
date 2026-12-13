---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
datasets:
- VDiPaola/slate-audit-sft
- VDiPaola/slate-audit-eval
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- halo
- white-circle-halo-competition
- gpt-oss
- policy-audit
---

# gpt-oss-20b Slate Audit

This model was made for the White Circle Halo Competition, track `ft-gpt-oss`. It is `unsloth/gpt-oss-20b-BF16`
fine-tuned with [Halo](https://github.com/whitecircle/halo) to audit how an institution applies a policy whose
key terms are undefined.

## What it does

The prompt gives a policy clause, the board's purpose, the readings staff use for each undefined term, each
reviewing team's past decisions, a slate of candidates, capacity limits, the board's commitments and the
amendments the board could adopt. The model works out:

1. which reading each team applies, from its past decisions;
2. which candidates each team clears;
3. which candidates serve the board's purpose;
4. which candidates are selected under the current review, after capacity;
5. whether the board's expectation is met, and which commitments are broken;
6. an amendment that works, or `null` when none of the options does.

It reasons in the Harmony analysis channel and ends with one JSON object in the final channel.

## Training

- Method: supervised fine-tuning with Halo 1.3.0 on the `competition` branch, LoRA (rank 64, alpha 128) on the
  attention projections and the expert projections, merged into the weights on save.
- Data: 9,600 synthetic museum acquisition scenarios from
  [VDiPaola/slate-audit-sft](https://huggingface.co/datasets/VDiPaola/slate-audit-sft), each with a worked
  derivation; the run held out 192 of them for its loss curve. No procurement or grant scenario and no scenario
  with the term "verified provenance" is in training.
- Run: one epoch, 257 steps, learning rate 1e-4, rows up to 12,288 tokens, 8 B200 GPUs on Modal, 497 seconds
  of training.
- Code, recipe and logs: [slate_audit/](https://github.com/VJDiPaola/halo/tree/work/slate_audit) in the
  competition fork.

## Results

Mean of three seeds on 100 scenarios per split from
[VDiPaola/slate-audit-eval](https://huggingface.co/datasets/VDiPaola/slate-audit-eval), temperature 0.2,
16,384-token cap, score in [0, 1]. A reply cut off at the cap scores 0.

| Split | Base | This model |
|---|---|---|
| Museum acquisitions, terms seen in training | 0.648 | 0.987 |
| Museum acquisitions, a term held out of training | 0.547 | 0.857 |
| Procurement and grants, held out entirely | 0.631 | 0.871 |
| Mean of the three | 0.609 | 0.905 |

The base model was cut off on 230 of 900 replies and this model on none. Replies average about 2,700 tokens
against about 10,000 for the base.

## Use

Build the prompt with `slate_audit.prompts.render_prompt` and score a reply with `slate_audit.scoring.score_text`.
To score the model on the test splits, run in the Halo image from the root of the fork:

```bash
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0
```

That loads the model with Halo's loader. The numbers above were measured through a vLLM server in Halo's vLLM
image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`), which the same command starts with
`--serve --raw_harmony`. Both keep gpt-oss's attention sinks live. Other serving stacks were not tested.

## Limits

- The scenarios are synthetic and rule-based. The model has not been tested on real policy documents.
- Transfer was measured on two other domains, procurement and grants, and on one held-out museum term.
- On 88 of 900 test replies it answered that no amendment works, although every test scenario has one.
- It is a research artifact and no substitute for legal or governance review.
