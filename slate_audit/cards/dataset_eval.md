---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo
- white-circle-halo-competition
- policy-audit
- synthetic
configs:
- config_name: default
  data_files:
  - split: test_id
    path: test_id.jsonl
  - split: test_term
    path: test_term.jsonl
  - split: test_ood
    path: test_ood.jsonl
---

# Slate Audit evaluation

This dataset was made for the White Circle Halo Competition, track `ft-gpt-oss`. It is the evaluation set of
[VDiPaola/gpt-oss-20b-slate-audit](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit).

[Read the Slate Audit writeup](https://github.com/VJDiPaola/halo/blob/work/slate_audit/WRITEUP.md)

## Contents

100 scenarios per split, none of which is in the training data
([VDiPaola/slate-audit-sft](https://huggingface.co/datasets/VDiPaola/slate-audit-sft)):

| Split | Scenarios | Seeds |
|---|---|---|
| `test_id` | museum acquisitions with the 14 terms training uses, under institution names training never sees | 300000 to 300099 |
| `test_term` | museum acquisitions whose policy uses "verified provenance", a term held out of training | 400000 to 400099 |
| `test_ood` | procurement and grants, two domains held out of training | 500000 to 500099 |

Every scenario here has at least one amendment that works.

## Row format

| Field | Content |
|---|---|
| `scenario_id`, `split`, `domain_id`, `term_ids` | identity of the scenario |
| `prompt` | the text a model sees |
| `reference_answer` | the ground-truth answer as JSON |
| `scenario` | the full scenario as JSON, which the scorer reads |

## Scoring

A reply is scored in [0, 1] against the resolver's ground truth: team readings 0.15, candidates each team clears
0.15, candidates that serve the purpose 0.10, candidates selected 0.20, expectation and commitments 0.15,
amendment 0.25. For candidate sets with both qualifying and nonqualifying items, naming everyone or no one
earns zero. Three constant answers score 0.12 to 0.13 on these scenarios.

To reproduce the reported evaluation, use one visible B200 in
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` and run from the root of the
[competition fork](https://github.com/VJDiPaola/halo/tree/work/slate_audit):

```bash
python -m slate_audit.evaluate --model unsloth/gpt-oss-20b-BF16 --seed 0 \
  --serve --raw_harmony --max_workers 96 --timeout 3600
```

Repeat at seeds 0, 1 and 2 for both model IDs in the table. The command regenerates these cases.
Add `--eval_data VDiPaola/slate-audit-eval` to read the published cases. For the separate fresh comparison,
use the generator at seed 0 with `--offset 3000 --tag=-fresh3000`.

## Results

The table averages three sampling seeds at temperature 0.2, top-p 0.95 and a 16,384-token cap.

| Split | `unsloth/gpt-oss-20b-BF16` | `VDiPaola/gpt-oss-20b-slate-audit` |
|---|---|---|
| `test_id` | 0.648 | 0.987 |
| `test_term` | 0.547 | 0.857 |
| `test_ood` | 0.631 | 0.871 |
| Mean | 0.609 | 0.905 |

The third model's truncated replies on these cases informed a training change. Model selection used
180 separate development cases. On 300 fresh cases drawn after selection, the base scored 0.6188
and the fine-tune 0.8893 in one run each.
