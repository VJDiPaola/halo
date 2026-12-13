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
amendment 0.25. Candidate sets are scored with a chance-corrected measure, so naming every candidate or none
scores 0. Three constant answers score 0.12 to 0.13 on these scenarios.

To score a model, run in the Halo image from the root of the
[competition fork](https://github.com/VJDiPaola/halo/tree/work/slate_audit):

```bash
python -m slate_audit.evaluate --model unsloth/gpt-oss-20b-BF16 --seed 0
```

That command regenerates these scenarios from their seeds. `--eval_data VDiPaola/slate-audit-eval` reads them
from this repository instead.

## Results

Mean of three seeds, temperature 0.2, 16,384-token cap:

| Split | `unsloth/gpt-oss-20b-BF16` | `VDiPaola/gpt-oss-20b-slate-audit` |
|---|---|---|
| `test_id` | 0.648 | 0.987 |
| `test_term` | 0.547 | 0.857 |
| `test_ood` | 0.631 | 0.871 |
| Mean | 0.609 | 0.905 |
