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
  - split: train
    path: train.jsonl
---

# Slate Audit SFT

This dataset was made for the White Circle Halo Competition, track `ft-gpt-oss`. It is the full training data of
[VDiPaola/gpt-oss-20b-slate-audit](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit).

[Read the Slate Audit writeup](https://github.com/VJDiPaola/halo/blob/work/slate_audit/WRITEUP.md)

## Contents

`train.jsonl`: 9,600 museum acquisition scenarios (generator seeds 100000 to 109599). The training run held out
2% of them (192 rows) for its loss curve and trained on the other 9,408.

Each scenario gives a policy with one or two undefined terms, the readings staff use, each reviewing team's past
decisions, a slate of 10 to 14 candidates, capacity limits, the board's commitments and the amendments the board
could adopt. 960 of the scenarios are dead ends: none of the amendment options works, and the answer's
`amendment` is `null`.

## Row format

| Field | Content |
|---|---|
| `scenario_id` | split and seed, for example `train-100000` |
| `split`, `domain_id`, `term_ids` | `train`, `museum`, the undefined terms of the policy |
| `messages` | a user turn with the prompt, and an assistant turn with `thinking` (the worked derivation) and `content` (the answer as JSON) |

## How it was made

A seeded generator writes every scenario and a resolver computes its answer, so no model generated any of the
data. The derivation in `thinking` is written by code from the resolver's output, and each row is checked to
score 1.0 before it is written. The code is
[slate_audit/](https://github.com/VJDiPaola/halo/tree/work/slate_audit) in the competition fork:

```bash
python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir /tmp/slate_audit_data
```

That command writes `sft/train.jsonl` with the same bytes as the file here (sha256
`0af28a34aec82a80a76166617814de2ab0c43fea46f221a8ded3cb4d0aac30cb`).

## Split from the evaluation

Training uses 14 museum terms. The evaluation,
[VDiPaola/slate-audit-eval](https://huggingface.co/datasets/VDiPaola/slate-audit-eval), draws from separate seed
ranges and institution names, adds a museum term that training never sees ("verified provenance") and two
domains that training never sees (procurement and grants). The published splits have no scenario ID or
exact prompt in common. Run the generator with `--mode all` in place of `--mode sft` to build both
datasets and check for exact overlap. They share a prompt template.
