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

# Slate Audit training data

![Slate Audit training collection of 9,600 museum cases](assets/slate-audit-sft.png)

I generated 9,600 synthetic museum acquisition cases to fine-tune
[gpt-oss-20b](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit) for the White Circle Halo Competition,
track `ft-gpt-oss`.

[Read the Slate Audit writeup](https://slate-audit-halo.lovable.app)

## Contents

`train.jsonl` covers generator seeds 100000 to 109599. Halo held out 192 rows to track loss and
trained on the other 9,408.

Each case gives 10 to 14 candidates and a policy with one or two undefined terms. The prompt includes
possible definitions, past decisions, capacity limits, the board's commitments and possible amendments.
In 960 cases none of the amendments works, so the correct value of `amendment` is `null`.

## Row format

| Field | Content |
|---|---|
| `scenario_id` | split and seed, for example `train-100000` |
| `split`, `domain_id`, `term_ids` | `train`, `museum`, the undefined terms of the policy |
| `messages` | a user turn with the prompt, and an assistant turn with `thinking` (the worked derivation) and `content` (the answer as JSON) |

## How it was made

The generator writes each case, applies the rules and records the steps in `thinking`. It checks
that each answer scores 1.0 before saving the row. No model supplied labels.
Run this command from the root of the [work branch](https://github.com/VJDiPaola/halo/tree/work).

```bash
python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir /tmp/slate_audit_data
```

That command writes `sft/train.jsonl` with the same bytes as the file here (sha256
`0af28a34aec82a80a76166617814de2ab0c43fea46f221a8ded3cb4d0aac30cb`).

## How the evaluation differs

Training uses 14 museum terms. The [evaluation](https://huggingface.co/datasets/VDiPaola/slate-audit-eval)
uses different seeds and institution names. It adds "verified provenance" and two domains absent
from training, procurement and grants. Both datasets use the same prompt template. No scenario ID
or exact prompt appears in both. Replace `--mode sft` with `--mode all` to build both datasets
and check for exact overlap. This check cannot rule out near duplicates.
