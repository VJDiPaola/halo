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

![Slate Audit evaluation collection of 300 cases across three splits](assets/slate-audit-eval.png)

These 300 synthetic cases test whether [the model](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit)
can infer how teams apply a policy and find an amendment that works. I built this evaluation
for the White Circle Halo Competition, track `ft-gpt-oss`.

[Read the Slate Audit writeup](https://slate-audit-halo.lovable.app)

## Contents

Each split has 100 cases. The [training data](https://huggingface.co/datasets/VDiPaola/slate-audit-sft)
uses the same prompt template but shares no scenario IDs or identical prompts with this evaluation.

| Split | Scenarios | Seeds |
|---|---|---|
| `test_id` | New museums using the 14 terms from training | 300000 to 300099 |
| `test_term` | Museum policies using the unseen term "verified provenance" | 400000 to 400099 |
| `test_ood` | 50 procurement and 50 grant cases, both domains absent from training | 500000 to 500099 |

Every scenario here has at least one amendment that works.

## Row format

| Field | Content |
|---|---|
| `scenario_id`, `split`, `domain_id`, `term_ids` | identity of the scenario |
| `prompt` | the text a model sees |
| `reference_answer` | the ground-truth answer as JSON |
| `scenario` | the full scenario as JSON, which the scorer reads |

## Scoring

The scorer compares each reply with the solution computed from the rules. Scores range from 0 to 1.

| Part of the answer | Weight |
|---|---:|
| Each team's definitions | 15% |
| Each team's approvals | 15% |
| Candidates who serve the board's purpose | 10% |
| Final selections after capacity limits | 20% |
| Expectations and commitments | 15% |
| Policy amendment | 25% |

When some candidates qualify and others do not, naming everyone or no one earns zero for that set.
Three fixed answers scored between 0.12 and 0.13.

To reproduce the reported evaluation, use one visible B200 in
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`. Run from the root of the
[work branch](https://github.com/VJDiPaola/halo/tree/work).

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
| `test_id` | 0.6482 | 0.9870 |
| `test_term` | 0.5468 | 0.8574 |
| `test_ood` | 0.6314 | 0.8706 |
| Mean | 0.6088 | 0.9050 |

I changed the training data after examining the third model's truncated replies on these cases.
I chose the final model on 180 separate development cases, then ran each model once on 300 fresh
cases. The base scored 0.6188 and the fine-tuned model scored 0.8893.
