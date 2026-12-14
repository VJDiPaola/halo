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

![Slate Audit lettering beside a cantilevered house in a forest](assets/slate-audit-model.png)

I fine-tuned `unsloth/gpt-oss-20b-BF16` with [Halo](https://github.com/whitecircle/halo) for the
White Circle Halo Competition, track `ft-gpt-oss`. Given past decisions, the model infers how each
team interprets a policy and predicts which candidates the institution will select.

[Read the Slate Audit writeup](https://slate-audit-halo.lovable.app)

## What it does

For example, a museum registrar might count an artist as emerging until their first solo museum
show. The board might mean fewer than ten years of exhibiting. The prompt supplies the possible
definitions, past decisions, candidates, capacity limits, commitments and policy options.

The model uses the Harmony analysis channel and returns one JSON object in the final channel.
It reports each team's definitions and approvals, which candidates match the board's purpose,
who gets selected and whether the outcome meets expectations or breaks commitments. It proposes
an amendment or returns `null` if none works.

## Training

Halo 1.3.0 applied LoRA (rank 64, alpha 128) to attention and expert projections and merged the
adapters into the weights on save. Of the 9,600 [synthetic museum cases](https://huggingface.co/datasets/VDiPaola/slate-audit-sft),
Halo used 9,408 for supervised fine-tuning and held out 192 to track loss. Training excluded
procurement, grants and the museum term "verified provenance."

The [training loop](https://github.com/VJDiPaola/halo/blob/work/runs/sft_v4_dev/v4-T-train.log)
took 497.2 seconds on eight B200s on Modal. The [recipe](https://github.com/VJDiPaola/halo/blob/work/slate_audit/configs/gptoss_20b_sft.yaml)
used one epoch, 257 steps, a learning rate of 0.0001 and sequences up to 12,288 tokens.

## Results

Each score averages three seeds on 100 [cases per split](https://huggingface.co/datasets/VDiPaola/slate-audit-eval).
Both models used temperature 0.2, top-p 0.95 and a 16,384-token cap. Scores range from 0 to 1.

| Split | Base | This model |
|---|---|---|
| Museum, familiar terms | 0.6482 | 0.9870 |
| Museum, unseen term | 0.5468 | 0.8574 |
| Procurement and grants | 0.6314 | 0.8706 |
| Mean | 0.6088 | 0.9050 |

The base hit the cap before giving a scorable answer on 230 of 900 replies. The fine-tuned model
finished all 900. Mean completion length fell
from 10,045 to 2,657 tokens. On the 670 pairs where the base finished, the scores were 0.8178 and 0.9103.

## Use

Build the prompt with `slate_audit.prompts.render_prompt` and score a reply with `slate_audit.scoring.score_text`.
To reproduce the reported scores, run from the root of the [work branch](https://github.com/VJDiPaola/halo/tree/work) on one visible B200 in
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`.

```bash
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0 \
  --serve --raw_harmony --max_workers 96 --timeout 3600
```

Repeat with sampling seeds 0, 1 and 2 for both this checkpoint and `unsloth/gpt-oss-20b-BF16`.
The command starts vLLM locally. A separate check with the Halo loader covered 15 cases.

## Limits

- I read truncated test replies from the third run before changing the training data. After model
  selection, I ran each model once on 300 fresh cases. The base scored 0.6188 and this model 0.8893.
- Every main test case has a solution. The model still returned `null` in 88 of 900 replies.
- I tested synthetic cases only. Real policy documents, general instruction following, knowledge,
  math and tool use remain untested. This research model cannot replace legal or governance review.
