# Slate Audit

- Post-training track `ft-gpt-oss` · Model `unsloth/gpt-oss-20b-BF16`
- Best-use tracks `modal`, `openrouter` and `lovable`
- Team lead: @VJDiPaola
- Public fork branch: `work` in `VJDiPaola/halo`

## What changed and why

Does an emerging artist need a short career, or does it matter more that no museum has given them a solo
show? I fine-tuned gpt-oss-20b with Halo to infer each team's rules from past decisions, work out who
qualifies under a budget and propose a policy amendment. The [generator and scorer](../slate_audit/)
use the same rules to solve each case and check the answer. Training used only synthetic museum cases.

## Results

The mean score rose from **0.6088 to 0.9050** on 300 scenarios. Both models ran through vLLM on one B200
at sampling seeds 0, 1 and 2, temperature 0.2, top-p 0.95 and a 16,384-token cap.

| Evaluation | Base | Fine-tuned |
|---|---:|---:|
| Museum, familiar terms | 0.6482 | 0.9870 |
| Museum, unseen term | 0.5468 | 0.8574 |
| Procurement and grants | 0.6314 | 0.8706 |
| Fresh scenarios, one run at offset 3000 | 0.6188 | 0.8893 |

The base hit the cap on 230 of 900 replies. The fine-tune finished every reply and used 73.5% fewer
completion tokens on average. Across the 670 pairs where the base finished, scores rose from 0.8178 to 0.9103.

## How to reproduce

Run from `work`. Training uses Halo's Blackwell 1.3.0 image on eight B200s and seed 42.

```bash
bash -ec 'd=$(mktemp -d /tmp/slate-audit.XXXXXXXX) &&
  python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir "$d" &&
  sed "s|^dataset:.*|dataset: $d/sft/train.jsonl|" slate_audit/configs/gptoss_20b_sft.yaml > "$d/train.yaml" &&
  exec torchrun --nproc_per_node=8 scripts/training/sft.py "$d/train.yaml" \
  --test_size=0.02 --output_dir="$d/checkpoints" --report_to=none'
```

For evaluation, use one B200 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`. Repeat for each seed
and substitute the base model ID above for the [fine-tuned model](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit).

```bash
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0 \
  --serve --raw_harmony --max_workers 96 --timeout 3600
```

[Training data](https://huggingface.co/datasets/VDiPaola/slate-audit-sft) ·
[Evaluation data](https://huggingface.co/datasets/VDiPaola/slate-audit-eval) ·
[Writeup](https://slate-audit-halo.lovable.app) · [X post](https://x.com/teamvinceai/status/2132359391022047367) ·
[Evaluation logs](../runs/final_eval/)

## Reuse and limits

I used Halo and the base model above. After reading the third model's truncated test replies, I added
training cases with no working amendment. I chose the final model on 180 separate development cases,
then ran each model once on fresh cases. I have not tested real policies or general capabilities.

## Acknowledgment

- Rules read and accepted by: @VJDiPaola, 2026-12-02
