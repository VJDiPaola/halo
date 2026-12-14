# Slate Audit

- **Track** `ft-gpt-oss` · **Model** `unsloth/gpt-oss-20b-BF16` · **Best-use track** `modal`
- Team lead: @VJDiPaola
- Public fork branch: `work` in `VJDiPaola/halo`

## What changed and why

Two teams can follow the same policy and disagree about who qualifies. Slate Audit uses their past decisions
to infer each team's definitions, replay the review under capacity limits and find an amendment that meets
the board's goals. The new [package](../slate_audit/) generates synthetic cases and worked solutions, scores
answers against a deterministic resolver and fine-tunes gpt-oss-20b with Halo. Training used museum cases only.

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
[Writeup](https://slate-audit-halo.lovable.app) · [Evaluation logs](../runs/final_eval/)

## Reuse and limits

The project builds on Halo and the base model. We used the third model's truncated test replies to design
the last training change, chose between models on 180 separate development cases and then ran the fresh
comparison once. Real policies and general capabilities remain untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @VJDiPaola, 2026-12-02
