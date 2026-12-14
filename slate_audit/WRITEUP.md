# Slate Audit

White Circle Halo Competition · Team lead: @VJDiPaola

Post-training track · OpenAI gpt-oss (`ft-gpt-oss`)

## Who counts as an emerging artist?

The Three Forks Art Museum wants low-maintenance work by emerging artists. Its registrar accepts a gift
that needs 20 hours of care a year. The artist has been exhibiting for 12 years.

The registrar checked whether the work could go into ordinary storage and whether the artist had ever
had a solo museum show. The board had different tests in mind. It wanted to spend at most four hours
a year on care and support artists who had been exhibiting for fewer than ten years.

The gift is W01, a work on paper in the [first synthetic case](https://huggingface.co/datasets/VDiPaola/slate-audit-eval/viewer/default/test_id?row=0).
One team's approval is enough. Of the four works the museum takes, only W01 falls outside the board's
stated purpose.

I built Slate Audit to find out whether a model could reconstruct the rules each team used from its
past decisions. At sampling seed 0, the base model ran out of tokens. The fine-tuned model recovered
all three teams' rules and identified W01. Its proposed amendment allowed works that could travel
without a courier, required fewer than ten years of exhibiting and ruled out purchases over $60,000.
That combination met the board's goals for this group of works.

## Results

I fine-tuned gpt-oss-20b with Halo on synthetic museum decisions. Its mean audit score rose from
**0.6088 to 0.9050** on 300 cases. The model improved on procurement and grant decisions even though
it had seen neither in training.

| Test split | Base | Fine-tuned | Gain (95% interval) |
|---|---:|---:|---:|
| Museum, familiar terms | 0.6482 | 0.9870 | +0.339 (0.284 to 0.395) |
| Museum, unseen term | 0.5468 | 0.8574 | +0.311 (0.245 to 0.375) |
| Procurement and grants | 0.6314 | 0.8706 | +0.239 (0.180 to 0.299) |
| Mean across splits | 0.6088 | 0.9050 | +0.296 (0.262 to 0.331) |

Each split has 100 cases. Both models answered each case at sampling seeds 0, 1 and 2 through vLLM on
one B200 per job, with temperature 0.2, top-p 0.95 and a 16,384-token cap. I averaged the three scores
for each case and weighted the splits equally. The intervals resample paired cases within each split
with replacement, using 100,000 bootstrap draws and the 2.5th and 97.5th percentiles.

I used errors from an earlier model on these cases to revise training. After choosing the final model,
I ran each model once on 300 fresh cases at offset 3000 and seed 0. The base scored 0.6188 and the
fine-tuned model scored 0.8893. The gain was 0.270 (95% interval 0.221 to 0.321).

### How much did finishing the answer matter?

| Measured across 900 replies per model | Base | Fine-tuned |
|---|---:|---:|
| Mean completion tokens | 10,045 | 2,657 |
| Replies cut off | 230 | 0 |
| Perfect answers | 269 | 584 |

The fine-tuned model used 73.5% fewer completion tokens on average. Most of the gain came from the
230 replies where the base hit the cap before giving a scorable answer. The base scored zero on
those replies. The fine-tuned model averaged 0.8896 on the same cases and seeds, accounting for
about 0.227 of the 0.296 overall gain.

Both models finished the other 670 pairs. Their scores were 0.8178 and 0.9103. Restricting the
comparison to replies the base finished cannot tell us what a higher token cap would do.

## What the audit measures

Each case gives two to four teams a policy with one or two undefined terms. Past approvals and refusals
reveal which of three definitions each team uses for each term. The model must replay the review on
10 to 14 candidates in order. An approval can still fall through when the next item exceeds the remaining
budget or another capacity limit.

The model returns one JSON object. A program applies the rules to the same record and scores each
part of the answer.

| Question | Weight |
|---|---:|
| How does each team define the terms? | 15% |
| Which candidates does each team approve? | 15% |
| Which candidates serve the board's purpose? | 10% |
| Who gets selected within the limits? | 20% |
| Does the outcome meet expectations and honor the board's commitments? | 15% |
| Which amendment fixes the outcome? | 25% |

When some candidates qualify and others do not, naming everyone or no one earns zero for that set.
A working amendment gets half credit if it adds an unnecessary safeguard.

The first split uses the 14 familiar museum terms at new institutions. The second introduces
"verified provenance." The third has 50 procurement and 50 grant cases. Training and evaluation
share a prompt template. I found no shared scenario IDs or identical prompts. I have not ruled
out near duplicates.

## What changed during training

I generated 9,600 museum cases. For each one, the generator wrote the prompt, solved the case and
recorded the steps. It checked that the answer earned full credit before saving it. Halo trained
on 9,408 cases and held out 192 to track loss.

The first run scored 0.77 on 72 development cases. Showing every field comparison and tracing how each
amendment affected capacity raised that to 0.82. I then expanded the museum vocabulary from four terms
to 14. The third model scored 0.8278 on the main evaluation, but 58 of its 900 replies ran out of tokens.

In those test replies I saw the model keep listing options after a mistake left it unable to find a
working amendment. Every training case so far had a solution. For the fourth run, I numbered the
search steps and made 960 of the 9,600 cases unsolvable. The right answer on those cases was `null`.

I chose between the last two models on 180 separate development cases. Their scores were 0.8202 and
0.9017. The fourth model did slightly worse on familiar museum terms there, but improved on the other
two splits.

### Where it still fails

On the unseen museum term, the model misread at least one team in 119 of 300 replies. It did so in
5 of 300 on familiar museum terms and 18 of 300 on procurement and grants.

Every main test case has a working amendment. The model returned `null` in 88 of 900 replies anyway.
The test therefore measures how often it gives up too soon. It cannot establish whether the model
recognizes a genuinely unsolvable case. I have no results on real policy files or on broader instruction
following, general knowledge, math or tool use.

## How to reproduce

Run the commands from the root of the [work branch](https://github.com/VJDiPaola/halo/tree/work).

### Score the two models

Use one visible B200 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`. The command starts a local
server, requests the raw Harmony output and writes results under `/tmp/slate_audit_eval`.

```bash
for model in unsloth/gpt-oss-20b-BF16 VDiPaola/gpt-oss-20b-slate-audit
do
  for seed in 0 1 2
  do
    python -m slate_audit.evaluate --model "$model" --seed "$seed" \
      --serve --raw_harmony --max_workers 96 --timeout 3600 || exit 1
  done
done
```

For the fresh comparison, run each model at seed 0 with `--offset 3000 --tag=-fresh3000`.
The tag keeps those files separate. The original [main runs](https://github.com/VJDiPaola/halo/tree/work/runs/final_eval)
reused a server across seeds and loaded the merged checkpoint from disk. The
[fresh runs](https://github.com/VJDiPaola/halo/tree/work/runs/submission_checks) used the published model.

A separate check used Halo's own loader with `--count 5 --seed 0 --num_gpus 1` in place of the serving
flags. On those 15 cases the base scored 0.4352 and the fine-tune 0.9396. This loader samples in batches,
so changing the batch size or GPU count can change the draws. The results table uses vLLM throughout.

### Train with Halo

Use eight B200s on one node in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The
[recipe](https://github.com/VJDiPaola/halo/blob/work/slate_audit/configs/gptoss_20b_sft.yaml) uses
expert parallelism 8, LoRA rank 64 on attention and expert projections, a learning rate of 0.0001
and training seed 42. Halo packs rows to 12,288 tokens. It computes loss on the derivation and the
final answer, keeps the pretrained attention sinks frozen and merges the adapters when saving.

The recipe names the dataset on Hugging Face. The original job regenerated the rows locally.
The command below does the same with a temporary copy of the recipe. Allow room under `/tmp`
for the data and merged checkpoint.

```bash
bash -ec 'd=$(mktemp -d /tmp/slate-audit.XXXXXXXX) &&
  python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir "$d" &&
  sed "s|^dataset:.*|dataset: $d/sft/train.jsonl|" slate_audit/configs/gptoss_20b_sft.yaml > "$d/train.yaml" &&
  exec torchrun --nproc_per_node=8 scripts/training/sft.py "$d/train.yaml" \
  --test_size=0.02 --output_dir="$d/checkpoints" --report_to=none'
```

The original [Modal job](https://github.com/VJDiPaola/halo/blob/work/slate_audit/modal_app.py)
took 15 minutes 43 seconds including data generation. To run it on Modal, configure your account
and the launcher's `huggingface-secret`.
The [training loop](https://github.com/VJDiPaola/halo/blob/work/runs/sft_v4_dev/v4-T-train.log)
took 497.2 seconds for one epoch of 257 steps. The portable command above has not been timed separately.

```bash
python -m modal run slate_audit/modal_app.py::train_sft \
  --run-name gptoss-20b-sft-v4 --train-count 9600 --num-train-epochs 1
```

## Third-party materials

- [Halo 1.3.0](https://github.com/whitecircle/halo/tree/85b2d5569cf6) supplied the trainer. The evaluation used Halo's vLLM 0.32.0 image listed above.
- The base was [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e), OpenAI's gpt-oss-20b in BF16. The [fine-tuned checkpoint](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit) follows its Apache 2.0 license.
- The [training rows](https://huggingface.co/datasets/VDiPaola/slate-audit-sft/tree/cde2d0bbae7d0cb35f20ca48c1888e312f20dfc9) and [evaluation cases](https://huggingface.co/datasets/VDiPaola/slate-audit-eval/tree/e58cb9bff9d63153baca73723b244afec1f0fa3c) came from the Slate Audit generator. No external dataset or model supplied labels.
- Early difficulty checks used `openai/gpt-oss-20b` through OpenRouter and `mistral-small-2603` and `ministral-14b-2512` through Mistral's API. Those pilots are separate from the comparisons above.

## Platforms used

I'm also entering the best-use tracks for Modal, OpenRouter and Lovable.

| Platform | Use |
|---|---|
| Modal | I ran four full training jobs, one interrupted job and smoke tests on eight B200s. Each GPU evaluation used one B200. The project billing report showed $115.73 on December 13. |
| OpenRouter | Six 60-case pilots with `openai/gpt-oss-20b` helped me check task difficulty and the effect of a longer token budget. The pilots produced 360 responses. I kept them separate from the final scores. |
| Lovable | I built one interactive writeup. Readers can switch between the registrar's and the board's definitions to see why they disagree about W01. |
| Hugging Face | The Hub hosts the merged checkpoint, adapter, training file and three evaluation splits. |
| Mistral | I ran three 60-case pilots across two hosted models to compare how they handled the task. |

### Coding tools

I set up the repository in Google Antigravity with Gemini 4 Neon (High) and used it for additional
code checks. In Devin's Fusion mode, Claude Fable 5.2 High coordinated the work and SWE-2.1 Medium
handled delegated coding tasks. I used Codex with GPT-6.3 Astra to verify the results and check the
submission. GPT-6 Astra and GPT-6 Luna also helped with the site and the review of the saved runs.
