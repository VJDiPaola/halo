# Slate Audit

White Circle Halo Competition · `ft-gpt-oss` · Team lead: @VJDiPaola

## Who counts as an emerging artist?

A museum agrees to acquire only low-maintenance work by emerging artists. The registrar approves a gift
that needs 20 hours of care a year. Its artist has been exhibiting for 12 years. How did that pass review?

The work can sit in ordinary storage, and the artist has never had a solo museum show. Those are the
registrar's two tests. The board wanted to limit annual care hours and support artists in their first
decade. Nobody defined the terms in the policy.

The gift is W01, a work on paper in the [first synthetic museum case](https://huggingface.co/datasets/VDiPaola/slate-audit-eval/viewer/default/test_id?row=0).
Approval from one team is enough. The museum takes four works. Three serve the board's purpose.
The fine-tuned model identified the exception, reconstructed all three teams' rules and found a working
amendment. On the same case at sampling seed 0, the base model reached the token cap without an answer.

I built Slate Audit to test whether a model could trace a decision like this from the evidence. A board
could use that trace to see who would qualify under a proposed clarification before adopting it.
So far I have tested the idea only on synthetic records.

## Results

I fine-tuned gpt-oss-20b with Halo on museum decisions. Its mean score rose from **0.6088 to 0.9050**
on 300 cases. It also improved on procurement and grants, two domains absent from training.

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

After all model choices, I ran both models on 300 fresh cases at offset 3000 and seed 0. Scores rose
from **0.6188 to 0.8893**, a gain of 0.270 (95% interval 0.221 to 0.321). This was one run per model.

### How much did finishing the answer matter?

| Measured across 900 replies per model | Base | Fine-tuned |
|---|---:|---:|
| Mean completion tokens | 10,045 | 2,657 |
| Replies cut off | 230 | 0 |
| Perfect answers | 269 | 584 |

The fine-tune used **73.5% fewer completion tokens** on average. A reply without a scorable answer earns
zero. All 230 base replies that hit the cap scored zero, and the fine-tune averaged 0.8896 on those
same case and seed pairs. They account for about 0.227 of the 0.296 overall gain.

On the other 670 pairs, both models finished. Scores rose from 0.8178 to 0.9103. That comparison selects
cases by the base model's behavior, so it cannot tell us how either model would perform with a larger budget.
The full result above includes every reply.

## What the audit measures

Each case gives two to four teams a policy with one or two undefined terms. Past approvals and refusals
reveal which of three definitions each team uses for each term. The model must replay the review on
10 to 14 candidates in order. An approval can still fall through when the next item exceeds the remaining
budget or another capacity limit.

The model returns one JSON object. A deterministic resolver checks the teams' definitions, whom they
approve, which candidates meet the board's purpose, who gets selected, which commitments break and
whether an amendment fixes the outcome. These six parts respectively contribute 15%, 15%, 10%, 20%,
15% and 25% of the score. For a candidate set containing both qualifying and nonqualifying items,
naming everyone or no one earns zero. A working amendment gets half credit if it adds an unnecessary
safeguard.

I chose three splits to separate new records from new language and a change of domain. The first uses
the same 14 museum terms under new institution names. The second introduces "verified provenance."
The third has 50 procurement and 50 grant cases. The published training and evaluation files share
no scenario ID or exact prompt. They share a prompt template. I have not independently ruled out near
duplicates.

## What changed during training

Code wrote each prompt, computed the answer and produced a worked derivation. The builder checks that
each reference answer earns full credit. The final dataset contains 9,600 museum cases. Halo held
out 192 for monitoring loss and trained on **9,408**.

The first run scored 0.77 on 72 development cases. Showing every field comparison and tracing how each
amendment affected capacity raised that to 0.82. I then expanded the museum vocabulary from four terms
to 14. The third model scored 0.8278 on the main evaluation, but 58 of its 900 replies ran out of tokens.

Reading those test replies influenced the fourth run. When the model made a mistake and could find
no working amendment, it sometimes kept listing options. Every training case up to that point had
a solution. I numbered the search steps and gave it 960 cases out of 9,600 where the correct response
was to stop and return `null`.

I chose between the last two models on 180 separate development cases. Their scores were 0.8202 and
0.9017. The fourth model did slightly worse on familiar museum terms there, but improved on the other
two splits. Because the earlier test replies informed the change, the fresh run is the independent
check on that choice.

### Where it still fails

On the unseen museum term, the model misread at least one team in 119 of 300 replies. It did so in
5 of 300 on familiar museum terms and 18 of 300 on procurement and grants.

Every main test case has a working amendment. The model returned `null` in 88 of 900 replies anyway.
The test therefore measures how often it gives up too soon. It cannot establish whether the model
recognizes a genuinely unsolvable case. I have no results on real policy files or on broader instruction
following, general knowledge, math or tool use.

## How to reproduce

Start at the root of the [work branch](https://github.com/VJDiPaola/halo/tree/work). Both commands use
the submitted package. To compare models, change the weights loaded by the evaluator.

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

The checked-in recipe points to the published dataset. This command follows the training job by
regenerating the data and pointing a temporary recipe at the local file. Allow room under `/tmp`
for the data and merged checkpoint.

```bash
bash -ec 'd=$(mktemp -d /tmp/slate-audit.XXXXXXXX) &&
  python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir "$d" &&
  sed "s|^dataset:.*|dataset: $d/sft/train.jsonl|" slate_audit/configs/gptoss_20b_sft.yaml > "$d/train.yaml" &&
  exec torchrun --nproc_per_node=8 scripts/training/sft.py "$d/train.yaml" \
  --test_size=0.02 --output_dir="$d/checkpoints" --report_to=none'
```

I launched the original [Modal job](https://github.com/VJDiPaola/halo/blob/work/slate_audit/modal_app.py)
with the command below. It requires a configured Modal account and the `huggingface-secret` used by the launcher.
The function took 15 minutes 43 seconds including data generation.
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

| Platform | Use |
|---|---|
| Modal | Four full training runs, one interrupted run and smoke tests on eight B200s. Each GPU evaluation used one B200. The project billing report showed $115.73 on December 13. |
| Hugging Face | Hosts the merged checkpoint, adapter, training file and three evaluation splits. |
| OpenRouter | Six pilot runs of 60 cases each to check the difficulty of the task. |
| Mistral | Pilot comparisons with two hosted models. |
| Lovable | Publication platform for this writeup. |
