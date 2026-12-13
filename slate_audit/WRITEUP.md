# Slate Audit: teaching gpt-oss-20b to audit how a policy gets read

White Circle Halo Competition, track `ft-gpt-oss`. Team lead: @VJDiPaola

## What I did and why

A board writes a policy with a term it never defines: "The museum acquires only works by regional artists."
The curators read "regional" as born here. Development reads it as represented by a local gallery. The registrar
reads it as living here now. Each team clears different works, the review rule combines their answers, the
purchase fund runs out partway down the slate, and the board's purpose is missed while every team followed the
policy as written.

Auditing that takes four things: work out each team's reading from its past decisions, replay the review on the
current candidates, see what gets selected once capacity runs out and which board commitments break, then find the
smallest amendment that fixes it.

Base gpt-oss-20b scores 0.609 on this task and runs out of a 16,384-token budget on 230 of 900 replies. After one
epoch of supervised fine-tuning with Halo on 9,600 synthetic museum scenarios it scores 0.905 with no reply cut
off, in about a quarter of the tokens. The gain holds on a policy term and on two domains (procurement and
grants) that training never saw.

## The task

Each scenario is one prompt of about 8,500 characters:

- a policy clause with one or two undefined terms, and the board's purpose with a target it expects to be met;
- three readings staff use for each term;
- two to four reviewing teams, each with its own past decisions (cleared or declined, with the record's fields);
- a review rule: all teams, any team, or at least two;
- a slate of 10 to 14 candidates, taken in order against capacity limits such as a purchase fund;
- board commitments that the outcome can break;
- amendment options: a binding reading per term, with or without a safeguard.

The answer is one JSON object: each team's readings, the candidates each team clears, the candidates that serve
the purpose, the candidates selected, whether the board's expectation is met, which commitments break, and an
amendment that works (or `null` if none of the options does).

A seeded generator writes every scenario and a resolver computes its answer, so the ground truth is exact and no
model wrote any data or label. The score is in [0, 1]: readings 0.15, clearances 0.15, purpose 0.10, selection
0.20, outcome 0.15, amendment 0.25. Candidate sets are scored chance-corrected, so answering "everything" or
"nothing" earns 0 on those parts. Three constant answers score 0.12 to 0.13 on the test scenarios.

Two earlier versions of the benchmark were thrown out. The first was a simulator with hand-set coefficients: over
2,000 random setups, about 80% ended with exactly three breaches and the same breach types showed up in 88% to
96% of runs, so a constant answer scored well. The second was
an easier version of the current task, on which hosted gpt-oss-20b already scored 0.86 on 60 scenarios. Policies
with two undefined terms, capacity in slate order and board commitments brought that to 0.49.

| Split | What it holds | In training? |
|---|---|---|
| `test_id` | museum acquisitions, the 14 terms training uses, institution names it never sees | terms yes, scenarios no |
| `test_term` | museum acquisitions whose policy uses "verified provenance" | no |
| `test_ood` | procurement and grants | no |

Each split has 100 scenarios from its own seed range. The dataset builder refuses to write a training set that
shares a scenario or a prompt with the evaluation.

## Method

Every training row is a prompt, a worked derivation in gpt-oss's analysis channel, and the answer in the final
channel. Code writes the derivation from the resolver's output, using only labels the prompt shows, and each row
is checked to score 1.0 before it is written. Four training runs, each fixing what the last one showed:

1. **First run** (4,800 rows, a short derivation of about 800 tokens): 0.77 on 72 dev scenarios. Replies went
   wrong where the derivation skipped its working.
2. **Show the working.** Each reading becomes a check on a field, every past decision and candidate is run
   through every check with the value it read, and each amendment is walked through capacity and commitments.
   0.82 on the same 72.
3. **More terms.** Training went from 4 museum terms (12 reading sentences) to 14 (42). On 180 dev scenarios the
   score moved from 0.797 to 0.820, and on the test set this model scored 0.828. It was cut off on 58 of 900
   replies: when an earlier step went wrong and no amendment passed its checks, it listed options until the
   token cap, because training had never shown a search that fails.
4. **Give the search an ending.** The amendment search is numbered, and 960 of the 9,600 training scenarios are
   dead ends where no option works and the answer is `null`. 0.902 against 0.820 on the same 180 dev scenarios,
   and no reply cut off. This is the submitted model.

Training is Halo's SFT on `unsloth/gpt-oss-20b-BF16` at expert parallelism 8 on one node of 8 B200s: LoRA rank
64 on the attention and expert projections, merged into the weights on save, learning rate 1e-4, rows packed up
to 12,288 tokens, completion-only loss over the analysis and final channels together, attention sinks kept live
and frozen. One epoch is 257 steps and took 497 seconds.

Model choices were made on dev scenarios drawn from other offsets of the test seed ranges, never on the 300
reported ones, with one exception stated under Limits.

## Results

Mean of three sampling seeds on the same 300 scenarios, temperature 0.2, top-p 0.95, 16,384-token cap, both
models served by vLLM on one B200. A reply cut off at the cap scores 0.

| Split | Base | Fine-tuned | Gain (95% interval) |
|---|---|---|---|
| Museum, seen terms | 0.648 | 0.987 | 0.339 (0.28 to 0.39) |
| Museum, held-out term | 0.547 | 0.857 | 0.311 (0.25 to 0.37) |
| Procurement and grants | 0.631 | 0.871 | 0.239 (0.18 to 0.30) |
| Mean of the three | 0.609 | 0.905 | 0.296 (0.26 to 0.33) |

| | Base | Fine-tuned |
|---|---|---|
| Replies cut off at the cap | 230 of 900 | 0 of 900 |
| Perfect answers | 269 of 900 | 584 of 900 |
| Mean reply length | 10,045 tokens | 2,657 tokens |

On 300 fresh scenarios from another offset of the same seed ranges, one run per model: base 0.619, fine-tuned
0.889, a gain of 0.270 (0.22 to 0.32), with 72 base replies cut off and none of the fine-tuned model's.

By part, averaged over the three splits (base, then fine-tuned): readings 0.666 and 0.927, clearances 0.665 and
0.945, purpose 0.688 and 0.984, selection 0.621 and 0.921, outcome 0.501 and 0.858, amendment 0.564 and 0.852.

Where it still fails:

- **The held-out term.** On "verified provenance" the model gets at least one team's reading wrong in 119 of
  300 replies, against 5 of 300 on seen terms and 18 of 300 on procurement and grants.
- **Giving up on the amendment.** On 88 of 900 test replies (6 seen-term, 19 held-out-term, 63 procurement and
  grants) it answers that no amendment works, though every test scenario has one. In 51 of them an earlier part
  of the answer is already wrong. In the other 37 everything before the amendment is right and the search stops
  short. The dead-end training removed the cut-offs and left this as the main remaining error.

## How to reproduce

Everything runs from the root of the fork, in Halo's image.

```bash
# score a model on the 300 test scenarios (Halo's loader, every visible GPU)
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0
python -m slate_audit.evaluate --model unsloth/gpt-oss-20b-BF16 --seed 0

# the same through a vLLM server on one GPU, in Halo's vLLM image: how the table was measured
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0 \
  --serve --raw_harmony --max_workers 96 --timeout 3600

# fresh scenarios: any other offset of the seed ranges
python -m slate_audit.evaluate --model VDiPaola/gpt-oss-20b-slate-audit --seed 0 --offset 5000

# rebuild the training rows, then train (8 GPUs)
python -m slate_audit.dataset --mode sft --train_count 9600 --output_dir /tmp/slate_audit_data
torchrun --nproc_per_node=8 scripts/training/sft.py slate_audit/configs/gptoss_20b_sft.yaml --test_size=0.02
```

The run that produced the model was launched on Modal with
`python -m modal run slate_audit/modal_app.py::train_sft --run-name gptoss-20b-sft-v4 --train-count 9600 --num-train-epochs 1`,
which writes the rows and calls the same `torchrun` line. Logs and per-reply results of every run are under
`runs/` in the fork.

## Third-party materials

- Model: [unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16), revision `5a6fe4c0`
  (OpenAI's gpt-oss-20b in BF16, Apache 2.0).
- Training framework: [Halo](https://github.com/whitecircle/halo), `competition` branch at `85b2d556`, image
  `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Serving for evaluation: Halo's vLLM image
  `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`.
- Datasets: none. All training and evaluation data comes from the generator in `slate_audit/`.
- Pilots only, not part of any reported result: `openai/gpt-oss-20b` through OpenRouter, and
  `mistral-small-2603` and `ministral-14b-2512` through Mistral's API, to check the task's difficulty before
  spending GPU time.

Published: [model](https://huggingface.co/VDiPaola/gpt-oss-20b-slate-audit),
[training data](https://huggingface.co/datasets/VDiPaola/slate-audit-sft),
[evaluation data](https://huggingface.co/datasets/VDiPaola/slate-audit-eval),
[code](https://github.com/VJDiPaola/halo/tree/work/slate_audit).

## Platforms used

| Platform | What it was used for |
|---|---|
| Modal | All GPU work, $115.73 in total by Modal's billing report. Training gpt-oss-20b with Halo's Blackwell image on 8 B200s: four full runs (the last took 497 seconds of training), one interrupted run and the smoke tests. Every evaluation on one B200: Halo's vLLM image for the reported numbers, Halo's loader for the dev checks and the parity check. |
| HuggingFace | Hosts the model and both datasets. |
| OpenRouter | Six pilot runs of 60 scenarios each on hosted `openai/gpt-oss-20b`, which set the task's difficulty before any GPU time was spent. |
| Lovable | Hosts this page. |

## Limits

- The scenarios are synthetic and rule-based. The model has not been tested on real policy documents.
- Transfer was measured on one held-out museum term and two other domains.
- The fourth run's change, the dead-end scenarios, was chosen after reading the third model's cut-off replies
  on the test scenarios. The choice between the third and fourth models was then made on 180 separate dev
  scenarios. The fresh-scenario check above was run once, after every choice was made.
- The reported numbers come from the vLLM path. On 72 dev scenarios the third model scored 0.827 with Halo's
  loader and 0.807 through vLLM, a difference of 0.020 (95% interval -0.013 to 0.055), with different random
  draws on the two paths. The submitted model was not compared this way.
- The base model loses much of its score to the token cap. On 60 pilot scenarios through a hosted endpoint, a
  48,000-token cap moved it from 0.49 to 0.57.
- It is a research artifact and no substitute for legal or governance review.
