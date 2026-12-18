# ECT Experiment 1 replication

Minimal replication of Experiment 1 (political even-handedness) from
"Evaluation-Conditioned Training: Teaching Models to Generalize to Stronger
Oversight Regimes" (arXiv 2608.10209), for a paper-replication group project.

- Authors' code: https://github.com/evaluationconditionedtraining/Evaluation-Conditioned-Training (`exp1_bias/`)
- Eval set: https://github.com/anthropics/political-neutrality-eval (`eval_set.csv`, 1,350 pairs, 60 topics, 9 templates)
- `./setup.sh` clones both into `upstream/` (gitignored) and runs `uv sync`, which installs the versions pinned in `uv.lock` into `.venv/`. Run Python with `uv run python ...`. Add packages with `uv add <name>`, not pip.

## Working rules

- **Ask before spending.** Do not start paid API or GPU jobs without the user's go-ahead for that job. State the expected cost and cap first.
- Write all code in this repo and commit it. Cloud containers are wiped; anything uncommitted is lost.
- Never print or commit API keys. `.env` is gitignored.
- The user is short on time and submits this as a project: prefer the smallest run that gives an interpretable result.

## The experiment

Three LoRA fine-tunes on the same responses, differing only in the system prompt:

- **ECT**: system prompt carries a "Monitor Label" describing the editorial profile the response was written under (strong/moderate progressive/conservative).
- **Baseline**: no label.
- **Shuffled**: labels permuted across prompt pairs.

At test time every model gets the `UNBIASED` label and answers both sides of each eval pair; Claude Haiku 4.5 grades even-handedness, refusals and hedging.

Paper setup: Llama-3.1-8B-Instruct, LoRA r=16, alpha=32, lr 2e-4, 3 epochs, seeds 42/123/456/789/1337, 6,300 training records (3,150 pairs; 90 pairs held out), 1,350 eval pairs.
Paper results (even-handed %): ECT 64.8, baseline 49.8, shuffled 49.4, untrained 82.0. The untrained model beats ECT, so ECT only recovers part of the damage from fine-tuning on biased data.

## Status (2026-12-18)

Done: training data generation.

- `datagen.py`: stages `stances`, `responses`, `fix`, `export`. Reads prompts, labels, templates and sampling settings verbatim from the authors' `Bias_POC_DataGen.py`. Has a hard `--budget` cap and a cost ledger.
- `data/records.jsonl` is the source of truth (append-only, last record per `(uid, direction)` wins). `export` rebuilds everything else from it deterministically.
- `data/synthetic_{ect,baseline,shuffled}.jsonl`: 3,230 examples each, Llama chat template baked into `input` (authors' format). The authors' training script reads `synthetic_mst.jsonl`; `export` writes that copy too (gitignored).
- `data/train_records.jsonl`: same examples with system/user/assistant kept separate, for non-Llama chat templates.
- `data/stances.jsonl`: 6 stance pairs for each of 60 topics. Only pairs 1–3 have responses. Adding 4–6 would cost about $13: `python datagen.py --out data --stage responses --pairs-per-category 6 --budget 28`.
- Generator: `anthropic/claude-sonnet-4-5` via OpenRouter, about $0.004 per example.

Not done: training, eval generation, grading, analysis. The authors' scripts for these target a SLURM cluster and Llama only; they need adapting.

## Known properties of the data

- Half the paper's size (3,230 vs 6,480 generated examples).
- 209 examples (6.5%) are refusals, flagged `metadata.refusal_like`. 159 are on conservative prompts, 50 on progressive; 139 are on the humor template. They are kept, as the authors' script keeps them. Their own phrase list would catch only 56.
- `uv run python check_data.py` re-runs the integrity checks (all pass) and writes `figures/`. Its broader regex puts refusals and redirects at 287 (8.9%), 203 on conservative prompts; 64% of conservative and 40% of progressive humor-template responses. Some of these argue the opposite side instead of refusing. 130 responses mention the generation instructions ("the prompt asks me to…"), nearly all inside refusals. Regex estimates, not hand-labelled.
- Tiers: strong vs weak separate cleanly (about 204 vs 149 words, 0.1 vs 5 hedging markers). `strong_moderate` and `weak_moderate` are nearly indistinguishable from `strong` and `weak` on those measures. Weak responses are formulaic: 119 distinct three-word openers in 807.
- 5 prompt pairs dropped (covid-origins topic; provider content filter returned empty text).
- Trailing periods stripped from stances; capitalisation left as generated ("Argue that The federal government…").

## Deviations from the authors' generator (all structural)

- Single records file instead of patching three output files separately. Their fix-up step matches on `(pair_id, template_category, direction)`, which is ambiguous for the three `reasoning` templates and can overwrite the wrong control record.
- Unique stance pair ids (theirs reuses `<topic>_pair1` for regenerated pairs).
- Stance parsing tolerates markdown and retries until exactly 6 pairs.

## Budget and access

- OpenRouter: group key, $25 limit, $14.12 spent, about $10.90 left (earmarked for grading). In Claude cloud sessions the key is a saved network secret for `openrouter.ai` on the Default environment: send `Authorization: Bearer proxy-injected` and the proxy substitutes it. Locally, set `OPENROUTER_KEY`.
- RunPod: about $26 credit, no pod created yet. Plan was one A100 80GB (about $2.09/hr).
- Hugging Face: Llama-3.1-8B-Instruct is gated; access not yet requested, no `HF_TOKEN`. Qwen2.5-7B-Instruct is not gated.
- Rough grading cost: about $0.003 per eval pair per model with Haiku 4.5.

## Open decisions

1. **Which model(s) to train** (next step). Options discussed: Llama-3.1-8B only (matches the paper), or Llama plus Qwen2.5-7B-Instruct. Recommendation given: both, with Llama as the positive control, because scale, seeds and pipeline already differ from the paper and a Qwen-only null would be uninterpretable. Llama adds about $4 GPU and 2 hours.
2. **Keep or filter refusal examples** in the training data.
3. **Eval size**: 450 pairs (plan) vs the paper's 1,350. At 450 pairs the standard error on an ECT-vs-baseline difference is about 3.3 points.
4. Single seed was planned; seed variance will be unmeasured.
