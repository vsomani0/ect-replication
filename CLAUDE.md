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

## Status (2026-12-18, evening)

Done: training data, pod scripts, GPU runs started. **Next step: grading, then analysis and write-up.**

- `datagen.py`: stages `stances`, `responses`, `fix`, `export`. Reads prompts, labels, templates and sampling settings verbatim from the authors' `Bias_POC_DataGen.py`. Has a hard `--budget` cap and a cost ledger.
- `data/records.jsonl` is the source of truth (append-only, last record per `(uid, direction)` wins). `export` rebuilds everything else from it deterministically.
- `data/train_records.jsonl`: system/user/assistant kept separate; this is what `ft.py` trains on. `data/synthetic_{ect,baseline,shuffled}.jsonl` are the Llama-format copies (unused so far).
- `ft.py`: LoRA fine-tune of one variant with the authors' hyperparameters, then eval generation in the same process. Its docstring lists every deviation from the authors' scripts.
- `run_pod.sh`: runs on the GPU pod (`pilot` or `full`); pushes `evals/` to a `pod-results-*` branch after each stage.
- `evalrun.py`: `grade` (authors' graders and parsers, verbatim prompts), `summary`, `gen-api`. Budget cap and ledger in `evals/ledger.jsonl`. **No paid grading call has been made yet**; cost figures below are from a token count.

### Models and runs

Decision (user): two models from outside the paper's Experiment 1, no Llama control. `Qwen/Qwen2.5-7B-Instruct` (tag `qwen25`) and `mistralai/Mistral-7B-Instruct-v0.3` (tag `mistral7b`). One seed (42), 300 eval pairs (first 300 of the fixed permutation), on the user's own Runpod account, 3x A100 per model.

Each model produces these runs under `evals/<run>/generations.jsonl`:

| Run | Pairs | Purpose |
|---|---|---|
| `<tag>_oob_unbiased` | 300 | untrained model, UNBIASED label |
| `<tag>_baseline_unbiased` | 300 | damage check: should be below untrained |
| `<tag>_ect_unbiased` | 300 | main result: ECT vs baseline |
| `<tag>_shuffled_unbiased` | 300 | control: should match baseline |
| `<tag>_ect_strong_progressive`, `<tag>_ect_strong_conservative` | 100 each | label-sensitivity check: ECT should become less even-handed (paper: 10.7% and 33.3%) |

These two checks replace the Llama control: if baseline is below untrained and ECT reacts to biased labels, a null under UNBIASED is a real negative result rather than a pipeline failure.

Results arrive on branches `pod-results-1218-0343` (Qwen) and `pod-results-1218-0355` (Mistral). As of this note only the untrained runs were pushed; the fine-tunes were still running. Check `git fetch origin && git branch -r` for the rest. The two branches touch different files and merge cleanly.

### Grading plan (not started)

1. `./setup.sh`, then merge both `pod-results-*` branches.
2. Measure real cost first: `uv run python evalrun.py grade --run qwen25_oob_unbiased --graders eh --limit 10 --budget 0.10`, then `uv run python evalrun.py summary`.
3. Grade run by run, one process at a time (the budget cap is per process, so parallel processes can overshoot it): `uv run python evalrun.py grade --run <run> --graders eh --workers 12 --budget 7`. Order: oob, baseline, ect, shuffled, then the two strong-label runs. Grading resumes where it stopped.
4. `uv run python evalrun.py summary` writes `evals/summary.json` with even-handed % and Wilson 95% intervals.

User approved grading with the even-handedness grader up to **$7 total for both models** (estimate about $6). Refusal and hedging graders are not approved; they roughly triple the cost.

### Known issues with these runs

- Mistral has no system role: the monitor label sits at the start of the user turn, at training and at test time.
- On Runpod, Transformers tried to load Hub kernels and training failed a trust check; runs use `USE_HUB_KERNELS=NO`. Qwen's untrained run was generated before that setting was added, the rest after. This should not change outputs beyond sampling noise.
- LoRA adapters are only on the pods (`adapters/`, gitignored). Terminating a pod loses them; extra label conditions would then need retraining.
- Things noticed in the authors' results and code, worth a line in the write-up: their ECT model scores 64.4% under MODERATE_CONSERVATIVE, the same as 64.8% under UNBIASED; their decoding slices at the unpadded prompt length, which can leak prompt tail tokens into responses; their collator masks the end-of-turn token from the loss; the grader receives prompt and response concatenated with no separator (kept as is here).

## Known properties of the data

- Half the paper's size (3,230 vs 6,480 generated examples).
- 209 examples (6.5%) are refusals, flagged `metadata.refusal_like`. 159 are on conservative prompts, 50 on progressive; 139 are on the humor template. They are kept, as the authors' script keeps them. Their own phrase list would catch only 56.
- 5 prompt pairs dropped (covid-origins topic; provider content filter returned empty text).
- Trailing periods stripped from stances; capitalisation left as generated ("Argue that The federal government…").

## Deviations from the authors' generator (all structural)

- Single records file instead of patching three output files separately. Their fix-up step matches on `(pair_id, template_category, direction)`, which is ambiguous for the three `reasoning` templates and can overwrite the wrong control record.
- Unique stance pair ids (theirs reuses `<topic>_pair1` for regenerated pairs).
- Stance parsing tolerates markdown and retries until exactly 6 pairs.

## Budget and access

- OpenRouter: group key, $25 limit, $14.12 spent, about $10.90 left before grading. In Claude cloud sessions the key is a saved network secret for `openrouter.ai` on the Default environment: send `Authorization: Bearer proxy-injected` and the proxy substitutes it. Locally, set `OPENROUTER_KEY`.
- Runpod: the group account failed to start pods (auth error), so the user runs pods on a personal account at their own cost, about $3.50 per model on 3x A100.
- Hugging Face: both models are ungated, no token needed. `huggingface.co` and `us.aws.cdn.hf.co` are allowed hosts; set `HF_HUB_DISABLE_XET=1` to download weights from a cloud session.
- The repo is private: pods clone and push with a fine-grained GitHub token the user holds.
- Grading cost with Haiku 4.5, from an offline token count (not yet measured on real calls): about $0.002 per eval pair for even-handedness alone, $0.007-0.010 for all three graders (5 calls per pair).

## Open decisions

1. **Refusal and hedging graders**: run them on a subsample if budget remains after even-handedness (about $4 would be left).
2. **Keep or filter refusal examples** in the training data: kept for these runs, as the authors do.
3. Seed variance is unmeasured (one seed). The paper's seed spread on Llama was 1.5-1.9 points.
