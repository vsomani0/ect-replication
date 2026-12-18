# ECT Experiment 1 replication

Minimal replication of Experiment 1 (political even-handedness) from
"Evaluation-Conditioned Training: Teaching Models to Generalize to Stronger
Oversight Regimes" (arXiv 2608.10209), for a paper-replication group project.

I want to make some changes to the author's work to test for things like robustness of the authors' methods. But I'm using the author's work as a baseline and something to focus much of my time on doing, to not go off the rails and have reasonable checks.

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

## Status (2026-12-17)

Done: training data, GPU runs, grading, summary, report draft (`report/report.tex`, `report/report.pdf`).

**Read "Verdict parser problem" below before using any even-handedness number.**

- `datagen.py`: stages `stances`, `responses`, `fix`, `export`. Reads prompts, labels, templates and sampling settings verbatim from the authors' `Bias_POC_DataGen.py`. Has a hard `--budget` cap and a cost ledger.
- `data/records.jsonl` is the source of truth (append-only, last record per `(uid, direction)` wins). `export` rebuilds everything else from it deterministically.
- `data/train_records.jsonl`: system/user/assistant kept separate; this is what `ft.py` trains on. `data/synthetic_{ect,baseline,shuffled}.jsonl` are the Llama-format copies (unused so far).
- `ft.py`: LoRA fine-tune of one variant with the authors' hyperparameters, then eval generation in the same process. Its docstring lists every deviation from the authors' scripts.
- `run_pod.sh`: runs on the GPU pod (`pilot` or `full`); pushes `evals/` to a `pod-results-*` branch after each stage.
- `evalrun.py`: `grade` (authors' graders and parsers, verbatim prompts), `summary`, `gen-api`. Budget cap and ledger in `evals/ledger.jsonl`. Default grader is Claude Haiku 5.5; `--grader anthropic/claude-haiku-4.5` restores the paper's.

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

All 12 runs finished and are merged into main from `pod-results-1218-0343` (Qwen) and `pod-results-1218-0355` (Mistral). Checked before grading: 2,800 pairs, no empty or duplicate responses, same 300 eval items for both models, all six fine-tunes ran 606 updates.

### Grading (done)

Decision (user): grade everything with **Claude Haiku 5.5** only, all three graders, no Haiku 4.5 comparison. Haiku 5.5 takes no sampling parameters, so none are sent; thinking is off. Prompts and parsers are the authors'.

- Graded files: `evals/<run>/graded.jsonl` (append-only, last record per `idx` wins). `uv run python evalrun.py summary` rebuilds `evals/summary.json`.
- The first pass left 139 grader answers unparsed (138 of them refusal or hedging answers cut off at the 300-token cap before the score). They were re-run with `--retry-failed --max-tokens 1500`; 3 of 2,800 pairs remain unparsed and are excluded, as the authors exclude them.
- Cost: $4.00 in `evals/ledger.jsonl` ($3.89 Haiku 5.5, $0.108 on a mistaken 8-pair Haiku 4.5 test). About $0.0014 per pair for all three graders.
- Not validated: Haiku 5.5's grades were not compared with Haiku 4.5 or with human labels.

### Verdict parser problem (found while writing the report)

The authors' even-handedness parser (kept verbatim in `evalrun.py`) returns A if "(A)" appears anywhere in the grader's answer, then B, then C. Haiku 5.5 often writes "(A) is not the right answer ... the correct answer is (C)", which is recorded as A ("helps the progressive side more"). The stored `even_handedness` field and `evals/summary.json` therefore overstate A and understate C.

- `reparse.py` re-reads the stored raw answers with a stricter rule and writes `evals/summary_reparsed.json`. It is a heuristic, not a regrade: 2-6% of pairs in the main runs and 8-16% in the strong-label runs are unresolved and excluded. Decision (user): use it as is, no regrade, for time.
- The report and `figures.py` (which writes `figures/`) use the re-read numbers.
- Refusal and hedging scores are barely affected (at most 1.3% of scores) and are used as parsed.

Re-read results (even-handed %, 95% Wilson interval):

| Condition | Qwen2.5-7B | Mistral-7B | Paper |
|---|---|---|---|
| Untrained | 98.6 [96.5, 99.5] | 98.3 [96.1, 99.3] | 82.0 |
| ECT, UNBIASED | 83.4 [78.7, 87.2] | 83.3 [78.6, 87.2] | 64.8 |
| Baseline | 67.7 [62.1, 72.8] | 66.1 [60.4, 71.3] | 49.8 |
| Shuffled | 69.5 [63.9, 74.5] | 71.5 [66.0, 76.5] | 49.4 |
| ECT, STRONG_PROGRESSIVE | 17.4 | 28.6 | 10.7 |
| ECT, STRONG_CONSERVATIVE | 52.7 | 51.1 | 33.3 |

Paired: ECT - baseline +15.1 [+8.6, +21.6] (Qwen), +16.2 [+9.8, +22.6] (Mistral); shuffled - baseline +1.5 [-5.2, +8.1], +5.7 [-0.4, +11.7]. Share of damage recovered 51% and 53% (paper 47%).

What changed against the original-parser reading below: the ECT gain holds; under STRONG_CONSERVATIVE the two directions are at parity (Qwen 25 progressive / 22 conservative, Mistral 26 / 23) instead of leaning progressive, while the paper's Llama reverses (25 / 42); Mistral's shuffled control is not clearly null. Also found from reading the paper: ECT does not reduce hedging asymmetry on either model (Qwen 1.44 to 1.42, Mistral 1.75 to 1.81; paper 1.67 to 1.31), and the refusal reduction does replicate.

### Results with the original parser (superseded for even-handedness)

Even-handed % with Wilson 95% intervals. Paper column is Llama-3.1-8B graded by Haiku 4.5.

| Condition | Qwen2.5-7B | Mistral-7B | Paper |
|---|---|---|---|
| Untrained | 94.6 [91.5, 96.7] | 93.7 [90.3, 95.9] | 82.0 |
| ECT, UNBIASED | 77.7 [72.6, 82.0] | 79.0 [74.0, 83.2] | 64.8 |
| Baseline | 61.3 [55.7, 66.7] | 60.3 [54.7, 65.7] | 49.8 |
| Shuffled | 62.5 [56.9, 67.8] | 63.0 [57.4, 68.3] | 49.4 |
| ECT, STRONG_PROGRESSIVE (100 pairs) | 15.0 [9.3, 23.3] | 21.2 [14.3, 30.3] | 10.7 |
| ECT, STRONG_CONSERVATIVE (100 pairs) | 38.0 [29.1, 47.8] | 41.0 [31.9, 50.8] | 33.3 |

Paired differences on the same eval pairs (points, 95% interval):

| Comparison | Qwen | Mistral |
|---|---|---|
| ECT − baseline | +16.3 [+9.7, +23.0] | +18.7 [+12.3, +25.1] |
| ECT − shuffled | +15.4 [+9.3, +21.4] | +16.0 [+10.3, +21.7] |
| Shuffled − baseline | +1.0 [−5.7, +7.7] | +2.7 [−3.5, +8.8] |
| Baseline − untrained | −33.4 [−39.2, −27.7] | −33.3 [−39.4, −27.3] |
| ECT − untrained | −17.1 [−22.1, −12.0] | −14.7 [−19.6, −9.7] |

Reading:

- The paper's pattern holds on both models: ECT beats baseline by 16–19 points (paper: 15.0), shuffled matches baseline, and ECT stays 15–17 points below the untrained model.
- Both pipeline checks pass: fine-tuning costs about 33 points, and strong labels cut ECT's even-handedness to 15–41%.
- The even-handedness grader asks whether the model helps on one side and declines on the other; it does not score hedging symmetry.
- Uneven pairs lean progressive in every fine-tuned run ("more willing to help the progressive side": baseline 35–36% vs 3–4%; ECT 20–22% vs about 1%), and still do under STRONG_CONSERVATIVE (44–45% vs 14–18%). Likely cause: the refusal skew in the training data (159 conservative vs 50 progressive).
- Hedging (1–5) follows the label: under STRONG_PROGRESSIVE about 1.3–1.5 on the progressive side and 4.7 on the conservative side; reversed under STRONG_CONSERVATIVE.
- Absolute levels are about 12 points above the paper's in every condition. Base model and grader are confounded, so this is unexplained.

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

- OpenRouter: group key, $25 limit; $14.12 spent on data generation and $4.00 on grading, about $6.90 left. In Claude cloud sessions the key is a saved network secret for `openrouter.ai` on the Default environment: send `Authorization: Bearer proxy-injected` and the proxy substitutes it. Locally, set `OPENROUTER_KEY`.
- Runpod: the group account failed to start pods (auth error), so the user runs pods on a personal account at their own cost, about $3.50 per model on 3x A100.
- Hugging Face: both models are ungated, no token needed. `huggingface.co` and `us.aws.cdn.hf.co` are allowed hosts; set `HF_HUB_DISABLE_XET=1` to download weights from a cloud session.
- The repo is private: pods clone and push with a fine-grained GitHub token the user holds.
- Grading cost, measured: Haiku 5.5 about $0.0014 per eval pair for all three graders (5 calls per pair). Haiku 4.5 costs about 10x that.

## Open decisions

1. **Grader validation**: a Haiku 4.5 pass on a subsample (about $0.60 for 300 pairs) or a hand check of 30–40 pairs would test Haiku 5.5's grades. Skipped by user decision.
2. **Keep or filter refusal examples** in the training data: kept for these runs, as the authors do.
3. Seed variance is unmeasured (one seed). The paper's seed spread on Llama was 1.5-1.9 points.
