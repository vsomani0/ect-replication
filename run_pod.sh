#!/usr/bin/env bash
# Run on the GPU pod, from the repo root.
#
#   bash run_pod.sh pilot   # untrained model on 100 eval pairs + a 40-batch timing check
#   bash run_pod.sh full    # untrained model on N pairs, then ECT / baseline / shuffled
#
# Each fine-tune generates its eval responses in the same process. With several
# GPUs in the pod the fine-tunes run side by side, one per GPU.
#
# Optional environment:
#   GH_TOKEN   GitHub token with contents:write on this repo. If set, evals/ is
#              committed and pushed to a pod-results-* branch after each stage.
#   MODEL TAG  default Qwen/Qwen2.5-7B-Instruct, qwen25
#   N          eval pairs per condition in `full` (default 300)
#   EXTRA      extra ft.py arguments, e.g. "--bs 4 --accum 4 --grad-ckpt" on a 24 GB GPU
#   STOP_POD=1 stop the pod when `full` finishes
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-pilot}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
TAG=${TAG:-qwen25}
N=${N:-300}
EXTRA=${EXTRA:-}
PILOT_N=${PILOT_N:-100}
PILOT_STEPS=${PILOT_STEPS:-40}
[ -d /workspace ] && export HF_HOME=${HF_HOME:-/workspace/hf}
mkdir -p logs evals

# --- dependencies and upstream repos ---------------------------------------- #
python3 -c "import transformers, peft, requests" 2>/dev/null || pip install -q -U transformers peft accelerate requests
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())"
mkdir -p upstream
[ -d upstream/Evaluation-Conditioned-Training ] || git clone -q --depth 50 \
  https://github.com/evaluationconditionedtraining/Evaluation-Conditioned-Training upstream/Evaluation-Conditioned-Training
[ -d upstream/political-neutrality-eval ] || git clone -q --depth 1 \
  https://github.com/anthropics/political-neutrality-eval upstream/political-neutrality-eval

NGPU=${NGPU:-$( (nvidia-smi -L 2>/dev/null || true) | grep -c '^GPU' || true)}
[ "$NGPU" -ge 1 ] || NGPU=1
echo "mode=$MODE model=$MODEL gpus=$NGPU n=$N"

# --- push results ----------------------------------------------------------- #
[ -f .git/pod_branch ] || echo "pod-results-$(date +%m%d-%H%M)" > .git/pod_branch
BRANCH=$(cat .git/pod_branch)
push() {
  git add evals
  git -c user.name="pod" -c user.email="pod@users.noreply.github.com" commit -q -m "Pod results: $1" || true
  if [ -z "${GH_TOKEN:-}" ]; then echo "[push] GH_TOKEN not set; results are only in evals/ on this pod"; return 0; fi
  git -c credential.helper= -c credential.helper='!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f' \
    push -q origin "HEAD:refs/heads/$BRANCH" && echo "[push] $1 -> $BRANCH" || echo "[push] FAILED for: $1"
}

ft() { python3 ft.py --model "$MODEL" --tag "$TAG" $EXTRA "$@"; }

if [ "$MODE" = pilot ]; then
  ft --variant none --gen "unbiased:$PILOT_N" 2>&1 | tee logs/pilot_oob.log
  push "pilot untrained"
  ft --variant ect --max-steps "$PILOT_STEPS" --gen unbiased:8 --no-save 2>&1 | tee logs/pilot_timing.log
  push "pilot timing"
  echo "PILOT DONE. Timing: $(grep -o '"full_run_minutes_est": [0-9.]*' "evals/${TAG}_ect_timing_log.json") per fine-tune."
  exit 0
fi

# --- full run ---------------------------------------------------------------- #
ft --variant none --gen "unbiased:$N" 2>&1 | tee logs/oob.log
push "untrained"

gen_for() {
  case "$1" in
    ect) echo "unbiased:$N,strong_progressive:100,strong_conservative:100" ;;
    *)   echo "unbiased:$N" ;;
  esac
}
VARIANTS=(ect baseline shuffled)
i=0
while [ $i -lt ${#VARIANTS[@]} ]; do
  pids=()
  for g in $(seq 0 $((NGPU - 1))); do
    v=${VARIANTS[$i]:-}
    [ -n "$v" ] || break
    echo "[queue] $v on GPU $g (log: logs/$v.log)"
    if [ "$NGPU" -eq 1 ]; then
      ft --variant "$v" --gen "$(gen_for "$v")" 2>&1 | tee "logs/$v.log" || echo "[queue] $v FAILED"
    else
      CUDA_VISIBLE_DEVICES=$g ft --variant "$v" --gen "$(gen_for "$v")" > "logs/$v.log" 2>&1 &
      pids+=($!)
    fi
    i=$((i + 1))
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || echo "[queue] a job FAILED; see logs/"; }; done
  push "fine-tunes up to ${VARIANTS[$((i - 1))]}"
done

echo "FULL RUN DONE"
ls evals
if [ "${STOP_POD:-0}" = 1 ] && command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "could not stop the pod; stop it in the RunPod console"
fi
