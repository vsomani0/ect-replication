#!/usr/bin/env bash
# Clone the two upstream repos datagen.py reads from, and install the pinned
# dependencies into .venv with uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "uv not found. Install it first: brew install uv"; exit 1; }
mkdir -p upstream
[ -d upstream/Evaluation-Conditioned-Training ] || git clone --depth 50 \
  https://github.com/evaluationconditionedtraining/Evaluation-Conditioned-Training upstream/Evaluation-Conditioned-Training
[ -d upstream/political-neutrality-eval ] || git clone --depth 1 \
  https://github.com/anthropics/political-neutrality-eval upstream/political-neutrality-eval
uv sync
echo "Done. Run scripts with: uv run python datagen.py ..."
