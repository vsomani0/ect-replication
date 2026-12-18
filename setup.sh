#!/usr/bin/env bash
# Clone the two upstream repos datagen.py reads from, and install dependencies.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p upstream
[ -d upstream/Evaluation-Conditioned-Training ] || git clone --depth 50 \
  https://github.com/evaluationconditionedtraining/Evaluation-Conditioned-Training upstream/Evaluation-Conditioned-Training
[ -d upstream/political-neutrality-eval ] || git clone --depth 1 \
  https://github.com/anthropics/political-neutrality-eval upstream/political-neutrality-eval
pip install -q requests pandas numpy scikit-learn
