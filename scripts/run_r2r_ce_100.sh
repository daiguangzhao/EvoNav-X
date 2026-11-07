#!/usr/bin/env bash
# One command: EvoNav-X on R2R-CE-100 through the OpenAI API. Bills your account.
#   bash scripts/run_r2r_ce_100.sh --model gpt-6.1-sol|gpt-6-astra [--gpu 0] [--workers 8] [--run 1] [--yes]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ ! -x envs/evonavx/bin/python ]; then
  echo "No environment yet. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi
exec envs/evonavx/bin/python scripts/evaluate.py "$@"
