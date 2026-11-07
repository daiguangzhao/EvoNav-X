#!/usr/bin/env bash
# Check the installation: replays one recorded episode, needs no API key and no payment.
#   bash scripts/verify_install.sh [--gpu 0]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ ! -x envs/evonavx/bin/python ]; then
  echo "No environment yet. Run: bash scripts/setup_env.sh" >&2
  exit 1
fi
exec envs/evonavx/bin/python scripts/verify_install.py "$@"
