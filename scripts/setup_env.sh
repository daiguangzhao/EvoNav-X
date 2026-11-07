#!/usr/bin/env bash
# Create the conda environment envs/evonavx (Python 3.8, habitat-sim 0.1.7), install the pinned packages, run the offline tests.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ENV_DIR="$PWD/envs/evonavx"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is needed: install Miniconda or Anaconda, then run this again." >&2
  exit 1
fi
if [ ! -x "$ENV_DIR/bin/python" ]; then
  conda create -y -q -p "$ENV_DIR" python=3.8 pip
fi
if ! "$ENV_DIR/bin/python" -c "import habitat_sim" 2>/dev/null; then
  # only the simulator itself: its Python dependencies come from requirements.txt, and conda's own GL libraries
  # would hide the system NVIDIA EGL driver
  conda install -y -q -p "$ENV_DIR" --no-deps -c aihabitat -c conda-forge \
    "habitat-sim=0.1.7=py3.8_headless_bullet_linux_856d4b08c1a2632626bf0d205bf46471a99502b7"
fi
# habitat-lab imports torch but does not compute with it: the CPU build is enough
"$ENV_DIR/bin/python" -m pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
"$ENV_DIR/bin/python" -m pip install -q -r requirements.txt
"$ENV_DIR/bin/python" -m pytest tests -q
echo "Environment ready: $ENV_DIR"
