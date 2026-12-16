#!/usr/bin/env bash
# Sets up a fresh box, run by job.sh as the job "setup": setup.sh <commit> [<Hugging Face model id>] [<GPUs>]
#   0. with <GPUs>: stops unless the box shows that many
#   1. rsync and git (the capture needs rsync on the box)
#   2. the repository at <commit>, cloned from the bundle the Mac sent to /workspace/stage/repo.bundle
#   3. /workspace/venv (it sees the image's CUDA torch) with requirements.txt
#      with several <GPUs>: stops unless copies between them arrive unchanged
#   4. the model's weights into HF_HOME=/workspace/hf, on the large disk
# Each finished step appends a line to the progress file, so the guard sees setup progress.
set -euo pipefail
commit=$1; model=${2:-}; gpus=${3:-}
step() { printf '%s\t0\t0\n' "$(date +%s)" >> "$STAKES_PROGRESS_FILE"; echo "== done: $1"; }
if [ -n "$gpus" ]; then
  found=$(nvidia-smi -L | wc -l)
  [ "$found" -ge "$gpus" ] || { echo "the box shows $found GPUs, not $gpus"; exit 1; }
fi
if ! command -v rsync > /dev/null || ! command -v git > /dev/null; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync git
fi
step tools
if [ -d /workspace/stakes/.git ]; then
  git -C /workspace/stakes fetch -q /workspace/stage/repo.bundle "$commit"
else
  git clone -q /workspace/stage/repo.bundle /workspace/stakes
fi
# -f: a task set sent to the box before it was committed is untracked there and would stop the checkout
git -C /workspace/stakes checkout -q -f --detach "$commit"
step "clone $commit"
[ -x /workspace/venv/bin/python ] || python3 -m venv --system-site-packages /workspace/venv
/workspace/venv/bin/python -m pip install -q -r /workspace/stakes/requirements.txt
step venv
if [ "${gpus:-1}" -gt 1 ]; then
  /workspace/venv/bin/python /workspace/stakes/scripts/box/remote/gpu_copies.py || { echo "the box corrupts copies between its GPUs"; exit 1; }
  step "gpu copies"
fi
if [ -n "$model" ]; then
  /workspace/venv/bin/python -c \
    'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$model"
  step "weights $model"
fi
