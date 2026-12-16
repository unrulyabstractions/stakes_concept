#!/usr/bin/env bash
# Runs one job on a box: job.sh <stage dir> <name> <work dir> <command ...>
# Started detached (setsid), so the job is its own process group and probe.sh can stop it whole.
# Writes <stage>/current (the job's name), <name>.pid, <name>.log, and <name>.exit when the command ends.
# The command runs under `env -i` with an allow-list of variables: whatever the provider put in the box's
# environment (RunPod puts a pod-scoped RUNPOD_API_KEY there) never reaches it, and no key is ever sent.
set -u
stage=$1; name=$2; work=$3; shift 3
mkdir -p "$stage"
rm -f "$stage/$name.exit"
echo "$$" > "$stage/$name.pid"
echo "$name" > "$stage/current"
cd "$work" || { echo 97 > "$stage/$name.exit"; exit 97; }
env -i PATH="/workspace/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  HOME=/root LANG=C.UTF-8 PYTHONUNBUFFERED=1 HF_HOME=/workspace/hf HF_HUB_DISABLE_TELEMETRY=1 \
  STAKES_PROGRESS_FILE="$stage/progress.tsv" STAKES_STAGE_DIR="$stage" \
  "$@" >> "$stage/$name.log" 2>&1
code=$?
echo "$code" > "$stage/$name.exit"
exit "$code"
