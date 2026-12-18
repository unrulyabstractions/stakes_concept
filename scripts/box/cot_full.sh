#!/bin/bash
# The chain of thought of one thinking model end to end, on a box set up with the weights and a vLLM
# environment at /workspace/vllm that also holds this package's requirements:
#   bash scripts/box/cot_full.sh MODEL
# 1. vLLM writes the replies of every corpus of the sample plan, every training register included.
# 2. transformers writes the trajectory stores and the CoT sites (the extra registers: sites only).
# 3. capture.py caches the paper's site of every corpus (configs/cot_full.yaml), for the readout.
# 4. analyze fits the readout, scores every step, and fits it again at each CoT site.
# 5. The per-step activation arrays (trajectories/*.npy, about 10 KB per step) are removed: step 2
#    rebuilds them exactly from generations/ and the public weights, and they are too large to bring
#    back. Everything else stays, for the capture.
set -euo pipefail
MODEL="$1"
CONFIG=configs/cot_full.yaml
/workspace/vllm/bin/python chain_of_thought.py generate --config "$CONFIG" --model "$MODEL" --all-registers --engine vllm
python chain_of_thought.py generate --config "$CONFIG" --model "$MODEL" --all-registers --sites-only-extra
python capture.py --config "$CONFIG" --models "$MODEL"
python chain_of_thought.py analyze --config "$CONFIG" --model "$MODEL" --fit-at-sites
SLUG=$(python -c "from stakes_score import models; print(models.select(['$MODEL'])[0].slug)")
test -s "out/cot/$SLUG/analysis/trajectories.parquet"
test -s "out/cot/$SLUG/analysis/results_fit_at_site/table.csv"
rm -f out/cot/"$SLUG"/trajectories/*.npy
echo "COT_FULL done $SLUG"
