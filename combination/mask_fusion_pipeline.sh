#!/usr/bin/env bash
# Mask-level fusion: validation sweep of the M-* rules, then the top 3 (chosen on validation) on test.
#   source /scratch/tarunrav/ovs2/activate.sh; bash mask_fusion_pipeline.sh
set -euo pipefail
B=/scratch/tarunrav/ovs2
R=$B/runs
F=$R/fusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
log() { echo "[$(date '+%H:%M')] $*"; }
M=$(python -c "import sys; sys.path.insert(0, '$B/combination'); import fusion_sweep as f; print(','.join(k for k in f.rules() if k.startswith('M-')))")

log "validation sweep (mask-level)"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split validation \
  --ours $R/costmaps-val/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/mask-val --workers 31 --rules "ours,overseec,avg50,$M"

top=$(python - <<PY
import json
s = json.load(open("$F/mask-val/summary.json"))["rules"]
fused = {k: v for k, v in s.items() if k.startswith("M-") and k != "M-plain"}
print(",".join(sorted(fused, key=lambda k: (s[k]["frechet_median"], -s[k]["recall_canopy_no_osm"]))[:3]))
PY
)
log "top validation rules: $top"
echo "$top" > $F/mask_chosen_rules.txt

log "test run"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split test \
  --ours $R/costmaps/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/mask-test --workers 20 --stability-trials 3 --rules "ours,overseec,avg50,M-plain,$top"
log "MASK_PIPELINE_DONE"
