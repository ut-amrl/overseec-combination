#!/usr/bin/env bash
# Tree-prompt OVerSeeC (prompt_trees/), alone and with mask-level fusion: validation sweep of Q-* rules, top 3 on test.
#   source /scratch/tarunrav/ovs2/activate.sh; bash mask_fusion_pipeline.sh
set -euo pipefail
B=/scratch/tarunrav/ovs2
R=$B/runs
F=$R/fusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
log() { echo "[$(date '+%H:%M')] $*"; }
M=$(python -c "import sys; sys.path.insert(0, '$B/combination'); import fusion_sweep as f; print(','.join(k for k in f.rules() if k.startswith('Q-')))")

log "validation sweep (tree prompt)"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split validation \
  --ours $R/costmaps-val/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/tree-val --workers 31 --rules "ours,overseec,avg50,M-p10-rep-tree-fill,$M"

top=$(python - <<PY
import json
s = json.load(open("$F/tree-val/summary.json"))["rules"]
fused = {k: v for k, v in s.items() if k.startswith("Q-") and k != "Q-plain"}
print(",".join(sorted(fused, key=lambda k: (s[k]["frechet_median"], -s[k]["recall_canopy_no_osm"]))[:3]))
PY
)
log "top validation rules: $top"
echo "$top" > $F/tree_chosen_rules.txt

log "test run"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split test \
  --ours $R/costmaps/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/tree-test --workers 20 --stability-trials 3 --rules "ours,overseec,avg50,M-plain,M-p10-rep-tree-fill,Q-plain,$top"
log "TREE_PIPELINE_DONE"
