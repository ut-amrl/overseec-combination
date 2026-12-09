#!/usr/bin/env bash
# Wait for the OVerSeeC --save-masks shards, then: masks -> grid, validation sweep, test run
# of the top validation rules (chosen on validation only) next to the baselines.
#   source /scratch/tarunrav/ovs2/activate.sh; bash fusion_pipeline.sh
set -euo pipefail
B=/scratch/tarunrav/ovs2
R=$B/runs
F=$R/fusion
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log() { echo "[$(date '+%H:%M')] $*"; }

log "waiting for 6 OVerSeeC shards"
until [ "$(cat $F/shard*.raw.log 2>/dev/null | grep -ac SHARD_EXIT)" -ge 6 ]; do sleep 30; done
grep -a SHARD_EXIT $F/shard*.raw.log
if grep -a SHARD_EXIT $F/shard*.raw.log | grep -qv "SHARD_EXIT=0"; then log "a shard failed; stopping"; exit 1; fi

log "masks -> grid"
python - <<EOF
import csv
rows = []
for f in ("$R/val_scenes.tsv", "$R/test_scenes.tsv"):
    rows += list(csv.DictReader(open(f), delimiter="\t"))
for i in range(6):
    with open(f"$F/convert{i}.tsv", "w") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows[i::6])
EOF
for i in 0 1 2 3 4 5; do
  python $B/combination/overseec_masks_to_grid.py --tsv $F/convert$i.tsv --raw $R/costmaps_raw/overseec-masks \
    --scenes $R/scenes/scenes --out $F/overseec_grid > $F/convert$i.log 2>&1 &
done
wait
log "converted: $(cat $F/convert*.log | grep -c covered || true) scenes"
if grep -q "MISSING\|Error\|Traceback" $F/convert*.log; then grep "MISSING\|Error\|Traceback" $F/convert*.log; exit 1; fi

log "consistency: new OVerSeeC test cost vs the one in the results"
python - <<EOF
import numpy as np, glob, os
d = []
for f in sorted(glob.glob("$R/costmaps/overseec/scene-*.npz")):
    g = "$F/overseec_grid/" + os.path.basename(f)
    if os.path.exists(g):
        d.append(float(np.abs(np.load(f)["cost"] - np.load(g)["cost"]).mean()))
print("mean |old - new| per test scene:", np.round(d, 4).tolist())
EOF

log "validation sweep"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split validation \
  --ours $R/costmaps-val/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/sweep-val --workers 31

top=$(python - <<EOF
import json
s = json.load(open("$F/sweep-val/summary.json"))["rules"]
fused = {k: v for k, v in s.items() if k not in ("ours", "overseec", "avg50")}
best = sorted(fused, key=lambda k: (s[k]["frechet_median"], -s[k]["recall_canopy_no_osm"]))[:3]
print(",".join(best))
EOF
)
log "top validation rules: $top"
echo "$top" > $F/chosen_rules.txt

log "test run"
python $B/combination/fusion_sweep.py --scenes $R/scenes/scenes --split test \
  --ours $R/costmaps/bce-mass03-anchors --overseec $F/overseec_grid \
  --laz-dir $B/data/offroad-global-nav/data/pointcloud --canopy-cache $F/canopy \
  --out $F/sweep-test --workers 20 --stability-trials 3 --rules "ours,overseec,avg50,$top"
log "FUSION_PIPELINE_DONE"
