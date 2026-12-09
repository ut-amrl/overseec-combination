#!/usr/bin/env bash
# Full traversability run on a robolang GPU machine, step by step.
#
#   source /scratch/tarunrav/ovs2/activate.sh   # robolang: env, caches, BIG/REPO/COMBO/DINO_* paths
#   bash run_full_pipeline.sh check             # tests + GPU + disk
#   bash run_full_pipeline.sh download          # ~30 GB from Hugging Face
#   bash run_full_pipeline.sh prepare           # hours (LiDAR point normals); resumable
#   bash run_full_pipeline.sh features          # DINOv3 per scene (minutes)
#   bash run_full_pipeline.sh smoke             # 3 scenes, 2 epochs: check panels + memory
#   bash run_full_pipeline.sh train             # one tmux window per config/GPU
#   bash run_full_pipeline.sh predict <run>     # T-hat for test scenes from <run>/best.ckpt
#   bash run_full_pipeline.sh convert <name> <dir>  # OVerSeeC/SAM 3 outputs -> costmaps/<name>
#   bash run_full_pipeline.sh evaluate          # paths/metrics/figures on test trajectories
#   bash run_full_pipeline.sh plots             # loss curves for the slides
#   bash run_full_pipeline.sh report            # evaluate + figures + RESULTS.md -> runs/results/latest
#   bash run_full_pipeline.sh autopilot         # wait for OVerSeeC + training, then predict/report
#                                               # (interim report first, final one after training)
set -euo pipefail
: "${BIG:?Set BIG to a large local disk on the GPU machine}"
: "${REPO:?Set REPO to the overseec2 checkout}"
COMBO="${COMBO:-$(cd "$(dirname "$0")" && pwd)}"
DATA="$BIG/data/offroad-global-nav"
PREP="$BIG/runs/scenes"
RUNS="$BIG/runs/train"
COSTS="$BIG/runs/costmaps"
# Official DINOv3 SAT checkpoint + pinned source (already on robolang); or set
# FEATURE_BACKBONE="--backbone dinov3-hf --weights <HF folder>".
FEATURE_BACKBONE="${FEATURE_BACKBONE:---backbone dinov3 --repo ${DINO_REPO:-} --weights ${DINO_WEIGHTS:-}}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-32}"            # scene-prep processes; each can peak near 8 GB RAM
WANDB_PROJECT="${WANDB_PROJECT:-overseec2-traversability}"
# name:config:gpu for each parallel training run
TRAIN_RUNS="${TRAIN_RUNS:-bce-mass03:bce-mass03.json:0 bce-mass03-anchors:bce-mass03-anchors.json:1 paper:paper.json:2}"
REVISION=25eca71e0b3e5931b8534ffff3c32f966fc82bb8

step="${1:-}"
case "$step" in
check)
  df -h "$BIG"; nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
  (cd "$REPO/model" && PYTHONPATH=src python -m pytest tests -q)
  python -c "import skimage, scipy, matplotlib, rasterio, wandb; print('evaluation deps OK')"
  ;;
download)
  mkdir -p "$DATA"
  hf download anony-008/offroad-global-nav --repo-type dataset \
    --revision "$REVISION" --local-dir "$DATA"
  (cd "$REPO/tools/offroad_viewer/dataloader" && python -c "
from dataset_lab.manifest import SceneManifest
m = SceneManifest('$DATA'); m.save()
print(sum(r['present'] for r in m.scenes), 'scenes indexed')")
  ;;
prepare)
  mkdir -p "$PREP"
  cd "$REPO/tools/offroad_viewer/dataloader"
  if [ -f "$PREP/plan.json" ]; then create=(); else create=(--create-plan); fi
  python -m examples.prepare_scenes --data "$DATA" --manifest "$DATA/scene_index.json" \
    --plan "$PREP/plan.json" --output "$PREP/scenes" "${create[@]}" \
    --workers "$WORKERS" --report "$PREP/report.json"
  python -c "
import json; r = json.load(open('$PREP/report.json')); p = json.load(open('$PREP/plan.json'))
print('plan counts', p['counts']); print('rejected', len(p['rejected']))
print('failed', [x for x in r['results'] if x['status'] == 'failed'])"
  ;;
features)
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="${FEATURE_GPU:-0}" traversability-cache-features --scenes "$PREP/scenes" \
    --out "$PREP/features" $FEATURE_BACKBONE
  ;;
smoke)
  traversability-train --scenes "$PREP/scenes" --features "$PREP/features" \
    --config "$REPO/model/configs/bce-mass03-anchors.json" --output "$RUNS/smoke-$(date +%s)" \
    --max-scenes 3 --epochs 2 --batch-size "$BATCH" --wandb-mode online \
    --wandb-project "$WANDB_PROJECT" --run-name smoke --image-every-steps 20
  ;;
train)
  mkdir -p "$RUNS"
  session=traversability
  tmux new-session -d -s "$session" -n info 2>/dev/null || true
  for spec in $TRAIN_RUNS; do
    IFS=: read -r name config gpu <<<"$spec"
    tmux new-window -t "$session" -n "$name" \
      "source $BIG/activate.sh; CUDA_VISIBLE_DEVICES=$gpu traversability-train --scenes '$PREP/scenes' --features '$PREP/features' \
        --config '$REPO/model/configs/$config' --output '$RUNS/$name' --batch-size $BATCH \
        --wandb-mode online --wandb-project '$WANDB_PROJECT' --run-name '$name' \
        --image-every-steps 200 2>&1 | tee '$RUNS/$name.log'; bash"
    echo "started $name on GPU $gpu"
  done
  echo "watch: tmux attach -t $session   |   tensorboard --logdir $RUNS --port 6006"
  ;;
predict)
  name="${2:?usage: predict <run name, e.g. bce-mass03-anchors>}"
  mkdir -p "$COSTS"
  # Copy first: training may rewrite best.ckpt while we read it.
  for attempt in 1 2 3; do
    cp "$RUNS/$name/best.ckpt" "$COSTS/.$name.ckpt" && \
    CUDA_VISIBLE_DEVICES="${PREDICT_GPU:-3}" traversability-predict --run "$RUNS/$name" \
      --checkpoint "$COSTS/.$name.ckpt" --scenes "$PREP/scenes" --features "$PREP/features" \
      --split test --out "$COSTS/$name" && break
    echo "predict $name failed (attempt $attempt); retrying in 60 s"; sleep 60
  done
  ;;
convert)
  # <dir> holds scene-NNNN.npy or .png from run_overseec_batch.py (GeoTIFF pixel grid).
  name="${2:?usage: convert <method name, e.g. overseec> <dir of scene-NNNN.npy|png>}"
  src="${3:?usage: convert <method name> <dir>}"
  [ -f "$BIG/runs/test_scenes.tsv" ] || python "$COMBO/list_test_scenes.py" --plan "$PREP/plan.json" \
    --data "$DATA" --out "$BIG/runs/test_scenes.tsv"
  tail -n +2 "$BIG/runs/test_scenes.tsv" | while IFS=$'\t' read -r scene _ _ _ tif; do
    tif="${tif%$'\r'}"
    file=""
    for ext in npy png; do [ -f "$src/$scene.$ext" ] && file="$src/$scene.$ext" && break; done
    if [ -z "$file" ]; then echo "MISSING $scene in $src"; continue; fi
    python "$COMBO/overseec_to_grid.py" --costmap "$file" --source-tif "$tif" \
      --scene "$PREP/scenes/$scene.npz" --out "$COSTS/$name" --name "$name"
  done
  ;;
evaluate)
  # Every directory in $COSTS becomes a method (traversability runs, overseec, sam3-overseec...).
  methods=()
  for d in "$COSTS"/*/; do methods+=(--method "$(basename "$d")=$d"); done
  fuse=()
  learned="${FUSE_WITH:-bce-mass03-anchors}"
  for other in overseec sam3-overseec; do
    if [ -d "$COSTS/$other" ] && [ -d "$COSTS/$learned" ]; then
      fuse+=(--fuse "fused-$other=$learned:0.5,$other:0.5")
    fi
  done
  python "$COMBO/evaluate_costmaps.py" --scenes "$PREP/scenes" --split test "${methods[@]}" "${fuse[@]}" \
    --out "${EVAL_OUT:-$BIG/runs/eval-$(date +%Y%m%d-%H%M)}" --workers "${EVAL_WORKERS:-16}"
  ;;
report)
  out="$BIG/runs/results/$(date +%Y%m%d-%H%M)"
  mkdir -p "$out"
  EVAL_OUT="$out/eval" bash "$0" evaluate
  (cd "$COMBO" && python report.py --runs "$RUNS" --eval "$out/eval" --scenes "$PREP/scenes" \
    --costmaps "$COSTS" --out "$out")
  ln -sfn "$out" "$BIG/runs/results/latest"
  echo "report: $out/RESULTS.md"
  ;;
autopilot)
  # Finishes unattended. Interim report as soon as OVerSeeC is done, final one when every
  # training run has stopped (result.json) or at DEADLINE, whichever comes first.
  deadline=$(date -d "${DEADLINE:-2026-12-02 20:00}" +%s)
  log() { echo "[$(date '+%a %H:%M')] $*"; }
  log "waiting for OVerSeeC batch"
  until grep -q OVERSEEC_EXIT "$BIG/runs/overseec-batch.log" 2>/dev/null; do sleep 60; done
  bash "$0" convert overseec "$BIG/runs/costmaps_raw/overseec"
  for run in bce-mass03-anchors paper; do bash "$0" predict "$run"; done
  bash "$0" report && log "interim report done"
  log "waiting for training to stop (deadline $(date -d @"$deadline"))"
  while :; do
    done_runs=0
    for spec in $TRAIN_RUNS; do
      IFS=: read -r name _ _ <<<"$spec"; [ -f "$RUNS/$name/result.json" ] && done_runs=$((done_runs + 1))
    done
    [ "$done_runs" -eq "$(wc -w <<<"$TRAIN_RUNS")" ] && { log "all training runs stopped"; break; }
    [ "$(date +%s)" -ge "$deadline" ] && { log "deadline reached; using current best.ckpt"; break; }
    sleep 300
  done
  for run in bce-mass03-anchors paper; do bash "$0" predict "$run"; done
  bash "$0" report && log "FINAL report: $BIG/runs/results/latest/RESULTS.md"
  ;;
plots)
  args=()
  for spec in $TRAIN_RUNS; do
    IFS=: read -r name _ _ <<<"$spec"
    [ -d "$RUNS/$name/tensorboard" ] && args+=(--run "$name=$RUNS/$name")
  done
  python "$COMBO/plot_training.py" "${args[@]}" --out "$BIG/runs/figures"
  ;;
*)
  sed -n 2,18p "$0"; exit 1
  ;;
esac
