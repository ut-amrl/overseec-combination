# OVerSeeC + learned traversability: combination plan

## Layout

```
overseec-combination/
  overseec/      original ut-amrl/overseec clone (branch devel), kept unmodified
  overseec2 ->   symlink to ~/overseec2 (traversability model + dataset loader)
  combination/   new glue code: export, fusion, evaluation
  PLAN.md
```

Large files (dataset, SAM checkpoints, LLM weights, runs) do not go in the home directory,
which has a 15 GB quota. Put them on the robolang GPU machine's local disk.

## How the two systems work today

| | OVerSeeC (`overseec/`) | Traversability model (`overseec2/model`) |
|---|---|---|
| Input | One RGB GeoTIFF at native resolution | Satellite 2048 px + LiDAR/OSM 1024 px, 1,024 m tile |
| Perception | CLIPSeg tiles (512, stride 256), then SAMRefiner, giving per-class probability maps (`results/<tif>/mask/temp_latest/refined/*.npy`) | Frozen DINOv3 + LiDAR CNN + FiLM, giving T̂ (goal-agnostic) and corridor logits |
| Cost | LLM-written `generate_costmap(mask_dict, t_dict, device)`; class costs 0–1000; **pixels with no class get max cost** | C = 1 − T̂ |
| Planner | A* / Dijkstra (C++ pybind, `modules/planners`) | Paper uses Yen K=4 over A* |
| Learns from data | No (zero-shot) | Yes (GPS traces + LiDAR priors) |

## Fusion hook points (late fusion, v1)

1. `mask_dict` is just a dict of same-shape arrays, so add the learned map as one more
   layer, e.g. `mask_dict["learned_traversability"]` = T̂ warped to the mask grid.
   No pipeline change is needed beyond loading it in `frontend/app.py:generate_final_costmap`.
2. LLM prompt (`modules/llm/vllm_client.py:overseec_query_llm`, step (v)) changes:
   - Unknown pixels: replace `max(C̃)` with `1000 * (1 − T̂)`.
   - Hazards: keep a floor of `1000 * (1 − T̂)` where T̂ is low, so language cannot route
     over terrain that is physically bad (unless the prompt explicitly overrides it).
3. Planner: unchanged.

Alignment: scene NPZ files store `crs` + `terrain_transform`; dataset `.tif` files are
GeoTIFFs, so T̂ is written as a GeoTIFF and reprojected onto the OVerSeeC image grid with rasterio.

## Steps

Each step has a check that must pass before moving on.

0. **Run OVerSeeC as-is** on one dataset scene `.tif` (robolang; needs vLLM + gemma-2-27b
   or Qwen2.5-Coder-14B, SAM ViT-H checkpoint 2.5 GB).
   Check: masks + costmap + an A* path look sensible on a scene with a GPS trace.
1. **Train the traversability model with anchors** (`bce-mass03-anchors.json` or `paper.json`).
   BCE+mass alone leaves T̂ untrained and unusable for fusion.
   Check: T̂ panels show terrain structure (roads high, water/steep low).
2. **Export T̂** for validation/test scenes as GeoTIFFs (`combination/export_traversability.py`).
   Check: overlay on the satellite image aligns (roads line up within ~1–2 m).
3. **Shared evaluator** (`combination/evaluate.py`): costmap GeoTIFF + held-out GPS
   trajectories, then Yen K=4 + discrete Fréchet, giving d_F, r_c, r_d (paper Table I protocol).
   Check: reproduce the ordering of the paper's Table I on our test split
   (learned 1 − T̂ better than OVerSeeC with the paper's footnote prompt).
4. **Fusion v0 (no LLM changes):** `C = a·(1 − T̂) + (1 − a)·C_overseec`, and unknown
   pixels use 1 − T̂. Choose `a` on validation scenes only.
   Check: d_F on test is at least as good as the better of the two inputs.
5. **Fusion v1 (LLM-aware):** add the `learned_traversability` layer + prompt edits above.
   Check: d_F with a neutral prompt is no worse than v0.
6. **Preference test:** prompts that should change the route ("avoid water", "prefer trails",
   "the pond is dry"). Check: routes change in the requested direction (RRPI-style rank regret,
   Hausdorff to hand-drawn paths) while hazards from T̂ remain avoided.
7. Later: mid fusion (OVerSeeC masks as network inputs) or language-conditioned training.

## Main goal: trails under canopy and in shadow

OVerSeeC sees only the satellite image: under canopy CLIPSeg sees "tree", in shadow appearance
shifts, and unclassified pixels get max cost (its paper lists shadows/occlusion as a limitation).
The current traversability inputs do not fix this either: height, slope and intensity are means
of **all** returns (`height_source: all_returns`), so under trees they describe the canopy.

Evidence (one dataset tile, USGS AR Eastern D23 15SVV960340, 1 m cells): 20 pts/m², 24% of
returns classified ground (class 2), 70% of pulses multi-return; 74% of cells have canopy
> 5 m, and of those 97% still have >= 1 ground return (81% have >= 3).

Plan:
- A. New LiDAR channels appended after the paper's four (keeps anchors unchanged):
  bare-earth DTM height and slope from class-2 points; micro-relief (DTM minus smoothed DTM);
  understory density (share of returns 0.5–3 m above ground; trails are gaps); canopy height
  and ground-penetration fraction (tells FiLM where to trust LiDAR over the image);
  ground-only intensity. Needs `terrain_channels` in ModelConfig (4 is hard-coded in
  model.py:86/147 and losses.py:68) and a re-prep of all scenes.
- B. Shadows: LiDAR is an active sensor, so the channels in A are shadow-invariant. Optionally
  drop satellite features for a fraction of training samples so the model cannot rely on them alone.
- C. Supervision already reaches under canopy: GPS traces and OSM `highway=path/track`.
  Optionally upweight corridor pixels under canopy.
- D. Fusion: spatial weight a(x) → 1 (trust T̂) where canopy height > 3 m or the image is in
  shadow; OVerSeeC's language costs dominate in open terrain.
- E. Evaluation subset: test trajectory segments under canopy (LiDAR canopy height) or in
  shadow (low satellite luminance). Report corridor recall and d_F on that subset for OVerSeeC,
  the paper's 4-channel model, the 8-channel model and the fusion. 4 vs 8 channels is the key ablation.

## Open questions

- Satellite resolution: OVerSeeC was tuned at 0.1 m/px; the dataset scenes are ~0.3–0.5 m.
  CLIPSeg thresholds may need retuning (step 0 shows this).
- `overseec` branch `chi-ming/sam3-backend` may replace CLIPSeg+SAMRefiner; check with the team.
- Public dataset has 199 scenes (paper: 299); our test split is not the paper's split, so the
  numbers are not directly comparable to the paper's Table I.
