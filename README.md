# OVerSeeC 2: OVerSeeC + a learned traversability model

OVerSeeC turns a satellite image and a natural-language preference into an off-road cost map,
but it only sees the satellite image: trails under tree canopy or in shadow are invisible, and
most unclassified cells default to maximum cost. A learned traversability model (satellite +
aerial LiDAR + OpenStreetMap, supervised by human GPS drives) sees those trails but cannot be
prompted. This repo combines the two and evaluates them against human drives.

**Mask-level fusion.** The traversability model replaces OVerSeeC's road and trail detector:
its top 10% most traversable cells per scene become the `trail or footway` mask. A trail cell
is removed from the tree mask, and cells no class claims take the traversability cost instead
of the maximum. Everything else (CLIPSeg + SAM masks for grass, tree, water, building; the
LLM-written cost function; the prompt) is unchanged.

## Results (test split: 20 held-out scenes, 359 human drives)

Same planner for every cost map (8-connected Dijkstra on a 1 m grid), start and goal from the
first and last GPS point of each drive. Fusion settings were chosen on the validation split
(31 scenes, 997 drives) and run once on test.

| Method | Median Fréchet (m) ↓ | Recall all ↑ | Canopy | Shadow | Canopy, no mapped trail |
|---|---|---|---|---|---|
| OVerSeeC | 46.2 | 29% | 25% | 16% | 13% |
| Mask-level fusion | 18.8 | 44% | 39% | 42% | 13% |
| Traversability model | 14.8 | 57% | 53% | 49% | 9% |

Recall = share of the human's GPS points within 5 m of the planned route. Canopy = LiDAR height
above ground > 3 m; shadow = darkest 15% of each scene's satellite image; "no mapped trail" =
more than 5 m from any OpenStreetMap road or trail. Fusion is closer to the human than OVerSeeC
on 243 of 359 drives (Wilcoxon p < 1e-13). The traversability model is trained on human drives
from other scenes, so this metric favours it; OVerSeeC is zero-shot.

Full tables: [`results-final/`](results-final/) (baselines in `RESULTS.md`, canopy/shadow in
`canopy_shadow/`, fusion sweeps in `fusion/`).

## Layout

| Path | What |
|---|---|
| `combination/run_overseec_batch.py` | Run OVerSeeC on many scenes (optionally saving per-class masks) |
| `combination/overseec_to_grid.py`, `overseec_masks_to_grid.py` | Reproject OVerSeeC cost maps and masks onto the 1 m scene grid |
| `combination/evaluate_costmaps.py` | Planner, Fréchet, length ratio, stability |
| `combination/canopy_shadow_eval.py` | Canopy height from LiDAR, shadow, recall by terrain type |
| `combination/fusion_sweep.py` | All fusion rules (incl. mask-level `M-*`), validation/test sweeps |
| `combination/*_pipeline.sh` | End-to-end runs used for the results |
| `combination/prompt/` | OVerSeeC prompt, LLM output and generated cost function used for all results |
| `combination/prompt_trees/`, `regen_costmap.py` | Ablation: same LLM with a trees-passable prompt |
| `combination/slide_panels.py`, `fusion_panels.py` | Figures |
| `PLAN.md` | Project plan and next steps |

## Dependencies

- OVerSeeC: [ut-amrl/overseec](https://github.com/ut-amrl/overseec), branch `devel` at commit
  [`578e2b8`](https://github.com/ut-amrl/overseec/commit/578e2b8) (CLIPSeg + SAM), used for all results here.
  A SAM 3 segmentation backend is in progress on
  [`chi-ming/sam3-backend`](https://github.com/ut-amrl/overseec/tree/chi-ming/sam3-backend).
- Traversability model (training and `predict_scenes.py`): [ut-amrl/overseec2](https://github.com/ut-amrl/overseec2)
- Scenes, cost maps and LiDAR are not in git; they live on the lab compute server.
