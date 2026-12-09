# OVerSeeC and SAM 3 + OVerSeeC costmaps for the 20 test scenes

Goal: one costmap per test scene from each backend, produced with the **same prompt, the same
class list and the same costmap function**, so the only difference is the segmenter.
We then plan on them with the same planner as the traversability model and compare
Frechet distance to the human GPS path, path length ratio and stability.

All paths are on robolang. Everything under `/scratch/tarunrav/ovs2` is readable by others.

## Inputs

- Scene list: `/scratch/tarunrav/ovs2/runs/test_scenes.tsv`
  (columns: scene, scene_id, trajectories, tif). 20 GeoTIFFs, 0.3 m/px, 1,667–8,333 px.
  Run on the **whole original GeoTIFF**; do not crop or resize.
- Batch script (no GUI): `/scratch/tarunrav/ovs2/combination/run_overseec_batch.py`
- Fixed prompt (the one the traversability paper used for its OVerSeeC baseline):

  > I prefer roads and established trails, with grasslands and open areas as the next
  > preferred terrain. Areas including quarries, water bodies, and dense vegetation are lethal.

## Steps

1. **Generate the class list and costmap function once.** Put the prompt into the OVerSeeC GUI
   (or `modules/llm/vllm_client.py`) with the LLM you normally use; write down which LLM.
   Save:
   - `classes.json`: the TASK 1 dictionary, `{"class": [threshold, [r, g, b]], ...}`
   - `generated_costmap.py`: the TASK 3 function `generate_costmap(mask_dict, t_dict, device)`

   Look over both once. Use these two files, unchanged, for every scene and both backends.

2. **OVerSeeC (CLIPSeg + SAMRefiner), branch `devel`:**
   ```bash
   cd <dir that contains the overseec repo>     # so `import overseec` works
   python /scratch/tarunrav/ovs2/combination/run_overseec_batch.py \
     --tifs /scratch/tarunrav/ovs2/runs/test_scenes.tsv \
     --classes classes.json --costmap-fn generated_costmap.py \
     --model-name clipseg --out <your scratch>/costmaps_raw/overseec
   ```
   (Tested on robolang: 24 s for the smallest test scene.)

3. **SAM 3 + OVerSeeC, branch `chi-ming/sam3-backend`:** same command with
   `--model-name sam3 --model-ckpt <SAM 3 checkpoint> --out <your scratch>/costmaps_raw/sam3-overseec`.
   The script was written against the branch's `AllConfig`, but has not been run with SAM 3.
   If the SAM 3 path returns its outputs differently from `OVerSeeC.forward`'s first element
   (per-class probabilities `[C, H, W]`), adjust that one line.

4. **Send Tarun the two output folders.** Each has `scene-NNNN.npy` (cost in [0, 1], GeoTIFF pixel
   grid) and `settings.json` (prompt files and parameters). We do the conversion, planning
   and metrics.

Do not plan paths or change thresholds per scene. If a scene fails, note it and move on;
the script skips scenes that are already done when rerun.
