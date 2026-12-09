"""Run OVerSeeC headless (no GUI) on many GeoTIFFs with ONE fixed prompt outcome.

Run inside the OVerSeeC environment, from the directory that CONTAINS the overseec repo
(so `import overseec` works), e.g. on robolang:

  source /scratch/<user>/overseec-work/activate-overseec.sh    # cds into the repo
  cd .. && python /path/to/run_overseec_batch.py \
      --tifs test_scenes.tsv --classes classes.json --costmap-fn generated_costmap.py \
      --model-name clipseg --out costmaps_raw/overseec

  # SAM 3 + OVerSeeC: check out branch chi-ming/sam3-backend and use --model-name sam3

Inputs
  --tifs        TSV with columns scene, tif (written by list_test_scenes.py). Without robolang,
                use --data-root <local dataset folder> and the dataset_path column instead.
  --classes     JSON {"class name": [threshold, [r, g, b]], ...}: TASK 1 output of the LLM for
                the fixed prompt (copy from the GUI's class list). Same file for every scene.
  --costmap-fn  Python file defining generate_costmap(mask_dict, t_dict, device): the LLM's
                TASK 3 output for the same prompt. Same file for every scene and both backends.
Output per scene: <out>/<scene>.npy, float32 cost in [0,1] (min-max normalized like the GUI)
in the GeoTIFF's own pixel grid; with --format png an 8-bit <scene>.png (0 = cheapest,
255 = costliest; ~100x smaller, easy to send). combination/overseec_to_grid.py moves it to the model grid.
"""
import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np


def load_costmap_fn(path):
    spec = importlib.util.spec_from_file_location("fixed_costmap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_costmap


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tifs", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--costmap-fn", required=True)
    p.add_argument("--model-name", default="clipseg", help="clipseg (paper OVerSeeC) or sam3 (sam3 branch)")
    p.add_argument("--model-ckpt", default="xyz", help="sam3: path to the SAM 3 checkpoint (CLIPSeg needs none)")
    p.add_argument("--mask-refiner", default="samrefiner")
    p.add_argument("--sam-model", default="vit_h")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--t-linear", type=float, default=.4)
    p.add_argument("--t-areal", type=float, default=.8)
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["npy", "png"], default="npy")
    p.add_argument("--data-root", help="Local dataset folder; uses the dataset_path column instead of tif")
    p.add_argument("--save-masks", action="store_true", help="Also keep per-class refined probability maps")
    args = p.parse_args(argv)

    import torch
    from overseec.OVerSeeC import OVerSeeC
    from overseec.overseec_config import AllConfig

    classes = json.loads(Path(args.classes).read_text())
    colors = {name: tuple(spec[1]) for name, spec in classes.items()}
    thresholds = {name: float(spec[0]) for name, spec in classes.items()}
    generate_costmap = load_costmap_fn(args.costmap_fn)
    with open(args.tifs, newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**vars(args), "classes": classes,
                                                   "costmap_fn_source": Path(args.costmap_fn).read_text()}, indent=2))
    config = AllConfig(
        model_ckpt=args.model_ckpt, model_name=args.model_name, mask_refiner_name=args.mask_refiner,
        classes=colors, classes_semseg_knobs=thresholds,
        semseg_tile_size=(args.tile, args.tile), semseg_stride=args.stride, semseg_tile_combine_method="max",
        mask_refiner_tile_size=(args.tile, args.tile), mask_refiner_stride=args.stride,
        mask_refiner_tile_combine_method="max", use_negative_points=True, sam_model=args.sam_model,
        sam_device=args.device, cmap_device=args.device, semseg_device=args.device)
    config.reset()
    config.semseg_config.num_workers = 0
    if hasattr(config, "mask_refiner_config"):  # the sam3 backend has no SAM refiner config
        config.mask_refiner_config.num_workers = 0
    model = OVerSeeC(config=config)
    names = list(colors)
    for k, row in enumerate(rows):
        target = out / f"{row['scene']}.{args.format}"
        tif = str(Path(args.data_root) / row["dataset_path"]) if args.data_root else row["tif"]
        if target.exists():
            print(f"[{k + 1}/{len(rows)}] {row['scene']}: exists, skipped", flush=True)
            continue
        started = time.time()
        with torch.no_grad():
            refined = model(tif, None)[0]          # [C,H,W] sigmoid probabilities
        refined = refined.float().cpu().numpy() if hasattr(refined, "cpu") else np.asarray(refined, np.float32)
        mask_dict = {name: refined[i] for i, name in enumerate(names)}
        raw = generate_costmap(dict(mask_dict), t_dict={"t_l": args.t_linear, "t_a": args.t_areal}, device="cpu")
        raw = np.asarray(raw.cpu() if hasattr(raw, "cpu") else raw, dtype=np.float32)
        low, high = float(np.nanmin(raw)), float(np.nanmax(raw))
        cost = (raw - low) / (high - low) if high > low else np.zeros_like(raw)
        if args.format == "png":
            from PIL import Image
            Image.fromarray(np.round(cost * 255).astype(np.uint8)).save(target)
        else:
            np.save(target, cost.astype(np.float32))
        if args.save_masks:
            np.savez_compressed(out / f"{row['scene']}_masks.npz", **{n.replace(" ", "_"): m.astype(np.float16)
                                                                       for n, m in mask_dict.items()})
        print(f"[{k + 1}/{len(rows)}] {row['scene']}: {cost.shape} in {time.time() - started:.0f}s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
