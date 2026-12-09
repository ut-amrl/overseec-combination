"""Move OVerSeeC's cost map AND its per-class probability masks onto the scene grid.

Reads run_overseec_batch.py output made with --save-masks (<raw>/<scene>.npy and
<raw>/<scene>_masks.npz, both in the source GeoTIFF's pixels) and writes
<out>/<scene>.npz with
  cost      float32 [H,W] in [0,1], uncovered cells = 1 (as overseec_to_grid.py)
  covered   bool    [H,W]
  m_<class> float16 [H,W] class probability (block average), uncovered = 0

  python overseec_masks_to_grid.py --tsv val_scenes.tsv --tsv test_scenes.tsv \
      --raw runs/costmaps_raw/overseec-masks --scenes runs/scenes/scenes --out runs/fusion/overseec_grid
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overseec_to_grid import read_cost, to_grid  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tsv", action="append", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--scenes", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for tsv in args.tsv:
        for row in csv.DictReader(open(tsv), delimiter="\t"):
            name, tif = row["scene"], row["tif"].strip()
            cost_path, mask_path = Path(args.raw) / f"{name}.npy", Path(args.raw) / f"{name}_masks.npz"
            target = out / f"{name}.npz"
            if target.exists():
                print(f"{name}: exists, skipped")
                continue
            if not (cost_path.exists() and mask_path.exists()):
                print(f"MISSING {name}")
                continue
            scene = Path(args.scenes) / f"{name}.npz"
            grid, meta = to_grid(read_cost(cost_path), tif, scene)
            covered = np.isfinite(grid)
            arrays = {"cost": np.where(covered, grid, 1.).astype(np.float32), "covered": covered}
            with np.load(mask_path) as z:
                for key in z.files:
                    m, _ = to_grid(z[key].astype(np.float32), tif, scene)
                    arrays[f"m_{key}"] = np.nan_to_num(m, nan=0.).astype(np.float16)
            info = {"scene_id": meta["scene_id"], "classes": [k[2:] for k in arrays if k.startswith("m_")],
                    "covered_fraction": float(covered.mean()), "source": str(cost_path)}
            np.savez_compressed(target, metadata_json=json.dumps(info), **arrays)
            print(f"{name}: {covered.mean():.1%} covered, classes {info['classes']}", flush=True)


if __name__ == "__main__":
    main()
