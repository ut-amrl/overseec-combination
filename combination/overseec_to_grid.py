"""Put an OVerSeeC (or SAM 3 + OVerSeeC) costmap onto a prepared scene's terrain grid.

OVerSeeC writes its costmap in the pixel grid of the GeoTIFF it segmented
(frontend/results/<tif>/costmap/temp_latest/costmap_bw.png, 0 = cheap, 255 = costly).
This reprojects it with the source GeoTIFF's georeferencing onto the scene grid used by
the traversability model, and writes <out>/scene-NNNN.npz with 'cost' in [0,1], which
evaluate_costmaps.py reads.

  python overseec_to_grid.py --costmap costmap_bw.png --source-tif scene.tif \
      --scene prepared/scenes/scene-0042.npz --out costmaps/overseec
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_cost(path):
    path = Path(path)
    if path.suffix == ".npy":
        cost = np.load(path).astype(np.float32)
    else:
        from PIL import Image
        cost = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if cost.max() > 1:
        cost = cost / 255.
    return cost


def to_grid(cost, source_tif, scene_path):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    with rasterio.open(source_tif) as src:
        if (src.height, src.width) != cost.shape:
            # OVerSeeC may save at display size; stretch back to the GeoTIFF grid.
            from PIL import Image
            cost = np.asarray(Image.fromarray(cost).resize((src.width, src.height), Image.BILINEAR), np.float32)
        src_transform, src_crs = src.transform, src.crs
    with np.load(scene_path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata_json"]))
        shape = z["valid"].shape[-2:]
    grid = np.full(shape, np.nan, np.float32)
    reproject(cost, grid, src_transform=src_transform, src_crs=src_crs,
              dst_transform=Affine(*meta["terrain_transform"][:6]), dst_crs=CRS.from_user_input(meta["crs"]),
              resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    return grid, meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--costmap", required=True, help="OVerSeeC costmap_bw.png (or .npy) in the source GeoTIFF's pixels")
    p.add_argument("--source-tif", required=True, help="The GeoTIFF OVerSeeC segmented")
    p.add_argument("--scene", required=True, help="Prepared scene-NNNN.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="overseec")
    args = p.parse_args(argv)
    grid, meta = to_grid(read_cost(args.costmap), args.source_tif, args.scene)
    covered = np.isfinite(grid)
    if not covered.any():
        p.error("Costmap does not overlap the scene tile; check the source GeoTIFF")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {"method": args.name, "source_costmap": str(args.costmap), "source_tif": str(args.source_tif),
            "scene_id": meta["scene_id"], "covered_fraction": float(covered.mean()),
            "uncovered": "set to cost 1 (maximum)"}
    np.savez_compressed(out / Path(args.scene).name, cost=np.where(covered, grid, 1.).astype(np.float32),
                        metadata_json=json.dumps(info))
    print(f"{Path(args.scene).stem}: {covered.mean():.1%} of the tile covered -> {out}")


if __name__ == "__main__":
    main()
