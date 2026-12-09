"""List the held-out test scenes and their satellite GeoTIFFs (input for run_overseec_batch.py).

  python list_test_scenes.py --plan $OVS2/runs/scenes/plan.json \
      --data $OVS2/data/offroad-global-nav --out $OVS2/runs/test_scenes.tsv
Columns: scene (scene-NNNN, matches the prepared files), scene_id, trajectories,
dataset_path (inside the Hugging Face dataset, for machines without robolang) and tif
(absolute path on this machine).
"""
import argparse
import csv
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())
    data = Path(args.data).resolve()
    rows = []
    for entry in plan["scenes"]:
        if entry["split"] != args.split:
            continue
        sources = plan["sources"][str(entry["scene_index"])]["sources"]
        tifs = [s["path"] for s in sources if s["kind"] == "rgb"]
        if len(tifs) != 1:
            raise ValueError(f"scene {entry['scene_index']}: expected one RGB GeoTIFF, found {tifs}")
        rows.append({"scene": f"scene-{int(entry['scene_index']):04d}", "scene_id": entry["scene_id"],
                     "trajectories": len(entry["trajectories"]), "dataset_path": tifs[0],
                     "tif": str(data / tifs[0])})
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scene", "scene_id", "trajectories", "dataset_path", "tif"],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} {args.split} scenes -> {args.out}")


if __name__ == "__main__":
    main()
