test: 20 scenes, 359 drives. Sorted by median Frechet (m, lower better); recall = share of human points within 5 m (higher better).

| rule | frechet_median | frechet_mean | recall_all | recall_canopy | recall_canopy_no_osm | recall_shadow | recall_open_no_osm | length_ratio | stability_m | vs ours (better/worse) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | 14.81 | 35.69 | 0.57 | 0.53 | 0.09 | 0.49 | 0.12 | 1.04 | 9.67 | 0/0 |
| Q-p10-rep-fill | 18.27 | 54.12 | 0.45 | 0.42 | 0.12 | 0.42 | 0.15 | 1.15 | 11.50 | 96/255 |
| Q-p10-rep-tree-fill | 18.65 | 50.62 | 0.44 | 0.37 | 0.12 | 0.45 | 0.17 | 1.16 | 11.72 | 98/253 |
| M-p10-rep-tree-fill | 18.78 | 49.47 | 0.44 | 0.39 | 0.13 | 0.42 | 0.17 | 1.15 | 11.42 | 108/245 |
| avg50 | 21.42 | 47.61 | 0.48 | 0.44 | 0.14 | 0.36 | 0.17 | 1.03 | 11.60 | 123/171 |
| Q-p10-uni-fill | 22.74 | 56.36 | 0.42 | 0.42 | 0.12 | 0.41 | 0.14 | 1.15 | 12.54 | 90/261 |
| M-plain | 45.60 | 66.79 | 0.29 | 0.26 | 0.14 | 0.17 | 0.14 | 1.08 | 13.05 | 53/300 |
| Q-plain | 45.75 | 61.95 | 0.30 | 0.26 | 0.13 | 0.18 | 0.17 | 1.04 | 12.42 | 64/289 |
| overseec | 46.19 | 66.87 | 0.29 | 0.25 | 0.13 | 0.16 | 0.14 | 1.08 | 13.15 | 54/299 |
