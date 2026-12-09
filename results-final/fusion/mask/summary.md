test: 20 scenes, 359 drives. Sorted by median Frechet (m, lower better); recall = share of human points within 5 m (higher better).

| rule | frechet_median | frechet_mean | recall_all | recall_canopy | recall_canopy_no_osm | recall_shadow | recall_open_no_osm | length_ratio | stability_m | vs ours (better/worse) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | 14.81 | 35.69 | 0.57 | 0.53 | 0.09 | 0.49 | 0.12 | 1.04 | 9.87 | 0/0 |
| M-p10-rep-tree-fill | 18.78 | 49.47 | 0.44 | 0.39 | 0.13 | 0.42 | 0.17 | 1.15 | 10.74 | 108/245 |
| avg50 | 21.42 | 47.61 | 0.48 | 0.44 | 0.14 | 0.36 | 0.17 | 1.03 | 11.13 | 123/171 |
| M-p10-uni-tree-fill | 22.74 | 49.96 | 0.42 | 0.39 | 0.14 | 0.42 | 0.16 | 1.14 | 10.97 | 102/251 |
| M-p20-rep-tree-fill | 24.01 | 52.80 | 0.41 | 0.37 | 0.18 | 0.43 | 0.18 | 1.18 | 11.23 | 100/255 |
| M-plain | 45.60 | 66.79 | 0.29 | 0.26 | 0.14 | 0.17 | 0.14 | 1.08 | 14.08 | 53/300 |
| overseec | 46.19 | 66.87 | 0.29 | 0.25 | 0.13 | 0.16 | 0.14 | 1.08 | 13.77 | 54/299 |
