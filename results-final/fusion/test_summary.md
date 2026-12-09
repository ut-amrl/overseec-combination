test: 20 scenes, 359 drives. Sorted by median Frechet (m, lower better); recall = share of human points within 5 m (higher better).

| rule | frechet_median | frechet_mean | recall_all | recall_canopy | recall_canopy_no_osm | recall_shadow | recall_open_no_osm | length_ratio | stability_m | vs ours (better/worse) |
|---|---|---|---|---|---|---|---|---|---|---|
| D-0.75-0.0-0.25 | 14.03 | 36.43 | 0.57 | 0.53 | 0.08 | 0.49 | 0.12 | 1.05 | 11.57 | 73/50 |
| ours | 14.81 | 35.69 | 0.57 | 0.53 | 0.09 | 0.49 | 0.12 | 1.04 | 10.13 | 0/0 |
| B-road-0.25 | 14.81 | 35.63 | 0.57 | 0.53 | 0.09 | 0.49 | 0.13 | 1.04 | 10.44 | 33/21 |
| B-road-0.5 | 14.81 | 38.73 | 0.57 | 0.54 | 0.08 | 0.48 | 0.13 | 1.07 | 12.06 | 29/41 |
| avg50 | 21.42 | 47.61 | 0.48 | 0.44 | 0.14 | 0.36 | 0.17 | 1.03 | 11.56 | 123/171 |
| overseec | 46.19 | 66.87 | 0.29 | 0.25 | 0.13 | 0.16 | 0.14 | 1.08 | 13.67 | 54/299 |
