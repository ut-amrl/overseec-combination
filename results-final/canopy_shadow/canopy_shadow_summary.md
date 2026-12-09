Recall = share of human GPS points (every 0.5 px) with a planned point within 5 m. Canopy > 3 m; shadow = darkest 15% of each scene. A drive counts when >= 20 of its points are in the subset. p = Wilcoxon signed-rank vs OVerSeeC on per-drive recall.

### all (359 drives, 258329 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.57 | 0.59 | 15.6 | 285 / 59 worse | 2e-39 |
| paper | 0.54 | 0.53 | 16.7 | 276 / 68 worse | 1.9e-34 |
| overseec | 0.29 | 0.18 | 28.6 |  |  |
| fused-overseec | 0.48 | 0.46 | 22.1 | 283 / 43 worse | 1.5e-43 |

### canopy (266 drives, 104238 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.53 | 0.50 | 16.7 | 181 / 52 worse | 4.2e-25 |
| paper | 0.52 | 0.46 | 17.6 | 179 / 56 worse | 5.9e-22 |
| overseec | 0.25 | 0.13 | 30.9 |  |  |
| fused-overseec | 0.44 | 0.38 | 23.8 | 158 / 37 worse | 1.8e-23 |

### canopy_no_osm (148 drives, 51340 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.09 | 0.05 | 29.9 | 27 / 89 worse | 1.8e-06 |
| paper | 0.08 | 0.05 | 31.3 | 22 / 90 worse | 1.7e-08 |
| overseec | 0.13 | 0.06 | 36.8 |  |  |
| fused-overseec | 0.14 | 0.05 | 31.4 | 44 / 47 worse | 0.94 |

### shadow (251 drives, 30088 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.49 | 0.45 | 19.6 | 177 / 35 worse | 4.4e-24 |
| paper | 0.49 | 0.45 | 20.1 | 174 / 40 worse | 5.4e-24 |
| overseec | 0.16 | 0.11 | 34.4 |  |  |
| fused-overseec | 0.36 | 0.22 | 27.3 | 157 / 23 worse | 3.3e-24 |

### shadow_no_osm (136 drives, 19003 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.08 | 0.03 | 35.7 | 24 / 48 worse | 0.0026 |
| paper | 0.08 | 0.03 | 36.7 | 24 / 49 worse | 0.0016 |
| overseec | 0.12 | 0.05 | 39.7 |  |  |
| fused-overseec | 0.14 | 0.05 | 36.7 | 41 / 23 worse | 0.19 |

### open (318 drives, 139491 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.64 | 0.75 | 14.3 | 261 / 30 worse | 4.8e-40 |
| paper | 0.60 | 0.69 | 15.7 | 239 / 54 worse | 2.8e-32 |
| overseec | 0.32 | 0.19 | 28.4 |  |  |
| fused-overseec | 0.53 | 0.60 | 21.4 | 234 / 26 worse | 4.6e-37 |

### open_no_osm (167 drives, 36683 points)

| Method | Recall ↑ | Median recall | Deviation (m) ↓ | Better than OVerSeeC | p |
|---|---|---|---|---|---|
| bce-mass03-anchors | 0.12 | 0.05 | 31.3 | 41 / 53 worse | 0.52 |
| paper | 0.12 | 0.04 | 33.3 | 36 / 55 worse | 0.22 |
| overseec | 0.14 | 0.05 | 39.5 |  |  |
| fused-overseec | 0.17 | 0.05 | 33.2 | 56 / 27 worse | 0.0011 |

