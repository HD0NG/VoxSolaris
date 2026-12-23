# Phase B results

### 1. Reconciliation: published to v2 baseline

Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error. Baseline (unshaded) RMSE in the last column.

| Variant | Note | B1_clear | B2_clear | B1_full | B2_full | Unshaded RMSE B1c/B2c/B1f/B2f |
| published | as in submitted paper | 313 (50%) / +96 / 0.86 / +9.3% | 298 (57%) / +27 / 0.89 / +2.9% | 417 (24%) / -49 / 0.66 / -6.7% | 471 (26%) / -47 / 0.61 / -5.9% | |
|---|---|---|---|---|---|---|
| r1_legacy_site | Published conventions; Bank 2 N+S; one irradiance loader (site, cached CSV) for all runs | 313 (50%) / +96 / 0.86 / +9.3% | 298 (57%) / +27 / 0.89 / +2.9% | 417 (24%) / -49 / 0.66 / -6.7% | 456 (29%) / -37 / 0.64 / -4.7% | 628/689/549/646 |
| r1b_legacy_station_B2full | As r1 but the notebook's station loader (only B2_full is meaningful) | – | – | 413 (23%) / -48 / 0.67 / -6.6% | 450 (29%) / -32 / 0.65 / -4.0% | –/–/540/635 |
| r2_legacy_sdiff_fixed | r1 + corrected hemisphere-factor index | 314 (50%) / +98 / 0.86 / +9.6% | 298 (57%) / +30 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 628/689/549/646 |
| v2_baseline | r2 + pooled metrics for all tables, energy over all samples (v2 baseline) | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| v2_daytime_elev0 | v2 with daytime = solar elevation > 0 deg | 300 (50%) / +76 / 0.87 / +9.6% | 287 (56%) / +28 / 0.90 / +3.2% | 388 (24%) / -38 / 0.70 / -6.2% | 426 (29%) / -27 / 0.68 / -4.1% | 600/655/511/603 |
| v2_daytime_elev5 | v2 with daytime = solar elevation > 5 deg | 320 (50%) / +87 / 0.85 / +9.6% | 306 (56%) / +33 / 0.89 / +3.2% | 414 (24%) / -43 / 0.67 / -6.2% | 455 (29%) / -30 / 0.64 / -4.1% | 641/699/546/644 |

### 2. Comparison and ablation (v2 evaluation)

Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error. Baseline (unshaded) RMSE in the last column.

| Variant | Note | B1_clear | B2_clear | B1_full | B2_full | Unshaded RMSE B1c/B2c/B1f/B2f |
|---|---|---|---|---|---|---|
| v2_baseline | r2 + pooled metrics for all tables, energy over all samples (v2 baseline) | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| A_dsm25d_2m | 2.5D surface model (DSM extruded down, all opaque), 2 m | 396 (37%) / -266 / 0.78 / -30.2% | 555 (19%) / -363 / 0.63 / -37.4% | 449 (18%) / -226 / 0.61 / -31.7% | 518 (20%) / -270 / 0.53 / -35.4% | 634/689/549/646 |
| A_dsm25d_1m | 2.5D surface model, 1 m raster | 172 (73%) / -97 / 0.96 / -11.0% | 435 (37%) / -304 / 0.77 / -31.3% | 379 (31%) / -116 / 0.72 / -16.2% | 495 (23%) / -252 / 0.57 / -33.0% | 634/689/549/646 |
| A_voxel_opaque_veg | Voxels, vegetation opaque | 394 (38%) / -264 / 0.78 / -29.9% | 554 (20%) / -362 / 0.63 / -37.2% | 448 (18%) / -225 / 0.61 / -31.6% | 517 (20%) / -269 / 0.53 / -35.2% | 634/689/549/646 |
| A_buildings_only | Voxels, vegetation removed | 502 (21%) / +235 / 0.64 / +26.7% | 547 (21%) / +328 / 0.64 / +33.7% | 472 (14%) / +55 / 0.57 / +7.9% | 563 (13%) / +137 / 0.45 / +18.2% | 634/689/549/646 |
| A_ncone1 | Beer-Lambert voxels, disc centre ray only | 317 (50%) / +84 / 0.86 / +9.5% | 302 (56%) / +30 / 0.89 / +3.1% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -33 / 0.64 / -4.1% | 634/689/549/646 |
| A_ncone16 | Beer-Lambert voxels, 16 disc rays | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| A_no_smoothing | Published SAMs without the angular smoothing filter | 318 (50%) / +85 / 0.86 / +9.6% | 301 (56%) / +46 / 0.89 / +4.8% | 417 (24%) / -44 / 0.66 / -6.1% | 458 (29%) / -23 / 0.63 / -2.9% | 634/689/549/646 |
| A_ncone1_no_smoothing | Disc centre ray only and no smoothing | 318 (50%) / +85 / 0.86 / +9.6% | 302 (56%) / +46 / 0.89 / +4.7% | 417 (24%) / -45 / 0.66 / -6.2% | 458 (29%) / -24 / 0.63 / -3.0% | 634/689/549/646 |
| A_centre_point | Beer-Lambert voxels, one point per array | 387 (39%) / +18 / 0.79 / +2.0% | 407 (41%) / -29 / 0.80 / -3.0% | 452 (18%) / -89 / 0.60 / -12.4% | 473 (27%) / -50 / 0.61 / -6.4% | 634/689/549/646 |

### 3. Sensitivity (v2 evaluation)

Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error. Baseline (unshaded) RMSE in the last column.

| Variant | Note | B1_clear | B2_clear | B1_full | B2_full | Unshaded RMSE B1c/B2c/B1f/B2f |
|---|---|---|---|---|---|---|
| v2_baseline | r2 + pooled metrics for all tables, energy over all samples (v2 baseline) | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| S_k_x0.5 | Extinction coefficient x0.5 (k = 0.120; x1.1208 = paper value 0.269) | 385 (39%) / +140 / 0.79 / +16.0% | 350 (49%) / +132 / 0.85 / +13.6% | 434 (21%) / -10 / 0.63 / -1.3% | 479 (26%) / +26 / 0.60 / +3.6% | 634/689/549/646 |
| S_k_x0.75 | Extinction coefficient x0.75 (k = 0.180; x1.1208 = paper value 0.269) | 347 (45%) / +109 / 0.83 / +12.4% | 317 (54%) / +75 / 0.88 / +7.7% | 424 (23%) / -30 / 0.65 / -4.0% | 464 (28%) / -7 / 0.62 / -0.7% | 634/689/549/646 |
| S_k_x1.1208 | Extinction coefficient x1.1208 (k = 0.269; x1.1208 = paper value 0.269) | 304 (52%) / +74 / 0.87 / +8.4% | 298 (57%) / +13 / 0.89 / +1.3% | 414 (25%) / -51 / 0.67 / -7.0% | 454 (30%) / -43 / 0.64 / -5.5% | 634/689/549/646 |
| S_k_x1.5 | Extinction coefficient x1.5 (k = 0.361; x1.1208 = paper value 0.269) | 272 (57%) / +45 / 0.90 / +5.2% | 298 (57%) / -34 / 0.89 / -3.5% | 407 (26%) / -67 / 0.68 / -9.3% | 450 (30%) / -71 / 0.65 / -9.1% | 634/689/549/646 |
| S_k_x2.0 | Extinction coefficient x2.0 (k = 0.481; x1.1208 = paper value 0.269) | 240 (62%) / +16 / 0.92 / +1.8% | 311 (55%) / -81 / 0.88 / -8.3% | 400 (27%) / -84 / 0.69 / -11.7% | 451 (30%) / -98 / 0.65 / -12.8% | 634/689/549/646 |
| S_voxel_1m | 1 m voxels, penetration index on 2 m columns | 348 (45%) / +176 / 0.83 / +20.0% | 289 (58%) / +29 / 0.90 / +3.0% | 428 (22%) / +33 / 0.64 / +4.8% | 465 (28%) / -60 / 0.62 / -7.8% | 634/689/549/646 |
| S_voxel_4m | 4 m voxels, penetration index on 4 m columns | 336 (47%) / +26 / 0.84 / +3.0% | 475 (31%) / -155 / 0.73 / -16.0% | 429 (22%) / -110 / 0.64 / -15.4% | 510 (21%) / -150 / 0.55 / -19.5% | 634/689/549/646 |
| S_b1_anchor_current | Bank 1 anchor as in the current code (0.5 m west) | 331 (48%) / +92 / 0.84 / +10.4% | 301 (56%) / +31 / 0.89 / +3.2% | 421 (23%) / -38 / 0.65 / -5.3% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| S_crop_300m | Scene cropped to 300 x 300 m around the house (edges 150 m W/N as before, 150 m E/S instead of 350 m) | 323 (49%) / +71 / 0.85 / +8.1% | 255 (63%) / +7 / 0.92 / +0.7% | 418 (24%) / -55 / 0.66 / -7.6% | 443 (31%) / -56 / 0.66 / -7.3% | 634/689/549/646 |
| S_reclass_seed0.60 | Building reclassification seed threshold 0.60 (as run 0.70); arrays placed as run | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| S_reclass_seed0.80 | Building reclassification seed threshold 0.80 (as run 0.70); arrays placed as run | 317 (50%) / +85 / 0.86 / +9.7% | 301 (56%) / +32 / 0.89 / +3.3% | 416 (24%) / -44 / 0.66 / -6.1% | 456 (29%) / -30 / 0.64 / -3.8% | 634/689/549/646 |
| S_derate_0.75 | Derate 0.75 for both banks | 296 (48%) / +24 / 0.88 / +2.7% | 327 (40%) / -87 / 0.87 / -9.0% | 410 (19%) / -86 / 0.67 / -12.0% | 455 (18%) / -118 / 0.64 / -15.4% | 570/548/509/554 |
| S_derate_0.80 | Derate 0.80 for both banks | 317 (50%) / +84 / 0.86 / +9.6% | 305 (50%) / -28 / 0.89 / -2.9% | 416 (24%) / -45 / 0.66 / -6.2% | 452 (24%) / -75 / 0.64 / -9.7% | 634/613/549/596 |
| S_derate_0.85 | Derate 0.85 for both banks | 356 (50%) / +145 / 0.82 / +16.4% | 301 (56%) / +31 / 0.89 / +3.2% | 432 (28%) / -3 / 0.64 / -0.3% | 456 (29%) / -32 / 0.64 / -4.1% | 705/689/596/646 |
| S_derate_0.90 | Derate 0.90 for both banks | 407 (48%) / +205 / 0.77 / +23.3% | 318 (59%) / +90 / 0.88 / +9.3% | 455 (30%) / +38 / 0.60 / +5.6% | 469 (33%) / +11 / 0.62 / +1.5% | 782/770/648/701 |
| S_derate_0.95 | Derate 0.95 for both banks | 467 (46%) / +265 / 0.69 / +30.1% | 351 (59%) / +149 / 0.85 / +15.3% | 485 (31%) / +80 / 0.54 / +11.4% | 489 (36%) / +53 / 0.58 / +7.2% | 863/857/705/761 |
| S_derate_1.00 | Derate 1.00 for both banks | 533 (44%) / +325 / 0.60 / +37.0% | 397 (58%) / +208 / 0.81 / +21.4% | 521 (32%) / +122 / 0.47 / +17.3% | 515 (38%) / +96 / 0.54 / +12.8% | 947/948/765/825 |
| S_shift_0 | Time shift 0 min | 398 (37%) / +84 / 0.78 / +9.6% | 394 (46%) / +31 / 0.81 / +3.2% | 425 (20%) / -44 / 0.65 / -6.2% | 465 (27%) / -32 / 0.62 / -4.1% | 635/726/530/638 |
| S_shift_-15 | Time shift -15 min | 339 (46%) / +84 / 0.84 / +9.6% | 336 (52%) / +31 / 0.86 / +3.2% | 407 (23%) / -44 / 0.68 / -6.2% | 447 (29%) / -32 / 0.65 / -4.1% | 630/702/530/632 |
| S_shift_-45 | Time shift -45 min | 347 (46%) / +84 / 0.83 / +9.6% | 303 (56%) / +31 / 0.89 / +3.2% | 441 (23%) / -45 / 0.62 / -6.2% | 478 (28%) / -33 / 0.60 / -4.1% | 646/685/573/666 |
| S_shift_-60 | Time shift -60 min | 406 (39%) / +83 / 0.77 / +9.6% | 331 (52%) / +31 / 0.87 / +3.2% | 470 (21%) / -46 / 0.57 / -6.2% | 498 (27%) / -34 / 0.57 / -4.1% | 666/692/596/683 |
| S_grid_0.5_0 | Voxel grid origin shifted by (0.5, 0) m, arrays fixed | 311 (51%) / +73 / 0.86 / +8.3% | 332 (52%) / +29 / 0.87 / +2.9% | 416 (24%) / -54 / 0.66 / -7.4% | 467 (28%) / -33 / 0.62 / -4.2% | 634/689/549/646 |
| S_grid_0_0.5 | Voxel grid origin shifted by (0, 0.5) m, arrays fixed | 316 (50%) / +89 / 0.86 / +10.1% | 307 (55%) / +34 / 0.89 / +3.5% | 414 (25%) / -32 / 0.67 / -4.4% | 460 (29%) / -16 / 0.63 / -2.0% | 634/689/549/646 |
| S_grid_1.0_0 | Voxel grid origin shifted by (1.0, 0) m, arrays fixed | 304 (52%) / +63 / 0.87 / +7.2% | 355 (48%) / +36 / 0.85 / +3.7% | 413 (25%) / -60 / 0.67 / -8.4% | 478 (26%) / -31 / 0.60 / -3.9% | 634/689/549/646 |
| S_grid_0_1.0 | Voxel grid origin shifted by (0, 1.0) m, arrays fixed | 299 (53%) / +84 / 0.87 / +9.5% | 316 (54%) / +83 / 0.88 / +8.6% | 410 (25%) / -32 / 0.67 / -4.4% | 466 (28%) / +1 / 0.62 / +0.3% | 634/689/549/646 |
| S_grid_1.0_1.0 | Voxel grid origin shifted by (1.0, 1.0) m, arrays fixed | 298 (53%) / +72 / 0.87 / +8.2% | 351 (49%) / +94 / 0.85 / +9.7% | 409 (25%) / -39 / 0.67 / -5.3% | 481 (25%) / +7 / 0.60 / +1.1% | 634/689/549/646 |
| S_grid_0.5_0.5 | Voxel grid origin shifted by (0.5, 0.5) m, arrays fixed | 314 (50%) / +85 / 0.86 / +9.6% | 317 (54%) / +52 / 0.88 / +5.3% | 414 (25%) / -34 / 0.67 / -4.6% | 469 (27%) / -7 / 0.62 / -0.8% | 634/689/549/646 |
| S_grid_1.5_0.5 | Voxel grid origin shifted by (1.5, 0.5) m, arrays fixed | 308 (51%) / +57 / 0.87 / +6.5% | 277 (60%) / +25 / 0.91 / +2.5% | 412 (25%) / -52 / 0.67 / -7.1% | 452 (30%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| S_grid_0.5_1.5 | Voxel grid origin shifted by (0.5, 1.5) m, arrays fixed | 303 (52%) / +88 / 0.87 / +10.0% | 323 (53%) / +37 / 0.87 / +3.8% | 413 (25%) / -33 / 0.67 / -4.5% | 466 (28%) / -11 / 0.62 / -1.4% | 634/689/549/646 |
| S_grid_dsm1m_0.5_0 | 2.5D 1 m surface model, grid origin shifted by (0.5, 0) m | 195 (69%) / -111 / 0.95 / -12.6% | 458 (34%) / -334 / 0.75 / -34.4% | 382 (30%) / -125 / 0.71 / -17.4% | 507 (21%) / -278 / 0.55 / -36.4% | 634/689/549/646 |
| S_grid_dsm1m_0_0.5 | 2.5D 1 m surface model, grid origin shifted by (0, 0.5) m | 169 (73%) / -92 / 0.96 / -10.4% | 508 (26%) / -347 / 0.69 / -35.7% | 376 (31%) / -109 / 0.72 / -15.2% | 503 (22%) / -264 / 0.56 / -34.6% | 634/689/549/646 |
| S_grid_dsm1m_0.5_0.5 | 2.5D 1 m surface model, grid origin shifted by (0.5, 0.5) m | 182 (71%) / -100 / 0.95 / -11.4% | 531 (23%) / -377 / 0.66 / -38.8% | 378 (31%) / -114 / 0.72 / -16.0% | 515 (20%) / -290 / 0.54 / -38.0% | 634/689/549/646 |
| S_crop_300m_fixedgrid | Scene cropped to 300 x 300 m, grid origin kept as run | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| S_diffuse_moon_spencer | Hemisphere factor weighted with an overcast (Moon-Spencer) sky instead of an isotropic sky | 321 (49%) / +93 / 0.85 / +10.6% | 304 (56%) / +42 / 0.89 / +4.4% | 416 (24%) / -28 / 0.66 / -3.9% | 457 (29%) / -13 / 0.64 / -1.5% | 634/689/549/646 |

### Hemisphere factor S_diff (smoothed SAM, corrected index)

| Variant | B1 | B2N | B2S |
|---|---|---|---|
| v2_baseline | 0.3128 | 0.2641 | 0.2495 |
| A_dsm25d_2m | 0.3766 | 0.2782 | 0.646 |
| A_dsm25d_1m | 0.2857 | 0.3414 | 0.5989 |
| A_voxel_opaque_veg | 0.3751 | 0.2777 | 0.645 |
| A_buildings_only | 0.1644 | 0.1797 | 0.114 |
| A_ncone1 | 0.313 | 0.2643 | 0.2496 |
| A_ncone16 | 0.3129 | 0.2642 | 0.2495 |
| A_no_smoothing | 0.3127 | 0.2584 | 0.2437 |
| A_ncone1_no_smoothing | 0.3129 | 0.2586 | 0.2439 |
| A_centre_point | 0.3321 | 0.259 | 0.28 |
| v2_baseline | 0.3128 | 0.2641 | 0.2495 |
| S_k_x0.5 | 0.2679 | 0.2401 | 0.1982 |
| S_k_x0.75 | 0.2941 | 0.2544 | 0.2261 |
| S_k_x1.1208 | 0.3199 | 0.2677 | 0.2595 |
| S_k_x1.5 | 0.3375 | 0.2764 | 0.2872 |
| S_k_x2.0 | 0.3535 | 0.2839 | 0.317 |
| S_voxel_1m | 0.1962 | 0.299 | 0.3887 |
| S_voxel_4m | 0.4412 | 0.3509 | 0.2784 |
| S_b1_anchor_current | 0.2986 | 0.2641 | 0.2495 |
| S_crop_300m | 0.3162 | 0.297 | 0.2601 |
| S_reclass_seed0.60 | 0.3128 | 0.2641 | 0.2495 |
| S_reclass_seed0.80 | 0.3124 | 0.2619 | 0.2404 |
| S_derate_0.75 | 0.3128 | 0.2641 | 0.2495 |
| S_derate_0.80 | 0.3128 | 0.2641 | 0.2495 |
| S_derate_0.85 | 0.3128 | 0.2641 | 0.2495 |
| S_derate_0.90 | 0.3128 | 0.2641 | 0.2495 |
| S_derate_0.95 | 0.3128 | 0.2641 | 0.2495 |
| S_derate_1.00 | 0.3128 | 0.2641 | 0.2495 |
| S_shift_0 | 0.3128 | 0.2641 | 0.2495 |
| S_shift_-15 | 0.3128 | 0.2641 | 0.2495 |
| S_shift_-45 | 0.3128 | 0.2641 | 0.2495 |
| S_shift_-60 | 0.3128 | 0.2641 | 0.2495 |
| S_grid_0.5_0 | 0.3236 | 0.267 | 0.2518 |
| S_grid_0_0.5 | 0.2725 | 0.2485 | 0.2538 |
| S_grid_1.0_0 | 0.3296 | 0.2664 | 0.2567 |
| S_grid_0_1.0 | 0.2678 | 0.2279 | 0.2334 |
| S_grid_1.0_1.0 | 0.2724 | 0.2199 | 0.2372 |
| S_grid_0.5_0.5 | 0.268 | 0.2472 | 0.2448 |
| S_grid_1.5_0.5 | 0.2758 | 0.2604 | 0.288 |
| S_grid_0.5_1.5 | 0.2827 | 0.2109 | 0.2776 |
| S_grid_dsm1m_0.5_0 | 0.2879 | 0.3581 | 0.6533 |
| S_grid_dsm1m_0_0.5 | 0.2746 | 0.3527 | 0.6024 |
| S_grid_dsm1m_0.5_0.5 | 0.2745 | 0.3592 | 0.6624 |
| S_crop_300m_fixedgrid | 0.3127 | 0.2641 | 0.2493 |
| S_diffuse_moon_spencer | 0.3128 | 0.2641 | 0.2495 |

### 4. v2 baseline, full period: monthly and by daily sky condition

**B1_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 338.5 | +25.3% | -8.1% | 523.8 | 417.1 | -60.3 |
| 6 | 30 | 473.0 | +19.7% | -8.4% | 518.8 | 415.5 | -78.1 |
| 7 | 31 | 426.1 | +25.7% | -6.1% | 556.3 | 435.6 | -50.7 |
| 8 | 31 | 247.2 | +38.8% | -4.4% | 609.0 | 455.6 | -25.8 |
| 9 | 30 | 128.9 | +61.7% | +3.7% | 535.3 | 323.1 | +13.4 |

**B1_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 100.2 | +1.0% | -30.8% | 266.6 | 259.4 | -103.5 |
| partly | 45 | 356.2 | +17.8% | -17.2% | 522.2 | 455.9 | -97.2 |
| clear | 84 | 1157.4 | +34.5% | -0.7% | 607.2 | 426.0 | -5.8 |

**B2_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 364.3 | +33.3% | -3.6% | 646.4 | 452.0 | -30.2 |
| 6 | 30 | 503.8 | +26.1% | -4.2% | 641.4 | 490.1 | -41.6 |
| 7 | 31 | 456.8 | +33.1% | -1.7% | 673.2 | 478.7 | -15.7 |
| 8 | 31 | 271.2 | +42.4% | -4.1% | 706.4 | 502.7 | -26.8 |
| 9 | 30 | 141.4 | +50.3% | -12.6% | 513.2 | 273.5 | -53.8 |

**B2_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 114.0 | +10.6% | -20.5% | 321.4 | 273.4 | -80.1 |
| partly | 45 | 396.2 | +27.6% | -8.4% | 644.6 | 510.6 | -53.2 |
| clear | 84 | 1227.3 | +38.2% | -1.2% | 700.6 | 462.5 | -11.2 |

### 4. Overcast-sky (Moon-Spencer) diffuse weighting, full period: monthly and by daily sky condition

**B1_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 338.5 | +25.3% | -5.5% | 523.8 | 415.5 | -41.8 |
| 6 | 30 | 473.0 | +19.7% | -6.8% | 518.8 | 411.9 | -63.2 |
| 7 | 31 | 426.1 | +25.7% | -4.2% | 556.3 | 434.5 | -34.8 |
| 8 | 31 | 247.2 | +38.8% | -1.4% | 609.0 | 457.0 | -8.9 |
| 9 | 30 | 128.9 | +61.7% | +7.7% | 535.3 | 325.6 | +28.6 |

**B1_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 100.2 | +1.0% | -26.4% | 266.6 | 255.8 | -89.8 |
| partly | 45 | 356.2 | +17.8% | -13.5% | 522.2 | 454.0 | -76.7 |
| clear | 84 | 1157.4 | +34.5% | +1.1% | 607.2 | 426.1 | +9.1 |

**B2_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 364.3 | +33.3% | -0.6% | 646.4 | 453.2 | -7.7 |
| 6 | 30 | 503.8 | +26.1% | -2.3% | 641.4 | 489.4 | -23.3 |
| 7 | 31 | 456.8 | +33.1% | +0.5% | 673.2 | 480.3 | +3.7 |
| 8 | 31 | 271.2 | +42.4% | -0.8% | 706.4 | 504.5 | -6.4 |
| 9 | 30 | 141.4 | +50.3% | -8.5% | 513.2 | 272.7 | -36.5 |

**B2_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 114.0 | +10.6% | -15.8% | 321.4 | 272.1 | -63.1 |
| partly | 45 | 396.2 | +27.6% | -4.3% | 644.6 | 512.4 | -28.3 |
| clear | 84 | 1227.3 | +38.2% | +0.7% | 700.6 | 463.1 | +6.7 |

### 5. Follow-ups to the co-author replies (13 Oct)

Cells: shaded RMSE W (reduction vs unshaded) / MBE W / R² / energy error. Baseline (unshaded) RMSE in the last column.

| Variant | Note | B1_clear | B2_clear | B1_full | B2_full | Unshaded RMSE B1c/B2c/B1f/B2f |
|---|---|---|---|---|---|---|
| v2_baseline | r2 + pooled metrics for all tables, energy over all samples (v2 baseline) | 317 (50%) / +84 / 0.86 / +9.6% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -45 / 0.66 / -6.2% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| F_clear8_sza80 | Clear days ranked with the detection's own cutoff (zenith < 80 deg): 8 days, 9 Jun and 26 Jul drop out | 338 (50%) / +104 / 0.83 / +12.3% | 309 (57%) / +34 / 0.88 / +3.7% | – | – | 675/718/–/– |
| F_poa_kernel | Diffuse factor weighted by the panel's view of the sky (cosine of incidence), output x T_eff as run | 318 (50%) / +87 / 0.86 / +9.9% | 301 (56%) / +31 / 0.89 / +3.2% | 416 (24%) / -39 / 0.66 / -5.4% | 456 (29%) / -32 / 0.64 / -4.1% | 634/689/549/646 |
| F_inchain | Shading inside the FMI chain (dni/dhi_shading hooks): after transposition, before reflection losses, panel temperature and Huld; ground-reflected not shaded | 324 (49%) / +84 / 0.85 / +9.6% | 294 (57%) / +29 / 0.90 / +3.1% | 423 (23%) / -48 / 0.65 / -6.6% | 459 (29%) / -36 / 0.63 / -4.6% | 634/689/549/646 |
| F_inchain_poa | In-chain shading with the panel-view diffuse factor | 325 (49%) / +87 / 0.85 / +9.9% | 294 (57%) / +29 / 0.90 / +3.1% | 422 (23%) / -43 / 0.65 / -5.9% | 459 (29%) / -36 / 0.63 / -4.6% | 634/689/549/646 |
| F_inchain_poa_cs | In-chain shading, panel-view diffuse factor, circumsolar diffuse shaded with the beam factor | 332 (48%) / +86 / 0.84 / +9.8% | 294 (57%) / +19 / 0.90 / +2.0% | 428 (22%) / -38 / 0.64 / -5.1% | 460 (29%) / -42 / 0.63 / -5.4% | 634/689/549/646 |
| F_close_mount_rederated | King close-roof-mount constants; derates re-estimated on the same unshaded clear-sky samples (0.872/0.921) | 329 (51%) / +107 / 0.85 / +12.2% | 311 (57%) / +55 / 0.88 / +5.7% | 416 (27%) / -22 / 0.66 / -2.9% | 457 (32%) / -7 / 0.64 / -0.7% | 673/729/572/671 |

### 5b. In-chain shading, panel-view diffuse factor, circumsolar with beam, full period: monthly and by daily sky condition

**B1_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 338.5 | +25.3% | -6.7% | 523.8 | 430.5 | -50.0 |
| 6 | 30 | 473.0 | +19.7% | -6.5% | 518.8 | 419.8 | -60.5 |
| 7 | 31 | 426.1 | +25.7% | -4.7% | 556.3 | 448.4 | -38.9 |
| 8 | 31 | 247.2 | +38.8% | -4.2% | 609.0 | 471.0 | -25.1 |
| 9 | 30 | 128.9 | +61.7% | +0.5% | 535.3 | 333.3 | +1.3 |

**B1_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 100.2 | +1.0% | -31.8% | 266.6 | 265.2 | -106.6 |
| partly | 45 | 356.2 | +17.8% | -16.2% | 522.2 | 468.5 | -91.9 |
| clear | 84 | 1157.4 | +34.5% | +0.6% | 607.2 | 437.5 | +4.7 |

**B2_month**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| 5 | 31 | 364.3 | +33.3% | -4.8% | 646.4 | 455.4 | -39.8 |
| 6 | 30 | 503.8 | +26.1% | -3.4% | 641.4 | 495.9 | -33.8 |
| 7 | 31 | 456.8 | +33.1% | -1.7% | 673.2 | 482.3 | -15.9 |
| 8 | 31 | 271.2 | +42.4% | -7.7% | 706.4 | 504.3 | -49.2 |
| 9 | 30 | 141.4 | +50.3% | -21.5% | 513.2 | 276.8 | -91.2 |

**B2_sky**

| Group | Days | E_meas kWh | Energy err base | Energy err shaded | RMSE base | RMSE shaded | MBE shaded |
|---|---|---|---|---|---|---|---|
| overcast | 24 | 114.0 | +10.6% | -25.1% | 321.4 | 277.0 | -96.7 |
| partly | 45 | 396.2 | +27.6% | -11.1% | 644.6 | 517.5 | -69.8 |
| clear | 84 | 1227.3 | +38.2% | -1.7% | 700.6 | 464.5 | -16.5 |
