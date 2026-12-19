# Deterministic Fixed-Rung Rescoring vs Live-Equivalent Adaptive Reruns on 12 Representative Changed-Rung / Changed-Phase Cases

| case_id | kind | setting | stored_rung | fixed_rung_verdict | live_adaptive_rung | live_adaptive_verdict | verdict_changed | reused_solves | newly_solved | parity_max_diff | detail |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g2_867a7e97a71e67e6 | schwarz_p | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 | 1.67e-15 | g2 live [48, 64, 80]: 0F/12T/5A/13R (vs 0T fixed; ref_n_max=80, live_n_max=80 -> shared_finest) |
| g2_9fe1d5c78b597e77 | diamond | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 | 1.11e-16 | g2 live [48, 64, 80]: 0F/12T/5A/13R (vs 0T fixed; ref_n_max=80, live_n_max=80 -> shared_finest) |
| g2_e150510ea221d968 | iwp | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  | g2 live [48, 64, 80]: 0F/10T/8A/12R (vs 0T fixed; ref_n_max=80, live_n_max=80 -> shared_finest) |
| v1b_thin_sl_c0.402_w0.061 | sphere_ligaments | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  | v1b live 10 bounds: {'sound': 8, 'marginal': 2} |
| eng_316L_nominal | cube_bars | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  |  |
| eng_mount_octet_ref | octet | s=3.0,mv=3,5ph,cap=1 | [32, 48, 64] | undetermined | [64, 80, 96] | certified | True | 10 | 10 |  |  |
| bench_S19_681bb6c1a463fc79 | schwarz_p | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  |  |
| bench_S07_aa3e84b2f34c32a1 | diamond | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [64, 80, 96] | certified | True | 5 | 10 |  |  |
| bench_M09_380c4824d89ea3a9 | sphere_ligaments | s=1.0,mv=3,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 10 |  |  |
| bench_M09_380c4824d89ea3a9 | sphere_ligaments | s=1.25,mv=3,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 10 |  |  |
| bench_M09_380c4824d89ea3a9 | sphere_ligaments | s=2.0,mv=3,1ph,cap=1 | [32, 48, 64] | undetermined | [64, 80, 96] | undetermined | False | 10 | 10 |  |  |
| bench_M11_2effc48ef52bbe43 | schwarz_p | s=2.0,mv=3,3ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  |  |
| bench_M11_2effc48ef52bbe43 | schwarz_p | s=2.0,mv=4,5ph,cap=1 | [32, 48, 64] | undetermined | [48, 64, 80] | certified | True | 10 | 5 |  |  |
| bench_M11_7990ca6173b0fd78 | sc | s=2.0,mv=3,3ph,cap=1 | [32, 48, 64] | undetermined | [64, 80, 96] | undetermined | False | 10 | 10 |  |  |
| bench_M11_7990ca6173b0fd78 | sc | s=2.0,mv=3,1ph,cap=1 | [32, 48, 64] | undetermined | [64, 80, 96] | undetermined | False | 10 | 10 |  |  |
| bench_M09_71a318e34b5650f5 | sphere_ligaments | s=2.0,mv=3,3ph,cap=1 | [48, 64, 80] | undetermined | [32, 48, 64] | certified | True | 10 | 5 |  |  |
| bench_M09_71a318e34b5650f5 | sphere_ligaments | s=2.0,mv=3,5ph,cap=1.5 | [48, 64, 80] | certified | [32, 48, 64] | certified | False | 10 | 5 |  |  |
| bench_M09_71a318e34b5650f5 | sphere_ligaments | s=3.0,mv=3,5ph,cap=1 | [48, 64, 80] | undetermined | [64, 80, 96] | certified | True | 10 | 5 |  |  |
