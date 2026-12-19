# Table: Stored-Rung Static Near-Threshold Comparison (50 Cells; 1,500 Claims)

Exercise label: **Stored-rung static comparison** (not a full live checker replay; stored convergence bounds from each cell's original certificate rung are re-evaluated against shifted thresholds without climbing to finer rungs).

| Section | Comparator | All 50 cells: False acc. | All 50 cells: True acc. | Strictly finer (21): False acc. | Strictly finer (21): True acc. | Shared-finest (29): False acc. | Shared-finest (29): True acc. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical stored-rung comparison | Submitted static guard | 0/750 | 454/750 | 0/315 | 215/315 | 0/435 | 239/435 |
| Historical stored-rung comparison | Unguarded finest phase mean | 42/750 | 750/750 | 7/315 | 315/315 | 35/435 | 435/435 |
| Historical stored-rung comparison | Fitted-order GCI (Fs=1.25) | 3/750 | 726/750 | 0/315 | 302/315 | 3/435 | 424/435 |
| Historical stored-rung comparison | First-order GCI (p=1, Fs=3) | 0/750 | 439/750 | 0/315 | 211/315 | 0/435 | 228/435 |
| Revised / sensitivity rules (separate) | Corrected TPMS feature rule (-0.5 voxel) | 0/750 | 454/750 | 0/315 | 215/315 | 0/435 | 239/435 |
| Revised / sensitivity rules (separate) | Not-adopted static drift rule (V22) | 0/750 | 406/750 | 0/315 | 192/315 | 0/435 | 214/435 |
