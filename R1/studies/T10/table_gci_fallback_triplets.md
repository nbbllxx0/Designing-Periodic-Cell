# Table: All 14 Triplets (140 Claims) Triggering GCI-1.25 Fallback to (p=1, Fs=3)

Every fallback triplet is `density_max`, falls on the checker's `noise` branch, and failed the `0.25 <= p <= 8.0` admissibility bound (3 with `p < 0.25`, 11 with `p > 8.0`). Stratum split: 4 strictly finer triplets (40 claims: 20 true, 20 false) and 10 shared-finest triplets (100 claims: 50 true, 50 false).

| Cell hash | Kind | Params | Property | Rung | Stratum | Checker mode | Celik sign s | Fallback cause | Claims |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | ---: |
| 393ceea79cc925d7 | octet | {"R": 0.22, "r": 0.1} | density_max | 32,48,64 | strictly_finer | noise | +1 | p_out_of_range(0.0791) | 10 |
| 5c42f3023902e84d | cube_bars | {"c": 0.4, "w": 0.2} | density_max | 64,80,96 | shared_finest | noise | -1 | p_out_of_range(21.5425) | 10 |
| 6a6d0010addd5169 | cube_bars | {"c": 0.6, "w": 0.2} | density_max | 48,64,80 | shared_finest | noise | +1 | p_out_of_range(0.2069) | 10 |
| 867a7e97a71e67e6 | schwarz_p | {"density": 0.15, "mode": "sheet"} | density_max | 32,48,64 | strictly_finer | noise | +1 | p_out_of_range(8.3392) | 10 |
| 953c9af58f466625 | cube_bars | {"c": 0.7, "w": 0.15} | density_max | 64,80,96 | shared_finest | noise | +1 | p_out_of_range(17.1410) | 10 |
| 99d4ae61c250df80 | bcc | {"R": 0.0, "r": 0.1} | density_max | 64,80,96 | shared_finest | noise | +1 | p_out_of_range(0.1535) | 10 |
| a3563354ff4b5bcb | sphere_ligaments | {"c": 0.3, "w": 0.1} | density_max | 64,80,96 | shared_finest | noise | +1 | p_out_of_range(12.2755) | 10 |
| ab747170f6883b31 | cube_bars | {"c": 0.7, "w": 0.3} | density_max | 64,80,96 | shared_finest | noise | -1 | p_out_of_range(8.1509) | 10 |
| ac6ca26b6b068b6c | gyroid | {"density": 0.15, "mode": "sheet"} | density_max | 48,64,80 | shared_finest | noise | -1 | p_out_of_range(8.6408) | 10 |
| ac7f35fcebf289da | sphere_ligaments | {"c": 0.35, "w": 0.1} | density_max | 64,80,96 | shared_finest | noise | -1 | p_out_of_range(10.0638) | 10 |
| b5249628ee0bc1d8 | sc | {"R": 0.22, "r": 0.1} | density_max | 64,80,96 | shared_finest | noise | -1 | p_out_of_range(17.8162) | 10 |
| da0d47ba4bca8277 | gyroid | {"density": 0.5, "mode": "network"} | density_max | 32,48,64 | strictly_finer | noise | +1 | p_out_of_range(10.9670) | 10 |
| ff2998b9b43be30f | sphere_ligaments | {"c": 0.3, "w": 0.2} | density_max | 64,80,96 | shared_finest | noise | +1 | p_out_of_range(14.4658) | 10 |
| ffdbf6cbcbc02f1e | cube_bars | {"c": 0.4, "w": 0.15} | density_max | 48,64,80 | strictly_finer | noise | -1 | p_out_of_range(12.2380) | 10 |
