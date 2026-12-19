# Row-Level Coverage and Sensitivity Summary Split by Reference Independence

| ref_independence | total_rows | borderline_2_to_4_rows | live_adaptive_static_rows | live_5ph_gap_rows | rows_with_unavailable_alt_counterfactual | rows_with_false_acc_any_setting | rows_with_unsound_any_setting | datasets_included |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| independent_exact_fe | 28 | 7 | 0 | 12 | 1 | 0 | 1 | dolfinx_8_gap(gap), engineering_finer_2(gap), engineering_nominal_11(gap), engineering_nominal_11(static), heldout_10_gap(gap) |
| no_external_reference | 335 | 58 | 8 | 113 | 82 | 0 | 0 | benchmark_85(gap), benchmark_85(static), engineering_finer_2(gap), engineering_nominal_11(gap), engineering_nominal_11(static), engineering_recheck_default_3(gap), engineering_recheck_finer_2(gap), heldout_10_static(static), witnesses_94(gap), witnesses_94(static) |
| same_solver_finer_voxel | 5 | 1 | 0 | 5 | 0 | 0 | 0 | gap_near_threshold_5_cells(gap) |
| shared_finest_voxel | 29 | 2 | 0 | 0 | 0 | 0 | 0 | static_50_cells(static) |
| shared_geometry_independent_q2 | 10 | 2 | 1 | 4 | 1 | 0 | 1 | finite_cell_v1b_gap(gap), finite_cell_v1b_static(static) |
| shared_voxel_independent_fe | 3 | 1 | 0 | 3 | 0 | 0 | 0 | dolfinx_8_gap(gap) |
| strictly_finer_voxel | 21 | 3 | 3 | 0 | 3 | 0 | 0 | static_50_cells(static) |
