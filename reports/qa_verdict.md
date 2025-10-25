# DynaLearn QA Verdict
Overall: FAIL

## Checks
- **G1_EWC_penalty_nonzero_shared**: PASS
  - Evidence: {'values': [('task_B', 2.3580879017259803e-05), ('task_C', 3.65271235655958e-05)]}
- **G5_metrics_present_shared**: PASS
- **G5_metrics_present_isolated**: PASS
- **G3_shared_has_forgetting(|BWT|>0)**: PASS
  - Evidence: {'bwt_mean_abs': 42.83565742914237}
- **G3_isolated_near_zero_forgetting**: PASS
  - Evidence: {'bwt_mean_abs': 0.0}
- **G2_adapter_not_created_in_eval_isolated**: PASS
  - Evidence: {'found_adapter_missing': True}
- **G4_FAISS_mix_shared**: FAIL
  - Evidence: {'ratios': [('task_B', 0.46875), ('task_C', 0.46875)]}
- **G4_FAISS_mix_isolated**: FAIL
  - Evidence: {'ratios': [('task_B', 0.46875), ('task_C', 0.46875)]}
- **G6_notebook_contains_run_cell**: PASS
- **G6_readme_modes_and_faiss_doc**: PASS
- **G7_tests_status**: PASS
  - Evidence: {'summary': '........                                                                 [100%]\n============================== warnings summary ===============================\n..\\..\\..\\AppData\\Roaming\\Python\\Python312\\site-packages\\dateutil\\tz\\tz.py:37\n  C:\\Users\\brand\\AppData\\Roaming\\Python\\Python312\\site-packages\\dateutil\\tz\\tz.py:37: DeprecationWarning: datetime.datetime.utcfromtimestamp() is deprecated and scheduled for removal in a future version. Use timezone-aware objects to represent datetimes in UTC: d'}

## Summary
Total checks: 11
Passed: 9
Failed: 2