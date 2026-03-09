# 2026-03-09 Semantic Catalog Update

## Summary
- Replaced anonymous X feature placeholders in `demo_data.py` with a curated semantic feature catalog.
- Added `FeatureCatalogItem` and `build_default_feature_catalog`.
- Refactored `build_default_feature_specs` to select features in a balanced round-robin across `cr/cons/traj/dev/rule`.
- Updated `generate_x_df` to generate feature values by `generator_kind`, `risk_direction`, `missing_profile`, and `drift_profile`.
- Tightened `x_dict.csv` semantics so `desc` contains concrete Chinese business meaning.

## Verification
- Test command: `C:\Users\god_d\.conda\envs\dl_new\python -m pytest -q`
- Result: `20 passed`
- Smoke command: `C:\Users\god_d\.conda\envs\dl_new\python demo_data.py --out data/demo_semantic_smoke --seed 42 --n-x 3000 --months 24 --n-features 40`
- Smoke output verified:
  - `x.csv` first columns remain `PID,ID,app_dt`
  - semantic feature names appear in `x.csv`
  - `x_dict.csv` keeps `feature_name,feature_class,dtype,desc`
  - `y.csv` contract columns remain unchanged

## Files
- `demo_data.py`
- `tests/test_demo_data.py`
- `docs/contracts/Y_X_Xdict_contract.md`
- `docs/diary/2026-02-27_context.md`
- `README.md`
- `TASK.md`
