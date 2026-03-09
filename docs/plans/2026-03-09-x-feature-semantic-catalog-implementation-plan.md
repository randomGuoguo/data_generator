# X Feature Semantic Catalog Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace anonymous/default X feature definitions in `demo_data.py` with a business-semantic feature catalog so `x.csv` column names, `x_dict.csv.desc`, and generation logic are aligned and extensible.

**Architecture:** Keep the existing CLI and output contract unchanged. Introduce a catalog layer above `FeatureSpec`, generate `FeatureSpec` instances from curated semantic definitions, and drive feature selection by balanced sampling across `cr/cons/traj/dev/rule`. Then refactor X generation to use `generator_kind`, `risk_direction`, and profile metadata instead of mostly dtype-only behavior.

**Tech Stack:** Python 3.9+, `numpy`, `polars`, `pytest`.

Reference: @brainstorming validated design in `docs/plans/2026-03-09-x-feature-semantic-catalog-design.md`.

---

### Task 1: Add catalog dataclass and export surface

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing test**

In `tests/test_demo_data.py`, add:

```python
def test_feature_catalog_item_min_fields():
    from demo_data import FeatureCatalogItem

    item = FeatureCatalogItem(
        feature_name="cr_nonbank_apply_cnt_30d",
        feature_class="cr",
        dtype="num",
        desc="近30天非银机构申请次数",
        entity="nonbank",
        metric="apply_cnt",
        window="30d",
        generator_kind="count",
        risk_direction="positive",
        missing_profile="cr_default",
        drift_profile="stable",
    )
    assert item.feature_name == "cr_nonbank_apply_cnt_30d"
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_feature_catalog_item_min_fields`
Expected: FAIL with `ImportError` or `AttributeError` because `FeatureCatalogItem` does not exist.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Add `FeatureCatalogItem` dataclass near `FeatureSpec`
- Add it to `__all__`
- Keep fields as simple strings/literals first; no generation logic yet

```python
@dataclass(frozen=True)
class FeatureCatalogItem:
    feature_name: str
    feature_class: Literal["cr", "cons", "traj", "dev", "rule"]
    dtype: Literal["num", "cat", "bool", "str"]
    desc: str
    entity: str
    metric: str
    window: str
    generator_kind: Literal["count", "amount", "rate", "days", "binary", "level", "cat"]
    risk_direction: Literal["positive", "negative", "mixed", "neutral"]
    missing_profile: str
    drift_profile: str
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_feature_catalog_item_min_fields`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add x feature catalog dataclass"
```

---

### Task 2: Seed the first curated semantic catalog

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing test**

Add:

```python
def test_build_default_feature_catalog_has_all_five_groups():
    from demo_data import build_default_feature_catalog

    catalog = build_default_feature_catalog()
    classes = {item.feature_class for item in catalog}
    assert classes == {"cr", "cons", "traj", "dev", "rule"}
    assert "cr_nonbank_apply_cnt_30d" in {item.feature_name for item in catalog}
    assert "rule_blacklist_hit_30d" in {item.feature_name for item in catalog}
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_build_default_feature_catalog_has_all_five_groups`
Expected: FAIL because `build_default_feature_catalog` does not exist.

**Step 3: Write minimal implementation**

In `demo_data.py`, add `build_default_feature_catalog() -> list[FeatureCatalogItem]` that returns a curated starter set:

- `cr`: 12-20 items
- `cons`: 8-12 items
- `traj`: 8-12 items
- `dev`: 8-12 items
- `rule`: 8-12 items

Each item must use business naming and concrete Chinese `desc`.

Example entries:

```python
FeatureCatalogItem(
    feature_name="cr_nonbank_apply_cnt_30d",
    feature_class="cr",
    dtype="num",
    desc="近30天非银机构申请次数",
    entity="nonbank",
    metric="apply_cnt",
    window="30d",
    generator_kind="count",
    risk_direction="positive",
    missing_profile="cr_default",
    drift_profile="trend",
)
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_build_default_feature_catalog_has_all_five_groups`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add curated x feature semantic catalog"
```

---

### Task 3: Refactor `build_default_feature_specs` to use balanced catalog selection

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing tests**

Add:

```python
def test_build_default_feature_specs_uses_business_names_and_balanced_groups():
    from demo_data import build_default_feature_specs

    specs = build_default_feature_specs(n_features=15)
    names = [s.feature_name for s in specs]
    classes = [s.feature_class for s in specs]

    assert all("_00" not in name for name in names)
    assert len(set(classes)) == 5
    assert max(classes.count(c) for c in set(classes)) - min(classes.count(c) for c in set(classes)) <= 1
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_build_default_feature_specs_uses_business_names_and_balanced_groups`
Expected: FAIL because current builder still emits anonymous/default patterns and is not guaranteed balanced.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Keep public function name `build_default_feature_specs`
- Inside it, call `build_default_feature_catalog`
- Add a helper like `select_catalog_items(catalog, n_features)` that selects items by round-robin across `cr/cons/traj/dev/rule`
- Convert selected catalog items into `FeatureSpec`
- Map catalog metadata into `spec.gen`, for example:

```python
gen={
    "generator_kind": item.generator_kind,
    "risk_direction": item.risk_direction,
    "missing_profile": item.missing_profile,
    "drift": item.drift_profile,
    "entity": item.entity,
    "metric": item.metric,
    "window": item.window,
}
```

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_build_default_feature_specs_uses_business_names_and_balanced_groups`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: build feature specs from balanced semantic catalog"
```

---

### Task 4: Tighten `x_dict` expectations around concrete semantics

**Files:**
- Modify: `tests/test_demo_data.py`
- Modify: `demo_data.py`

**Step 1: Write the failing tests**

Update `test_feature_spec_and_x_dict_schema` or add a new test:

```python
def test_x_dict_desc_is_specific_business_text():
    from demo_data import build_default_feature_specs, require_polars, specs_to_x_dict_df

    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    x_dict = specs_to_x_dict_df(specs, pl=pl)

    descs = x_dict.get_column("desc").to_list()
    assert all("特征" not in d for d in descs)
    assert all("变量" not in d for d in descs)
    assert any("近30天" in d for d in descs)
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_x_dict_desc_is_specific_business_text`
Expected: FAIL because existing descriptions are generic.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Ensure every catalog item `desc` is concrete Chinese business text
- Ensure `specs_to_x_dict_df` remains strict on columns but now exports the new descriptions unchanged
- Do not add extra x_dict columns

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_x_dict_desc_is_specific_business_text`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "test: enforce semantic x_dict descriptions"
```

---

### Task 5: Add generator helpers keyed by `generator_kind`

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing tests**

Add:

```python
def test_count_feature_values_are_non_negative():
    from demo_data import build_base_keys, build_default_feature_specs, generate_x_df, require_polars

    pl = require_polars()
    specs = [s for s in build_default_feature_specs(n_features=40) if s.gen["generator_kind"] == "count"][:3]
    keys = build_base_keys(pl=pl, seed=1, n_x=300, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    for spec in specs:
        vals = [v for v in x.get_column(spec.feature_name).to_list() if v is not None]
        assert min(vals) >= 0
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_count_feature_values_are_non_negative`
Expected: FAIL because current generation path does not cleanly distinguish count semantics.

**Step 3: Write minimal implementation**

In `demo_data.py`, add private helpers for generator kinds:

- `_generate_count_feature(...)`
- `_generate_amount_feature(...)`
- `_generate_rate_feature(...)`
- `_generate_days_feature(...)`
- `_generate_binary_feature(...)`

Then update `generate_x_df` to dispatch on `spec.gen["generator_kind"]`.

Implementation rules:

- `count`: integer, non-negative, optionally zero-inflated
- `amount`: positive-skewed continuous values
- `rate`: bounded values
- `days`: integer values clipped by window
- `binary`: `0/1` with risk-sensitive probability

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_count_feature_values_are_non_negative`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add generator-kind-specific x generation"
```

---

### Task 6: Encode risk direction into X generation

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing tests**

Add:

```python
def test_positive_and_negative_direction_features_follow_risk_order():
    from demo_data import build_base_keys, build_default_feature_specs, generate_x_df, require_polars

    pl = require_polars()
    specs = build_default_feature_specs(n_features=60)
    keys = build_base_keys(pl=pl, seed=11, n_x=2000, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=11, base_keys=keys, feature_specs=specs, drift_strength=0.6)

    hi = x.filter(pl.col("risk_score") >= 0.8)
    lo = x.filter(pl.col("risk_score") <= 0.2)

    assert hi.get_column("cr_nonbank_apply_cnt_30d").mean() > lo.get_column("cr_nonbank_apply_cnt_30d").mean()
    assert hi.get_column("traj_home_city_stay_days_30d").mean() < lo.get_column("traj_home_city_stay_days_30d").mean()
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_positive_and_negative_direction_features_follow_risk_order`
Expected: FAIL because current feature generation does not consistently implement semantic risk direction.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Add a helper like `_apply_risk_direction(base_signal, risk_score, risk_direction)`
- For `positive`, increase expected value with risk
- For `negative`, decrease expected value with risk
- For `mixed`, use weaker or piecewise influence
- For `neutral`, nearly remove risk effect

Use this helper inside each generator-kind branch instead of relying on a single generic formula.

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_positive_and_negative_direction_features_follow_risk_order`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: encode semantic risk direction in x generation"
```

---

### Task 7: Move missingness and drift to profile-driven behavior

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing tests**

Add:

```python
def test_drift_profile_changes_monthly_distribution_for_trend_feature():
    from demo_data import build_base_keys, build_default_feature_specs, generate_x_df, require_polars

    pl = require_polars()
    specs = build_default_feature_specs(n_features=80)
    keys = build_base_keys(pl=pl, seed=5, n_x=3000, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=5, base_keys=keys, feature_specs=specs, drift_strength=0.8)

    early = x.filter(pl.col("month_idx") <= 2).get_column("cr_nonbank_apply_cnt_30d").mean()
    late = x.filter(pl.col("month_idx") >= 20).get_column("cr_nonbank_apply_cnt_30d").mean()
    assert abs(late - early) > 0.05
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_drift_profile_changes_monthly_distribution_for_trend_feature`
Expected: FAIL if drift is still mostly index-position-driven rather than semantic-profile-driven.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Replace index-based drift assignment with catalog `drift_profile`
- Replace ad hoc missing parameters with profile lookup tables, for example:
  - `MISSING_PROFILE_MAP`
  - `DRIFT_PROFILE_MAP`
- Use `feature_class` + profile name to set missing probability and drift intensity

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_drift_profile_changes_monthly_distribution_for_trend_feature`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: drive x missingness and drift from semantic profiles"
```

---

### Task 8: Update validation and meta checks for semantic features

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write the failing tests**

Add:

```python
def test_validate_demo_data_accepts_semantic_feature_specs():
    from demo_data import (
        build_base_keys,
        build_default_feature_specs,
        build_default_source_specs,
        generate_x_df,
        generate_y_df,
        require_polars,
        validate_demo_data,
    )

    pl = require_polars()
    specs = build_default_feature_specs(n_features=50)
    keys = build_base_keys(pl=pl, seed=13, n_x=1500, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=13, base_keys=keys, feature_specs=specs, drift_strength=0.7)
    y = generate_y_df(pl=pl, seed=13, x_df=x, sources=build_default_source_specs(), max_sources_per_x=3, reject_rate=0.08)

    validate_demo_data(pl=pl, x_df=x, y_df=y, feature_specs=specs)
```

**Step 2: Run test to verify it fails**

Run: `python -m pytest -q tests/test_demo_data.py::test_validate_demo_data_accepts_semantic_feature_specs`
Expected: FAIL if validation assumes old drift/default feature behavior.

**Step 3: Write minimal implementation**

In `demo_data.py`:

- Update `validate_demo_data` to detect drift/stable columns from semantic metadata
- Keep existing Y validation unchanged
- Ensure PSI checks use semantic drift tags
- Ensure validation does not assume old anonymous name patterns

**Step 4: Run test to verify it passes**

Run: `python -m pytest -q tests/test_demo_data.py::test_validate_demo_data_accepts_semantic_feature_specs`
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: validate semantic feature catalog outputs"
```

---

### Task 9: Update contract/docs to reflect semantic X naming

**Files:**
- Modify: `docs/contracts/Y_X_Xdict_contract.md`
- Modify: `docs/diary/2026-02-27_context.md`
- Modify: `README.md`

**Step 1: Write the doc changes**

Update docs to clarify:

- X feature names should be business-semantic, not numbered placeholders
- `x_dict.desc` must be concrete Chinese business meaning
- `--n-features` now selects from the semantic catalog using balanced group selection

Suggested snippets:

```md
- 特征列应使用业务化命名，如 `cr_nonbank_apply_cnt_30d`
- 不建议使用 `_001/_002` 这类序号型默认变量名
```

**Step 2: Review docs for consistency**

Check that examples in all three files use the same naming style and do not contradict the generator behavior.

**Step 3: Commit**

```bash
git add docs/contracts/Y_X_Xdict_contract.md docs/diary/2026-02-27_context.md README.md
git commit -m "docs: describe semantic x feature catalog behavior"
```

---

### Task 10: Run full regression and verify CSV outputs still match contract

**Files:**
- Modify: `tests/test_demo_data.py` if any missing regression assertions are discovered
- Verify: `demo_data.py`

**Step 1: Run the full test suite**

Run: `python -m pytest -q`
Expected: PASS

**Step 2: Run a CLI smoke generation**

Run:

```bash
python demo_data.py --out data/demo_semantic_smoke --seed 42 --n-x 3000 --months 24 --n-features 40
```

Expected:

- `data/demo_semantic_smoke/x.csv` exists
- `data/demo_semantic_smoke/y.csv` exists
- `data/demo_semantic_smoke/x_dict.csv` exists
- `data/demo_semantic_smoke/demo_meta.json` exists

**Step 3: Inspect output expectations**

Verify:

- `x.csv` first three columns remain `PID,ID,app_dt`
- semantic feature names appear in `x.csv`
- `x_dict.csv.desc` contains concrete Chinese descriptions
- `y.csv` contract columns remain unchanged

**Step 4: If any regression is found, add the smallest missing test and fix it**

Examples:

- missing balanced selection assertion
- duplicate feature name assertion
- overly generic `desc` assertion

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "test: verify semantic x feature catalog end to end"
```
