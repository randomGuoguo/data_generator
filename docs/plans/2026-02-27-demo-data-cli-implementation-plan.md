# Demo Data CLI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a single-file CLI `demo_data.py` that generates reproducible `x.csv/y.csv/x_dict.csv` demo data (plus `demo_meta.json`) following `docs/contracts/Y_X_Xdict_contract.md` and `docs/plans/2026-02-23-demo-data-design.md`.

**Architecture:** Implement a schema-driven generator (B-lite): `FeatureSpec` drives `x.csv` + `x_dict.csv`; `SourceSpec` drives `y.csv`. Generate latent `risk_score/coverage_score` to control bad_rate, hit_rate, drift, and missingness. Add internal self-check assertions and pytest smoke tests on small datasets.

**Tech Stack:** Python 3.11, `numpy`, `polars` (preferred dataframe engine), `pytest`.

---

### Task 1: Add minimal project files

**Files:**
- Create: `demo_data.py`
- Create: `tests/test_demo_data.py`

**Step 1: Write failing smoke test for module import**

In `tests/test_demo_data.py`:

```python
def test_import_demo_data_module():
    import demo_data  # noqa: F401
```

**Step 2: Run test to verify it fails**

Run: `pytest -q`  
Expected: FAIL with `ModuleNotFoundError: No module named 'demo_data'`

**Step 3: Write minimal implementation**

Create `demo_data.py` with an empty file (or a minimal `__all__ = []`).

**Step 4: Run tests to verify it passes**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

Run:

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add demo_data module skeleton"
```

Note: If this folder is not a git repo, run `git init` first (or skip commit).

---

### Task 2: Add dependency guard + version printing (polars optional check)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test for dependency error message**

```python
def test_requires_polars_message():
    import importlib
    demo_data = importlib.import_module("demo_data")
    assert hasattr(demo_data, "require_polars")
```

**Step 2: Run test to verify it fails**

Run: `pytest -q`  
Expected: FAIL (missing `require_polars`)

**Step 3: Implement minimal dependency helper**

In `demo_data.py`, add:

- `def require_polars() -> "module": ...` that imports polars and raises a clear `RuntimeError` if missing, with install hint: `python -m pip install polars`.

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS (test only checks function exists)

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add polars dependency guard"
```

---

### Task 3: Define core dataclasses (schema)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test for schema objects**

```python
def test_feature_spec_min_fields():
    from demo_data import FeatureSpec
    spec = FeatureSpec(feature_name="cr_a", feature_class="cr", dtype="num", desc="x", gen={})
    assert spec.feature_name == "cr_a"
```

**Step 2: Run test to verify it fails**

Run: `pytest -q`  
Expected: FAIL (FeatureSpec not defined)

**Step 3: Implement minimal dataclasses**

In `demo_data.py` define:

- `@dataclass(frozen=True) class FeatureSpec: feature_name, feature_class, dtype, desc, gen`
- `@dataclass(frozen=True) class SourceSpec: Org_class_new, Org_new, channel_new, sample_flag, weight, base_hit_range, base_bad_range`
- `@dataclass(frozen=True) class DemoConfig: out_dir, seed, n_x, start_dt, months, n_features, drift_strength, max_sources_per_x, reject_rate`

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add config and schema dataclasses"
```

---

### Task 4: Implement date utilities (YYYYMMDD / months)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing tests**

```python
def test_month_sequence_len_24():
    from demo_data import month_sequence
    months = month_sequence(start_dt=20240301, months=24)
    assert len(months) == 24
    assert months[0] == 202403

def test_make_app_dt_in_month():
    from demo_data import make_app_dt
    assert 20240301 <= make_app_dt(app_ym=202403, day=1) <= 20240331
```

**Step 2: Run tests to verify fail**

Run: `pytest -q`  
Expected: FAIL (functions not defined)

**Step 3: Implement utilities**

In `demo_data.py` implement:

- `month_sequence(start_dt:int, months:int) -> list[int]` returning `YYYYMM`
- `make_app_dt(app_ym:int, day:int) -> int`
- `split_ymd(app_dt:int) -> tuple[int,int,int]` (if helpful)

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add date helpers"
```

---

### Task 5: Build default FeatureSpec list and export x_dict.csv

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test for x_dict schema**

```python
def test_build_x_dict_schema():
    from demo_data import build_default_feature_specs, specs_to_x_dict_df, require_polars
    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    x_dict = specs_to_x_dict_df(specs, pl=pl)
    assert x_dict.columns == ["feature_name", "feature_class", "dtype", "desc"]
    assert x_dict.height == 20
```

**Step 2: Run tests to verify fail**

Run: `pytest -q`  
Expected: FAIL (functions not defined; may also fail if polars not installed)

**Step 3: Implement feature spec builder + x_dict exporter**

In `demo_data.py` implement:

- `build_default_feature_specs(n_features:int) -> list[FeatureSpec]` that creates mixed groups with prefixes:
  - `cr_*`, `cons_*`, `traj_*`, `dev_*`, `rule_*`
- `specs_to_x_dict_df(specs, pl) -> pl.DataFrame` with 4 columns only

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS (after installing polars if needed)

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add default feature specs and x_dict export"
```

---

### Task 6: Generate base_keys + latent scores

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing tests**

```python
def test_build_base_keys_unique():
    from demo_data import build_base_keys, require_polars
    pl = require_polars()
    df = build_base_keys(pl=pl, seed=1, n_x=1000, start_dt=20240301, months=24)
    assert df.height == 1000
    assert df.select(pl.struct(["PID", "ID", "app_dt"]).n_unique()).item() == 1000
```

**Step 2: Run tests to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement base key generator**

In `demo_data.py` implement:

- `build_base_keys(pl, seed:int, n_x:int, start_dt:int, months:int) -> pl.DataFrame`
- Add columns: `PID:int`, `ID:int`, `app_dt:int`, `app_ym:int`
- Use `numpy.random.Generator(seed)` for determinism

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add base key generation"
```

---

### Task 7: Implement feature generation engine (dtype + missing + drift)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing tests (small)**

```python
def test_generate_x_has_expected_feature_columns():
    from demo_data import (
        build_default_feature_specs,
        build_base_keys,
        generate_x_df,
        require_polars,
    )
    pl = require_polars()
    specs = build_default_feature_specs(n_features=30)
    keys = build_base_keys(pl=pl, seed=1, n_x=200, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    assert set([s.feature_name for s in specs]).issubset(set(x.columns))
```

**Step 2: Run tests to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement `generate_x_df`**

In `demo_data.py` implement:

- `generate_x_df(pl, seed:int, base_keys:pl.DataFrame, feature_specs:list[FeatureSpec], drift_strength:float) -> pl.DataFrame`
- Generate latent `risk_score` and `coverage_score` columns (float 0..1)
- For each feature spec:
  - create values by dtype (`num/cat/bool/str`)
  - apply drift using `app_ym` (trend/seasonal) for a subset
  - apply missingness (MCAR + MAR + MNAR) → set nulls

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add x feature generation engine"
```

---

### Task 8: Implement hit calculation (contract definition)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test**

```python
def test_compute_hit_any_non_null():
    from demo_data import compute_hit, require_polars
    pl = require_polars()
    df = pl.DataFrame({"a": [None, 1], "b": [None, None]})
    hit = compute_hit(pl=pl, df=df, feature_cols=["a", "b"])
    assert hit.to_list() == [0, 1]
```

**Step 2: Run test to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement compute_hit**

In `demo_data.py` implement:

- `compute_hit(pl, df:pl.DataFrame, feature_cols:list[str]) -> pl.Series`
- Treat `""` as empty (count as missing)

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add hit calculation"
```

---

### Task 9: Implement default SourceSpec list and Y generation (covered + uncovered)

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing tests**

```python
def test_generate_y_more_rows_than_x_and_has_ind():
    from demo_data import (
        build_default_feature_specs,
        build_default_source_specs,
        build_base_keys,
        generate_x_df,
        generate_y_df,
        require_polars,
    )
    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    sources = build_default_source_specs()
    keys = build_base_keys(pl=pl, seed=1, n_x=500, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    y = generate_y_df(
        pl=pl,
        seed=1,
        x_df=x,
        sources=sources,
        max_sources_per_x=3,
        reject_rate=0.08,
    )
    assert y.height > x.height
    assert "ind" in y.columns
    assert set(y["target"].unique().to_list()).issubset({-2, 0, 1})
```

**Step 2: Run test to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement source specs + generate_y_df**

In `demo_data.py` implement:

- `build_default_source_specs() -> list[SourceSpec]` covering:
  - `Org_class_new ∈ {Bank, Rate24, Rate36}`
  - `sample_flag ∈ {dpd30, dpd60, dpd90}`
  - several `Org_new` and `channel_new`
  - directionality ranges per class (Bank high hit/low bad; Rate36 low hit/high bad)
- `generate_y_df(...) -> pl.DataFrame`:
  - produce covered rows by sampling 1..K sources per x key
  - add uncovered rows with keys not in x (join miss)
  - compute `target` with reject first then 0/1 sampling
  - add `ind`

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add y generation with sources and ind"
```

---

### Task 10: Implement meta summary + self-check assertions

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test for self-check**

```python
def test_validate_demo_data_passes_small():
    from demo_data import (
        build_default_feature_specs,
        build_default_source_specs,
        build_base_keys,
        generate_x_df,
        generate_y_df,
        validate_demo_data,
        require_polars,
    )
    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    sources = build_default_source_specs()
    keys = build_base_keys(pl=pl, seed=1, n_x=800, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    y = generate_y_df(pl=pl, seed=1, x_df=x, sources=sources, max_sources_per_x=3, reject_rate=0.08)
    validate_demo_data(pl=pl, x_df=x, y_df=y, x_dict_cols=[s.feature_name for s in specs])
```

**Step 2: Run test to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement validate + meta builder**

In `demo_data.py` implement:

- `validate_demo_data(pl, x_df, y_df, x_dict_cols) -> None` raising `AssertionError` with clear messages:
  1. x unique key
  2. y > x and 1:N exists
  3. uncovered exists (y keys not in x)
  4. target only in {-2,0,1}
  5. org_class directionality (hit/bad) roughly holds (use ranges)
  6. drift feature PSI > stable PSI (compute on a few designated features)
- `build_demo_meta(...) -> dict` containing parameters + summaries

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add meta summary and validation"
```

---

### Task 11: Implement CSV/JSON writing + safe no-overwrite behavior

**Files:**
- Modify: `demo_data.py`
- Test: `tests/test_demo_data.py`

**Step 1: Write failing test for no-overwrite**

```python
def test_refuse_overwrite(tmp_path):
    from demo_data import refuse_overwrite
    out = tmp_path / "demo"
    out.mkdir()
    (out / "x.csv").write_text("x")
    try:
        refuse_overwrite(out_dir=out)
    except FileExistsError:
        pass
    else:
        raise AssertionError("expected FileExistsError")
```

**Step 2: Run test to verify fail**

Run: `pytest -q`  
Expected: FAIL

**Step 3: Implement output helpers**

In `demo_data.py` implement:

- `refuse_overwrite(out_dir:Path) -> None` checking the 4 filenames and raising `FileExistsError`
- `write_outputs(out_dir, x_df, y_df, x_dict_df, meta_dict) -> None`:
  - create directory
  - write `x.csv/y.csv/x_dict.csv` via polars
  - write `demo_meta.json` via stdlib `json`

**Step 4: Run tests**

Run: `pytest -q`  
Expected: PASS

**Step 5: Commit**

```bash
git add demo_data.py tests/test_demo_data.py
git commit -m "feat: add output writing with overwrite protection"
```

---

### Task 12: Implement CLI entrypoint

**Files:**
- Modify: `demo_data.py`
- (Optional) Test: `tests/test_demo_data.py`

**Step 1: Add argparse-based CLI**

In `demo_data.py` implement:

- `def parse_args(argv:list[str] | None) -> DemoConfig`
- `def main(argv:list[str] | None = None) -> int`
- `if __name__ == "__main__": raise SystemExit(main())`

**Step 2: (Optional) Add a CLI smoke test**

Run via subprocess with small `--n-x 1000` writing into `tmp_path`.

**Step 3: Manual run**

Run:

```bash
python demo_data.py --out data/demo --seed 42 --n-x 100000 --months 24 --n-features 100
```

Expected:

- `data/demo/x.csv` exists and has ~100k rows
- `data/demo/y.csv` exists and has >x rows
- `data/demo/x_dict.csv` exists and has 100 rows
- `data/demo/demo_meta.json` exists and includes validation summaries

**Step 4: Commit**

```bash
git add demo_data.py
git commit -m "feat: add demo data generator CLI"
```

---

### Task 13: Document usage (README-lite)

**Files:**
- Modify: `TASK.md` (optional) or create: `docs/plans/2026-02-27-demo-data-cli-usage.md`

**Step 1: Add quickstart**

Include:

- install: `python -m pip install polars`
- run command
- explain output files and key columns

**Step 2: Commit**

```bash
git add TASK.md docs/plans/2026-02-27-demo-data-cli-usage.md
git commit -m "docs: add demo data CLI usage"
```

