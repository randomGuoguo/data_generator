def test_import_demo_data_module():
    import demo_data  # noqa: F401


def test_require_polars_imports():
    from demo_data import require_polars

    pl = require_polars()
    assert hasattr(pl, "DataFrame")


def test_month_sequence_and_app_dt():
    from demo_data import make_app_dt, month_sequence

    months = month_sequence(start_dt=20240301, months=24)
    assert len(months) == 24
    assert months[0] == 202403
    assert months[-1] == 202602
    assert make_app_dt(202403, 1) == 20240301


def test_feature_spec_and_x_dict_schema():
    from demo_data import build_default_feature_specs, require_polars, specs_to_x_dict_df

    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    assert len(specs) == 20
    assert len({s.feature_name for s in specs}) == 20

    x_dict = specs_to_x_dict_df(specs, pl=pl)
    assert x_dict.columns == ["feature_name", "feature_class", "dtype", "desc"]
    assert x_dict.height == 20


def test_build_base_keys_unique():
    from demo_data import build_base_keys, require_polars

    pl = require_polars()
    df = build_base_keys(pl=pl, seed=1, n_x=1000, start_dt=20240301, months=24)
    assert df.height == 1000
    assert df.select(pl.struct(["PID", "ID", "app_dt"]).n_unique()).item() == 1000


def test_generate_x_has_expected_feature_columns():
    from demo_data import (
        build_base_keys,
        build_default_feature_specs,
        generate_x_df,
        require_polars,
    )

    pl = require_polars()
    specs = build_default_feature_specs(n_features=30)
    keys = build_base_keys(pl=pl, seed=1, n_x=500, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    assert x.height == keys.height
    assert set(s.feature_name for s in specs).issubset(set(x.columns))


def test_compute_hit_any_non_null():
    from demo_data import compute_hit, require_polars

    pl = require_polars()
    df = pl.DataFrame({"a": [None, 1], "b": [None, None]})
    hit = compute_hit(pl=pl, df=df, feature_cols=["a", "b"])
    assert hit.to_list() == [0, 1]


def test_compute_hit_treats_empty_string_as_missing():
    from demo_data import compute_hit, require_polars

    pl = require_polars()
    df = pl.DataFrame({"s": ["", "  ", "x", None]})
    hit = compute_hit(pl=pl, df=df, feature_cols=["s"])
    assert hit.to_list() == [0, 0, 1, 0]


def test_generate_y_more_rows_than_x_and_has_ind_and_uncovered():
    from demo_data import (
        build_base_keys,
        build_default_feature_specs,
        build_default_source_specs,
        generate_x_df,
        generate_y_df,
        require_polars,
    )

    pl = require_polars()
    specs = build_default_feature_specs(n_features=20)
    sources = build_default_source_specs()
    keys = build_base_keys(pl=pl, seed=1, n_x=800, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=1, base_keys=keys, feature_specs=specs, drift_strength=0.7)
    y = generate_y_df(pl=pl, seed=1, x_df=x, sources=sources, max_sources_per_x=3, reject_rate=0.08)

    assert y.height > x.height
    assert "ind" in y.columns
    assert set(y["target"].unique().to_list()).issubset({-2, 0, 1})

    x_keys = x.select(["PID", "ID", "app_dt"]).with_columns(pl.lit(1).alias("_in_x"))
    uncovered = (
        y.select(["PID", "ID", "app_dt"])
        .join(x_keys, on=["PID", "ID", "app_dt"], how="left")
        .get_column("_in_x")
        .is_null()
        .sum()
    )
    assert uncovered > 0


def test_validate_demo_data_passes_small():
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
    specs = build_default_feature_specs(n_features=30)
    sources = build_default_source_specs()
    keys = build_base_keys(pl=pl, seed=7, n_x=3000, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=7, base_keys=keys, feature_specs=specs, drift_strength=0.8)
    y = generate_y_df(pl=pl, seed=7, x_df=x, sources=sources, max_sources_per_x=3, reject_rate=0.08)

    validate_demo_data(pl=pl, x_df=x, y_df=y, feature_specs=specs)


def _make_local_tmp_dir():
    from pathlib import Path
    from uuid import uuid4

    d = Path("tests") / "_tmp" / uuid4().hex
    d.mkdir(parents=True, exist_ok=False)
    return d


def test_refuse_overwrite():
    import pytest
    import shutil

    from demo_data import refuse_overwrite

    out = _make_local_tmp_dir()
    try:
        (out / "x.csv").write_text("x", encoding="utf-8")
        with pytest.raises(FileExistsError):
            refuse_overwrite(out_dir=out)
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_write_outputs_writes_expected_files():
    import json
    import shutil

    from demo_data import (
        DemoConfig,
        build_base_keys,
        build_default_feature_specs,
        build_default_source_specs,
        build_demo_meta,
        generate_x_df,
        generate_y_df,
        require_polars,
        specs_to_x_dict_df,
        write_outputs,
    )

    pl = require_polars()
    out_dir = _make_local_tmp_dir()
    specs = build_default_feature_specs(n_features=12)
    keys = build_base_keys(pl=pl, seed=3, n_x=200, start_dt=20240301, months=24)
    x = generate_x_df(pl=pl, seed=3, base_keys=keys, feature_specs=specs, drift_strength=0.6)
    sources = build_default_source_specs()
    y = generate_y_df(pl=pl, seed=3, x_df=x, sources=sources, max_sources_per_x=2, reject_rate=0.1)
    x_dict = specs_to_x_dict_df(specs, pl=pl)

    cfg = DemoConfig(
        out_dir=out_dir,
        seed=3,
        n_x=200,
        start_dt=20240301,
        months=24,
        n_features=12,
        drift_strength=0.6,
        max_sources_per_x=2,
        reject_rate=0.1,
    )
    meta = build_demo_meta(pl=pl, config=cfg, x_df=x, y_df=y, feature_specs=specs)
    try:
        write_outputs(pl=pl, out_dir=out_dir, x_df=x, y_df=y, x_dict_df=x_dict, meta=meta, feature_specs=specs)

        assert (out_dir / "x.csv").exists()
        assert (out_dir / "y.csv").exists()
        assert (out_dir / "x_dict.csv").exists()
        assert (out_dir / "demo_meta.json").exists()

        x2 = pl.read_csv(out_dir / "x.csv")
        assert x2.columns[:3] == ["PID", "ID", "app_dt"]
        assert len(x2.columns) == 3 + len(specs)

        y2 = pl.read_csv(out_dir / "y.csv")
        assert set(["PID", "ID", "app_dt", "target", "Org_class_new", "Org_new", "sample_flag", "channel_new", "ind"]).issubset(
            set(y2.columns)
        )

        meta2 = json.loads((out_dir / "demo_meta.json").read_text(encoding="utf-8"))
        assert "params" in meta2 and "summary" in meta2
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
