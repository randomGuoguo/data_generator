"""
功能描述:
- 生成信贷风控 demo 数据（x/y/x_dict + meta），用于算法 demo 与回归冒烟。

参数:
- 通过 CLI 传入（见 main / parse_args）。

返回值:
- CLI 模式：落盘输出 `x.csv/y.csv/x_dict.csv/demo_meta.json`。

关键规则:
- 数据契约见 `docs/contracts/Y_X_Xdict_contract.md`
- 造数规范见 `docs/plans/2026-02-23-demo-data-design.md`

示例:
- python demo_data.py --out data/demo --seed 42 --n-x 100000 --months 24 --n-features 100

实现说明(<=100字):
- B-lite：FeatureSpec 驱动 x/x_dict，SourceSpec 驱动 y；risk/coverage 控制坏账、缺失与漂移。
"""

from __future__ import annotations


import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np

__all__ = [
    "DemoConfig",
    "FeatureCatalogItem",
    "FeatureSpec",
    "SourceSpec",
    "build_base_keys",
    "build_default_feature_catalog",
    "build_default_feature_specs",
    "build_default_source_specs",
    "build_demo_meta",
    "compute_hit",
    "generate_x_df",
    "generate_y_df",
    "make_app_dt",
    "month_sequence",
    "parse_args",
    "require_polars",
    "refuse_overwrite",
    "specs_to_x_dict_df",
    "write_outputs",
    "validate_demo_data",
]


def require_polars():
    """
    功能描述:
    - 运行时导入 polars；缺失时给出清晰报错（便于 CLI 指引安装）。

    参数:
    - 无

    返回值:
    - (module): polars 模块对象（通常命名为 pl）

    关键规则:
    - 不在模块顶层强依赖 polars，便于只导入/读 docstring

    示例:
    - pl = require_polars()

    实现说明(<=100字):
    - try/except ImportError，缺失时抛 RuntimeError 并提示 pip 安装命令。
    """

    try:
        import polars as pl  # type: ignore
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "缺少依赖 polars；请先安装：python -m pip install polars"
        ) from exc
    return pl


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    功能描述:
    - Sigmoid 映射，把任意实数压到 (0,1) 概率空间。

    参数:
    - x (np.ndarray): 实数数组

    返回值:
    - (np.ndarray): 与 x 同 shape 的概率数组

    关键规则:
    - 使用数值稳定写法，避免 exp 溢出

    示例:
    - p = sigmoid(np.array([0.0, 1.0]))

    实现说明(<=100字):
    - 正负分段计算 exp，拼接结果，避免大正数 exp 溢出。
    """

    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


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


@dataclass(frozen=True)
class FeatureSpec:
    """
    功能描述:
    - 描述一个特征列的 schema（用于生成 x.csv 与导出 x_dict.csv）。

    参数:
    - feature_name (str): 列名（必须唯一）
    - feature_class (str): 变量组（如 cr/cons/traj/dev/rule）
    - dtype (str): num/cat/bool/str
    - desc (str): 中文含义（可空）
    - gen (dict): 生成配置（信号/漂移/缺失等）

    返回值:
    - (FeatureSpec): dataclass 实例

    关键规则:
    - x_dict.csv 只导出最小 4 列：feature_name/feature_class/dtype/desc

    示例:
    - FeatureSpec("cr_a","cr","num","征信特征",{"kind":"num"})

    实现说明(<=100字):
    - 仅承载配置；生成逻辑在 generate_x_df 中实现。
    """

    feature_name: str
    feature_class: str
    dtype: Literal["num", "cat", "bool", "str"]
    desc: str
    gen: dict[str, Any]


@dataclass(frozen=True)
class SourceSpec:
    """
    功能描述:
    - 描述一个 y 来源画像（机构/渠道/口径），用于驱动 y.csv 生成。

    参数:
    - Org_class_new (str): Bank/Rate24/Rate36
    - Org_new (str): 机构
    - channel_new (str): 渠道
    - sample_flag (str): dpd30/dpd60/dpd90
    - weight (float): 采样权重
    - base_hit_range (tuple[float,float]): 目标命中率区间（方向性）
    - base_bad_range (tuple[float,float]): 目标坏账率区间（方向性）

    返回值:
    - (SourceSpec): dataclass 实例

    关键规则:
    - y.csv 必需列见契约；本 spec 只描述来源画像，不做 I/O

    示例:
    - SourceSpec("Bank","A银行","api","dpd30",1.0,(0.6,0.9),(0.01,0.05))

    实现说明(<=100字):
    - 仅承载配置；采样与标签逻辑在 generate_y_df 中实现。
    """

    Org_class_new: Literal["Bank", "Rate24", "Rate36"]
    Org_new: str
    channel_new: str
    sample_flag: Literal["dpd30", "dpd60", "dpd90"]
    weight: float
    base_hit_range: tuple[float, float]
    base_bad_range: tuple[float, float]


@dataclass(frozen=True)
class DemoConfig:
    """
    功能描述:
    - Demo 数据生成配置（CLI 参数的结构化承载）。

    参数:
    - out_dir (Path): 输出目录
    - seed (int): 随机种子
    - n_x (int): x.csv 行数
    - start_dt (int): 起始日 YYYYMMDD
    - months (int): 月份数（默认 24）
    - n_features (int): 特征数（默认 100）
    - drift_strength (float): 漂移强度（0~1）
    - max_sources_per_x (int): 每条 key 最大来源数
    - reject_rate (float): target=-2 比例

    返回值:
    - (DemoConfig): dataclass 实例

    关键规则:
    - 默认值需满足权威规范（2026-02-23）

    示例:
    - DemoConfig(Path('data/demo'),42,1_000,20240301,24,100,0.6,3,0.08)

    实现说明(<=100字):
    - 作为参数容器，便于 main 与测试传递。
    """

    out_dir: Path
    seed: int
    n_x: int
    start_dt: int
    months: int
    n_features: int
    drift_strength: float
    max_sources_per_x: int
    reject_rate: float


def month_sequence(start_dt: int, months: int) -> list[int]:
    """
    功能描述:
    - 从起始日生成连续月份序列（YYYYMM）。

    参数:
    - start_dt (int): YYYYMMDD（只使用 YYYYMM 部分）
    - months (int): 月份数

    返回值:
    - (list[int]): 长度为 months 的 YYYYMM 列表

    关键规则:
    - 仅做简单年月递增（不依赖第三方日期库）

    示例:
    - month_sequence(20240301, 3) == [202403, 202404, 202405]

    实现说明(<=100字):
    - 用 year/month 游标递增，跨年时 month 归 1 且 year+1。
    """

    if months <= 0:
        return []
    y = start_dt // 10000
    m = (start_dt // 100) % 100
    out: list[int] = []
    for _ in range(months):
        out.append(y * 100 + m)
        m += 1
        if m == 13:
            y += 1
            m = 1
    return out


def make_app_dt(app_ym: int, day: int) -> int:
    """
    功能描述:
    - 把 YYYYMM 与 day 拼成 app_dt=YYYYMMDD（int）。

    参数:
    - app_ym (int): YYYYMM
    - day (int): 1~31（demo 默认用 1~28 以保证每月合法）

    返回值:
    - (int): YYYYMMDD

    关键规则:
    - 不校验月份天数（生成阶段通过 day<=28 规避）

    示例:
    - make_app_dt(202403, 1) == 20240301

    实现说明(<=100字):
    - 直接 app_ym*100 + day。
    """

    return app_ym * 100 + int(day)


CATALOG_CLASS_ORDER: tuple[str, ...] = ("cr", "cons", "traj", "dev", "rule")

MISSING_PROFILE_MAP: dict[str, dict[str, float]] = {
    "cr_default": {"mcar": 0.04, "mar": 0.14, "mnar": 0.10},
    "cons_default": {"mcar": 0.05, "mar": 0.12, "mnar": 0.08},
    "traj_default": {"mcar": 0.08, "mar": 0.18, "mnar": 0.06},
    "dev_default": {"mcar": 0.10, "mar": 0.16, "mnar": 0.05},
    "rule_default": {"mcar": 0.02, "mar": 0.05, "mnar": 0.02},
    "cat_default": {"mcar": 0.08, "mar": 0.12, "mnar": 0.04, "empty_str_rate": 0.10},
}

DRIFT_PROFILE_MAP: dict[str, dict[str, float | str]] = {
    "stable": {"kind": "none", "strength": 0.0},
    "trend": {"kind": "trend", "strength": 1.0},
    "mild_trend": {"kind": "trend", "strength": 0.55},
    "seasonal": {"kind": "seasonal", "strength": 0.85},
}


def _window_label(window: str) -> str:
    mapping = {
        "7d": "近7天",
        "30d": "近30天",
        "90d": "近90天",
        "180d": "近180天",
        "12m": "近12个月",
    }
    return mapping.get(window, window)


def _window_days(window: str) -> int:
    if window.endswith("d") and window[:-1].isdigit():
        return int(window[:-1])
    if window.endswith("m") and window[:-1].isdigit():
        return int(window[:-1]) * 30
    return 30


def _expand_catalog_series(
    *,
    feature_class: Literal["cr", "cons", "traj", "dev", "rule"],
    entity: str,
    metric: str,
    windows: Iterable[str],
    dtype: Literal["num", "cat", "bool", "str"],
    desc_template: str,
    generator_kind: Literal["count", "amount", "rate", "days", "binary", "level", "cat"],
    risk_direction: Literal["positive", "negative", "mixed", "neutral"],
    missing_profile: str,
    drift_profile: str,
) -> list[FeatureCatalogItem]:
    return [
        FeatureCatalogItem(
            feature_name=f"{feature_class}_{entity}_{metric}_{window}",
            feature_class=feature_class,
            dtype=dtype,
            desc=desc_template.format(window_label=_window_label(window)),
            entity=entity,
            metric=metric,
            window=window,
            generator_kind=generator_kind,
            risk_direction=risk_direction,
            missing_profile=missing_profile,
            drift_profile=drift_profile,
        )
        for window in windows
    ]


def build_default_feature_catalog() -> list[FeatureCatalogItem]:
    catalog: list[FeatureCatalogItem] = []

    catalog.extend(_expand_catalog_series(feature_class="cr", entity="nonbank", metric="apply_cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}非银机构申请次数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="bank", metric="query_org_cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}银行查询机构数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="mild_trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="query_cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}征信查询次数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="nonbank", metric="apply_org_cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}非银申请机构数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="overdue_cnt", windows=["30d", "90d", "12m"], dtype="num", desc_template="{window_label}历史逾期次数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="max_od_days", windows=["90d", "12m"], dtype="num", desc_template="{window_label}历史最大逾期天数", generator_kind="days", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="credit_amt", windows=["90d", "12m"], dtype="num", desc_template="{window_label}总授信额度", generator_kind="amount", risk_direction="mixed", missing_profile="cr_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="used_credit_amt", windows=["90d", "12m"], dtype="num", desc_template="{window_label}已用授信额度", generator_kind="amount", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="util_rate", windows=["30d", "90d", "12m"], dtype="num", desc_template="{window_label}授信使用率", generator_kind="rate", risk_direction="positive", missing_profile="cr_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="bank", metric="active_loan_acc_cnt", windows=["90d", "12m"], dtype="num", desc_template="{window_label}银行在贷账户数", generator_kind="count", risk_direction="positive", missing_profile="cr_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cr", entity="all", metric="loan_acc_cnt", windows=["90d", "12m"], dtype="num", desc_template="{window_label}在贷账户数", generator_kind="count", risk_direction="mixed", missing_profile="cr_default", drift_profile="stable"))

    catalog.extend(_expand_catalog_series(feature_class="cons", entity="online", metric="spend_amt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}线上消费金额", generator_kind="amount", risk_direction="mixed", missing_profile="cons_default", drift_profile="seasonal"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="offline", metric="spend_amt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}线下消费金额", generator_kind="amount", risk_direction="mixed", missing_profile="cons_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="all", metric="spend_cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}消费笔数", generator_kind="count", risk_direction="mixed", missing_profile="cons_default", drift_profile="seasonal"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="all", metric="avg_ticket_amt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}客单价", generator_kind="amount", risk_direction="mixed", missing_profile="cons_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="all", metric="spend_cv", windows=["90d", "180d", "12m"], dtype="num", desc_template="{window_label}消费波动系数", generator_kind="rate", risk_direction="positive", missing_profile="cons_default", drift_profile="seasonal"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="all", metric="repay_amt_income_ratio", windows=["90d", "180d", "12m"], dtype="num", desc_template="{window_label}还款金额收入比", generator_kind="rate", risk_direction="positive", missing_profile="cons_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="all", metric="refund_cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}退款次数", generator_kind="count", risk_direction="positive", missing_profile="cons_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="installment", metric="order_cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}分期订单数", generator_kind="count", risk_direction="positive", missing_profile="cons_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="merchant", metric="type_level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}高风险商户类型等级", generator_kind="level", risk_direction="positive", missing_profile="cat_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="cons", entity="high_risk_merchant", metric="share", windows=["30d", "90d"], dtype="num", desc_template="{window_label}高风险商户消费占比", generator_kind="rate", risk_direction="positive", missing_profile="cons_default", drift_profile="trend"))

    catalog.extend(_expand_catalog_series(feature_class="traj", entity="home_city", metric="stay_days", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}常住城市停留天数", generator_kind="days", risk_direction="negative", missing_profile="traj_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="city_switch", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}跨城市切换次数", generator_kind="count", risk_direction="positive", missing_profile="traj_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="all", metric="active_days", windows=["7d", "30d", "90d"], dtype="num", desc_template="{window_label}活跃天数", generator_kind="days", risk_direction="negative", missing_profile="traj_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="night_active", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}夜间活跃次数", generator_kind="count", risk_direction="positive", missing_profile="traj_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="cross_region", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}跨区域活动次数", generator_kind="count", risk_direction="positive", missing_profile="traj_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="stay_city", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}停留城市数", generator_kind="count", risk_direction="mixed", missing_profile="traj_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="weekend_out", metric="cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}周末外出次数", generator_kind="count", risk_direction="positive", missing_profile="traj_default", drift_profile="seasonal"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="commute_radius", metric="level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}通勤半径等级", generator_kind="level", risk_direction="positive", missing_profile="cat_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="home_work_consistency", metric="level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}居住工作地一致性等级", generator_kind="level", risk_direction="negative", missing_profile="cat_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="traj", entity="night_travel", metric="days", windows=["30d", "90d"], dtype="num", desc_template="{window_label}夜间出行天数", generator_kind="days", risk_direction="positive", missing_profile="traj_default", drift_profile="trend"))

    catalog.extend(_expand_catalog_series(feature_class="dev", entity="device_share_pid", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}设备关联申请人数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="device", metric="active_days", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}设备活跃天数", generator_kind="days", risk_direction="negative", missing_profile="dev_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="device_change", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}设备更换次数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="linked_mobile", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}设备关联手机号数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="linked_id", metric="cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}设备关联身份证数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="night_login", metric="cnt", windows=["30d", "90d", "180d"], dtype="num", desc_template="{window_label}夜间登录次数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="sim_change", metric="cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}SIM卡更换次数", generator_kind="count", risk_direction="positive", missing_profile="dev_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="device_brand", metric="level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}设备品牌等级", generator_kind="level", risk_direction="mixed", missing_profile="cat_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="os_stability", metric="level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}系统稳定性等级", generator_kind="level", risk_direction="negative", missing_profile="cat_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="dev", entity="rooted", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}高风险设备命中", generator_kind="binary", risk_direction="positive", missing_profile="dev_default", drift_profile="stable"))

    catalog.extend(_expand_catalog_series(feature_class="rule", entity="blacklist", metric="hit", windows=["30d", "90d", "7d"], dtype="bool", desc_template="{window_label}黑名单命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="multi_apply", metric="hit", windows=["30d", "7d", "90d"], dtype="bool", desc_template="{window_label}多头申请命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="id_inconsistent", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}身份证信息不一致命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="mobile_inconsistent", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}手机号信息不一致命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="device_risk", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}设备风险命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="address_risk", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}地址风险命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="fraud_cluster", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}团伙欺诈命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="court_execute", metric="hit", windows=["30d", "90d"], dtype="bool", desc_template="{window_label}被执行人命中", generator_kind="binary", risk_direction="positive", missing_profile="rule_default", drift_profile="stable"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="complaint", metric="cnt", windows=["30d", "90d"], dtype="num", desc_template="{window_label}投诉次数", generator_kind="count", risk_direction="positive", missing_profile="rule_default", drift_profile="trend"))
    catalog.extend(_expand_catalog_series(feature_class="rule", entity="rule_score", metric="level", windows=["30d", "90d"], dtype="cat", desc_template="{window_label}规则评分等级", generator_kind="level", risk_direction="positive", missing_profile="cat_default", drift_profile="trend"))

    names = [item.feature_name for item in catalog]
    if len(set(names)) != len(names):  # pragma: no cover
        raise AssertionError("feature catalog names must be unique")
    return catalog


def select_catalog_items(catalog: list[FeatureCatalogItem], n_features: int) -> list[FeatureCatalogItem]:
    if n_features <= 0:
        return []

    buckets = {feature_class: [item for item in catalog if item.feature_class == feature_class] for feature_class in CATALOG_CLASS_ORDER}
    total = sum(len(items) for items in buckets.values())
    if n_features > total:
        raise ValueError(f"n_features={n_features} exceeds catalog size {total}")

    selected: list[FeatureCatalogItem] = []
    cursors = {feature_class: 0 for feature_class in CATALOG_CLASS_ORDER}
    while len(selected) < n_features:
        progressed = False
        for feature_class in CATALOG_CLASS_ORDER:
            items = buckets[feature_class]
            idx = cursors[feature_class]
            if idx >= len(items) or len(selected) >= n_features:
                continue
            selected.append(items[idx])
            cursors[feature_class] += 1
            progressed = True
        if not progressed:  # pragma: no cover
            break
    if len(selected) != n_features:  # pragma: no cover
        raise AssertionError("failed to select requested number of catalog items")
    return selected


def build_default_feature_specs(n_features: int) -> list[FeatureSpec]:
    if n_features <= 0:
        return []

    items = select_catalog_items(build_default_feature_catalog(), n_features)
    specs = [
        FeatureSpec(
            feature_name=item.feature_name,
            feature_class=item.feature_class,
            dtype=item.dtype,
            desc=item.desc,
            gen={
                "kind": item.generator_kind,
                "generator_kind": item.generator_kind,
                "risk_direction": item.risk_direction,
                "missing_profile": item.missing_profile,
                "drift": item.drift_profile,
                "drift_profile": item.drift_profile,
                "entity": item.entity,
                "metric": item.metric,
                "window": item.window,
            },
        )
        for item in items
    ]
    names = [s.feature_name for s in specs]
    if len(set(names)) != len(names):  # pragma: no cover
        raise AssertionError("feature_name must be unique")
    return specs


def _legacy_build_default_feature_specs(n_features: int) -> list[FeatureSpec]:
    """
    功能描述:
    - 构造一组默认 FeatureSpec（覆盖 cr/cons/traj/dev/rule，多 dtype）。

    参数:
    - n_features (int): 期望特征数

    返回值:
    - (list[FeatureSpec]): 特征配置列表（feature_name 唯一）

    关键规则:
    - 至少包含一组漂移特征（drift != none），用于 PSI 拉开
    - dtype 仅取 num/cat/bool/str

    示例:
    - specs = build_default_feature_specs(10)

    实现说明(<=100字):
    - 按比例分配到 5 个组；每组用递增编号生成列名与 gen 配置。
    """

    if n_features <= 0:
        return []

    # 组内比例（合计约等于 1；rule 用残差兜底）
    cr_n = max(1, int(round(n_features * 0.28)))
    cons_n = max(1, int(round(n_features * 0.24)))
    traj_n = max(1, int(round(n_features * 0.16)))
    dev_n = max(1, int(round(n_features * 0.16)))
    rule_n = max(1, n_features - cr_n - cons_n - traj_n - dev_n)

    # 为保证总数精确：如果四舍五入导致超出，优先从 rule 回收。
    total = cr_n + cons_n + traj_n + dev_n + rule_n
    if total > n_features:
        rule_n = max(1, rule_n - (total - n_features))
    total = cr_n + cons_n + traj_n + dev_n + rule_n
    if total != n_features:
        rule_n = max(1, rule_n + (n_features - total))

    def _num_spec(name: str, cls: str, desc: str, signal: float, drift: str) -> FeatureSpec:
        return FeatureSpec(
            feature_name=name,
            feature_class=cls,
            dtype="num",
            desc=desc,
            gen={
                "kind": "num",
                "signal": float(signal),
                "drift": drift,
                "missing": {"mcar": 0.08, "mar": 0.25, "mnar": 0.10},
            },
        )

    def _count_spec(name: str, cls: str, desc: str, signal: float, drift: str) -> FeatureSpec:
        return FeatureSpec(
            feature_name=name,
            feature_class=cls,
            dtype="num",
            desc=desc,
            gen={
                "kind": "count",
                "signal": float(signal),
                "drift": drift,
                "missing": {"mcar": 0.10, "mar": 0.30, "mnar": 0.10},
            },
        )

    def _bool_spec(name: str, cls: str, desc: str, signal: float, drift: str) -> FeatureSpec:
        return FeatureSpec(
            feature_name=name,
            feature_class=cls,
            dtype="bool",
            desc=desc,
            gen={
                "kind": "bool",
                "signal": float(signal),
                "drift": drift,
                "missing": {"mcar": 0.06, "mar": 0.22, "mnar": 0.08},
            },
        )

    def _cat_spec(name: str, cls: str, desc: str, signal: float, drift: str) -> FeatureSpec:
        return FeatureSpec(
            feature_name=name,
            feature_class=cls,
            dtype="cat",
            desc=desc,
            gen={
                "kind": "cat",
                "signal": float(signal),
                "drift": drift,
                "missing": {"mcar": 0.10, "mar": 0.20, "mnar": 0.05, "empty_str_rate": 0.15},
            },
        )

    def _str_spec(name: str, cls: str, desc: str, signal: float, drift: str) -> FeatureSpec:
        return FeatureSpec(
            feature_name=name,
            feature_class=cls,
            dtype="str",
            desc=desc,
            gen={
                "kind": "str",
                "signal": float(signal),
                "drift": drift,
                "missing": {"mcar": 0.12, "mar": 0.18, "mnar": 0.05, "empty_str_rate": 0.25},
            },
        )

    specs: list[FeatureSpec] = []

    # 规则：前若干列做漂移（trend/seasonal），其余稳定
    def _drift_kind(i: int) -> str:
        if i % 12 == 0:
            return "seasonal"
        if i % 7 == 0:
            return "trend"
        return "none"

    for i in range(cr_n):
        drift = _drift_kind(i)
        if i % 5 == 0:
            specs.append(_count_spec(f"cr_cnt_{i:03d}", "cr", "征信计数类", 0.7, drift))
        else:
            specs.append(_num_spec(f"cr_num_{i:03d}", "cr", "征信数值类", 0.8, drift))

    for i in range(cons_n):
        drift = _drift_kind(100 + i)
        if i % 6 == 0:
            specs.append(_cat_spec(f"cons_cat_{i:03d}", "cons", "消费类别", 0.4, drift))
        else:
            specs.append(_num_spec(f"cons_num_{i:03d}", "cons", "消费数值类", 0.6, drift))

    for i in range(traj_n):
        drift = _drift_kind(200 + i)
        if i % 4 == 0:
            specs.append(_cat_spec(f"traj_cat_{i:03d}", "traj", "轨迹类别", 0.3, drift))
        else:
            specs.append(_num_spec(f"traj_num_{i:03d}", "traj", "轨迹数值类", 0.5, drift))

    for i in range(dev_n):
        drift = _drift_kind(300 + i)
        if i % 7 == 0:
            specs.append(_str_spec(f"dev_str_{i:03d}", "dev", "设备字符串", 0.2, drift))
        elif i % 5 == 0:
            specs.append(_cat_spec(f"dev_cat_{i:03d}", "dev", "设备类别", 0.25, drift))
        else:
            specs.append(_num_spec(f"dev_num_{i:03d}", "dev", "设备数值类", 0.35, drift))

    for i in range(rule_n):
        drift = _drift_kind(400 + i)
        if i % 3 == 0:
            specs.append(_bool_spec(f"rule_hit_{i:03d}", "rule", "规则命中", 0.9, drift))
        else:
            specs.append(_count_spec(f"rule_cnt_{i:03d}", "rule", "规则计数", 0.7, drift))

    # 防御：确保唯一
    names = [s.feature_name for s in specs]
    if len(set(names)) != len(names):  # pragma: no cover
        raise AssertionError("feature_name 必须唯一")
    return specs


def specs_to_x_dict_df(specs: list[FeatureSpec], pl) -> Any:
    """
    功能描述:
    - 把 FeatureSpec 列表导出为 x_dict 的 DataFrame（严格 4 列）。

    参数:
    - specs (list[FeatureSpec]): 特征配置
    - pl (module): polars 模块

    返回值:
    - (pl.DataFrame): 列为 feature_name/feature_class/dtype/desc

    关键规则:
    - 严格遵循契约最小列；不额外输出 is_feature

    示例:
    - x_dict = specs_to_x_dict_df(specs, pl)

    实现说明(<=100字):
    - 直接由 specs 逐行构造 DataFrame。
    """

    rows = [
        {
            "feature_name": s.feature_name,
            "feature_class": s.feature_class,
            "dtype": s.dtype,
            "desc": s.desc,
        }
        for s in specs
    ]
    return pl.DataFrame(rows, schema=["feature_name", "feature_class", "dtype", "desc"])


def build_base_keys(pl, seed: int, n_x: int, start_dt: int, months: int) -> Any:
    """
    功能描述:
    - 生成 x.csv 的主键池（PID/ID/app_dt 唯一）以及辅助列（app_ym/month_idx）。

    参数:
    - pl (module): polars 模块
    - seed (int): 随机种子
    - n_x (int): 样本数
    - start_dt (int): 起始日 YYYYMMDD
    - months (int): 月份数

    返回值:
    - (pl.DataFrame): 至少包含 PID/ID/app_dt/app_ym/month_idx

    关键规则:
    - app_dt 为 int(YYYYMMDD)，默认 day 取 1~28 保证每月合法
    - (PID,ID,app_dt) 必须唯一（本实现用 ID 唯一保证）

    示例:
    - df = build_base_keys(pl, seed=1, n_x=1000, start_dt=20240301, months=24)

    实现说明(<=100字):
    - 用 RNG 采样 month_idx 与 day；ID 自增；PID 由 ID 映射生成。
    """

    if n_x <= 0:
        return pl.DataFrame({"PID": [], "ID": [], "app_dt": [], "app_ym": [], "month_idx": []})

    rng = np.random.default_rng(int(seed))
    months_list = month_sequence(int(start_dt), int(months))
    if not months_list:
        raise ValueError("months 必须 > 0")

    month_idx = rng.integers(0, len(months_list), size=int(n_x), dtype=np.int32)
    app_ym = np.array(months_list, dtype=np.int32)[month_idx]
    day = rng.integers(1, 29, size=int(n_x), dtype=np.int32)
    app_dt = app_ym.astype(np.int64) * 100 + day.astype(np.int64)

    ids = np.arange(1, int(n_x) + 1, dtype=np.int64)
    pid = 10_000_000 + (ids // 3)

    df = pl.DataFrame(
        {
            "PID": pid,
            "ID": ids,
            "app_dt": app_dt,
            "app_ym": app_ym.astype(np.int64),
            "month_idx": month_idx.astype(np.int32),
        }
    )
    n_unique = df.select(pl.struct(["PID", "ID", "app_dt"]).n_unique()).item()
    if int(n_unique) != int(n_x):  # pragma: no cover
        raise AssertionError("主键不唯一")
    return df


def _drift_component(month_idx: np.ndarray, drift: str) -> np.ndarray:
    """
    功能描述:
    - 根据漂移类型生成 [-1,1] 的月度漂移信号。

    参数:
    - month_idx (np.ndarray): 0..months-1 的月份索引
    - drift (str): none/trend/seasonal

    返回值:
    - (np.ndarray): 漂移信号（float）

    关键规则:
    - none 返回全 0

    示例:
    - s = _drift_component(np.array([0,1,2]), "trend")

    实现说明(<=100字):
    - trend 用线性归一化；seasonal 用 sin(2πt/12)。
    """

    if drift == "none":
        return np.zeros_like(month_idx, dtype=float)
    if drift == "trend":
        denom = max(1.0, float(np.max(month_idx)))
        t = month_idx.astype(float) / denom
        return (t - 0.5) * 2.0
    if drift == "seasonal":
        return np.sin(2.0 * math.pi * (month_idx.astype(float) / 12.0))
    return np.zeros_like(month_idx, dtype=float)


def _missing_profile_for(spec: FeatureSpec) -> dict[str, float]:
    fallback = "cat_default" if spec.dtype in ("cat", "str") else "cr_default"
    profile_name = str(spec.gen.get("missing_profile", fallback))
    profile = dict(MISSING_PROFILE_MAP.get(profile_name, MISSING_PROFILE_MAP[fallback]))
    if spec.dtype in ("cat", "str"):
        profile.setdefault("empty_str_rate", 0.10)
    return profile


def _drift_signal_for(month_idx: np.ndarray, drift_profile: str, drift_strength: float) -> np.ndarray:
    profile = DRIFT_PROFILE_MAP.get(drift_profile, DRIFT_PROFILE_MAP["stable"])
    kind = str(profile.get("kind", "none"))
    strength = float(profile.get("strength", 0.0))
    return _drift_component(month_idx, kind) * float(drift_strength) * strength


def _apply_risk_direction(risk_score: np.ndarray, risk_direction: str) -> np.ndarray:
    centered = risk_score - 0.5
    if risk_direction == "positive":
        directed = 0.5 + 1.15 * centered
    elif risk_direction == "negative":
        directed = 0.5 - 1.15 * centered
    elif risk_direction == "mixed":
        directed = 0.5 + 0.30 * centered + 0.05 * np.sin(risk_score * 2.0 * math.pi)
    else:
        directed = 0.5 + 0.08 * centered
    return np.clip(directed, 0.0, 1.0)


def _base_scale_for_metric(metric: str, generator_kind: str) -> float:
    if generator_kind == "amount":
        if "credit" in metric:
            return 45_000.0
        if "ticket" in metric:
            return 220.0
        return 2_400.0
    if generator_kind == "count":
        if "query" in metric:
            return 2.6
        if "apply" in metric:
            return 2.2
        if "overdue" in metric:
            return 0.8
        if "complaint" in metric:
            return 0.4
        return 1.4
    return 1.0


def _categorical_vocab(spec: FeatureSpec) -> list[str]:
    metric = str(spec.gen.get("metric", ""))
    entity = str(spec.gen.get("entity", ""))
    if metric == "type_level":
        return ["餐饮", "出行", "电商", "游戏"]
    if entity == "device_brand":
        return ["旗舰", "主流", "入门", "其他"]
    if entity == "os_stability":
        return ["不稳定", "一般", "稳定", "很稳定"]
    if entity == "rule_score":
        return ["L1", "L2", "L3", "L4"]
    return ["低", "中", "高", "很高"]


def _generate_count_feature(
    rng: np.random.Generator,
    spec: FeatureSpec,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    base_scale = _base_scale_for_metric(str(spec.gen.get("metric", "")), "count")
    lam = base_scale * (0.35 + 2.40 * directed_score) * np.exp(0.18 * drift_signal)
    lam = np.clip(lam, 0.02, 40.0)
    vals = rng.poisson(lam).astype(np.float64)
    zero_prob = np.clip(0.82 - 0.55 * directed_score, 0.05, 0.92)
    vals[rng.random(vals.size) < zero_prob] = 0.0
    return vals


def _generate_amount_feature(
    rng: np.random.Generator,
    spec: FeatureSpec,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    base_scale = _base_scale_for_metric(str(spec.gen.get("metric", "")), "amount")
    mu = math.log(base_scale) + 0.95 * (directed_score - 0.5) + 0.20 * drift_signal
    noise = rng.normal(0.0, 0.45, size=directed_score.size)
    vals = np.exp(mu + noise)
    return np.clip(vals, 0.0, None).astype(np.float64)


def _generate_rate_feature(
    rng: np.random.Generator,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    logit = -0.2 + 3.1 * (directed_score - 0.5) + 0.85 * drift_signal + rng.normal(0.0, 0.30, size=directed_score.size)
    return sigmoid(logit).astype(np.float64)


def _generate_days_feature(
    rng: np.random.Generator,
    spec: FeatureSpec,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    max_days = max(1, _window_days(str(spec.gen.get("window", "30d"))))
    center = max_days * (0.12 + 0.72 * directed_score) + max_days * 0.08 * drift_signal
    noise = rng.normal(0.0, max(1.0, max_days * 0.08), size=directed_score.size)
    vals = np.rint(center + noise)
    return np.clip(vals, 0, max_days).astype(np.float64)


def _generate_binary_feature(
    rng: np.random.Generator,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    prob = np.clip(0.03 + 0.78 * directed_score + 0.08 * drift_signal, 0.01, 0.99)
    return (rng.random(directed_score.size) < prob).astype(np.float64)


def _generate_level_feature(
    spec: FeatureSpec,
    directed_score: np.ndarray,
    drift_signal: np.ndarray,
) -> np.ndarray:
    vocab = np.array(_categorical_vocab(spec), dtype=object)
    score = np.clip(directed_score + 0.10 * drift_signal, 0.0, 1.0)
    idx = np.clip(np.floor(score * len(vocab)).astype(int), 0, len(vocab) - 1)
    return vocab[idx]


def generate_x_df(
    pl,
    seed: int,
    base_keys: Any,
    feature_specs: list[FeatureSpec],
    drift_strength: float,
) -> Any:
    if base_keys.height == 0:
        return base_keys

    n = int(base_keys.height)
    rng = np.random.default_rng(int(seed))

    month_idx = base_keys.get_column("month_idx").to_numpy()
    trend = _drift_component(month_idx, "trend")
    seasonal = _drift_component(month_idx, "seasonal")

    risk_base_raw = rng.normal(0.0, 1.0, size=n)
    risk_month = 0.7 * trend + 0.4 * seasonal
    risk_score = sigmoid(risk_base_raw + risk_month)
    risk_base_score = sigmoid(risk_base_raw)

    cov_base_raw = rng.normal(0.0, 1.0, size=n) - 0.6 * (risk_base_score - 0.5)
    coverage_score = sigmoid(cov_base_raw)

    x_df = base_keys.with_columns(
        [
            pl.Series("risk_score", risk_score.astype(np.float64)),
            pl.Series("coverage_score", coverage_score.astype(np.float64)),
        ]
    )

    feature_series: list[Any] = []
    for spec in feature_specs:
        kind = str(spec.gen.get("generator_kind", spec.gen.get("kind", "amount")))
        drift_profile = str(spec.gen.get("drift_profile", spec.gen.get("drift", "stable")))
        risk_direction = str(spec.gen.get("risk_direction", "neutral"))
        missing = _missing_profile_for(spec)
        mcar = float(missing.get("mcar", 0.05))
        mar = float(missing.get("mar", 0.0))
        mnar = float(missing.get("mnar", 0.0))
        empty_str_rate = float(missing.get("empty_str_rate", 0.0))

        drift_sig = _drift_signal_for(month_idx, drift_profile, drift_strength)
        risk_for_feature = risk_score if np.any(np.abs(drift_sig) > 1e-12) else risk_base_score
        directed_score = _apply_risk_direction(risk_for_feature, risk_direction)

        p_miss = np.clip(mcar + mar * (1.0 - coverage_score) + mnar * risk_for_feature, 0.0, 0.95)
        miss_mask = rng.random(n) < p_miss

        if kind == "count":
            vals = _generate_count_feature(rng, spec, directed_score, drift_sig)
            vals[miss_mask] = np.nan
            feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None))
            continue

        if kind == "amount":
            vals = _generate_amount_feature(rng, spec, directed_score, drift_sig)
            vals[miss_mask] = np.nan
            feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None))
            continue

        if kind == "rate":
            vals = _generate_rate_feature(rng, directed_score, drift_sig)
            vals[miss_mask] = np.nan
            feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None))
            continue

        if kind == "days":
            vals = _generate_days_feature(rng, spec, directed_score, drift_sig)
            vals[miss_mask] = np.nan
            feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None))
            continue

        if kind == "binary":
            vals = _generate_binary_feature(rng, directed_score, drift_sig)
            vals[miss_mask] = np.nan
            feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None).cast(pl.Int8))
            continue

        if kind in {"level", "cat"}:
            out = _generate_level_feature(spec, directed_score, drift_sig).astype(object)
            if empty_str_rate > 0:
                empty_mask = miss_mask & (rng.random(n) < empty_str_rate)
                out[empty_mask] = ""
                out[miss_mask & ~empty_mask] = None
            else:
                out[miss_mask] = None
            feature_series.append(pl.Series(spec.feature_name, out.tolist()))
            continue

        vals = _generate_amount_feature(rng, spec, directed_score, drift_sig)
        vals[miss_mask] = np.nan
        feature_series.append(pl.Series(spec.feature_name, vals).fill_nan(None))

    return x_df.hstack(feature_series)


def _legacy_generate_x_df(
    pl,
    seed: int,
    base_keys: Any,
    feature_specs: list[FeatureSpec],
    drift_strength: float,
) -> Any:
    """
    功能描述:
    - 基于 base_keys 与 FeatureSpec 生成 x 数据（含潜变量风险/覆盖分数）。

    参数:
    - pl (module): polars 模块
    - seed (int): 随机种子
    - base_keys (pl.DataFrame): 至少含 app_ym/month_idx
    - feature_specs (list[FeatureSpec]): 特征配置
    - drift_strength (float): 漂移强度（0~1）

    返回值:
    - (pl.DataFrame): base_keys + risk_score/coverage_score + feature columns

    关键规则:
    - 缺失机制：MCAR + MAR(coverage_score) + MNAR(risk_score)
    - 至少一部分特征有月度漂移（用于 PSI）

    示例:
    - x = generate_x_df(pl, 1, keys, specs, drift_strength=0.6)

    实现说明(<=100字):
    - 先生成 risk/coverage，再逐列用 numpy 造值并转为 polars Series 追加到 DataFrame。
    """

    if base_keys.height == 0:
        return base_keys

    n = int(base_keys.height)
    rng = np.random.default_rng(int(seed))

    month_idx = base_keys.get_column("month_idx").to_numpy()
    trend = _drift_component(month_idx, "trend")
    seasonal = _drift_component(month_idx, "seasonal")

    # 两段潜变量：base 与 month effect 分离，便于构造“稳定特征 vs 漂移特征”的 PSI 差异
    risk_base_raw = rng.normal(0.0, 1.0, size=n)
    risk_month = 0.7 * trend + 0.4 * seasonal
    risk_score = sigmoid(risk_base_raw + risk_month)
    risk_base_score = sigmoid(risk_base_raw)

    cov_base_raw = rng.normal(0.0, 1.0, size=n) - 0.6 * (risk_base_score - 0.5)
    coverage_score = sigmoid(cov_base_raw)

    x_df = base_keys.with_columns(
        [
            pl.Series("risk_score", risk_score.astype(np.float64)),
            pl.Series("coverage_score", coverage_score.astype(np.float64)),
        ]
    )

    feature_series: list[Any] = []
    for spec in feature_specs:
        kind = str(spec.gen.get("kind", "num"))
        signal = float(spec.gen.get("signal", 0.0))
        drift = str(spec.gen.get("drift", "none"))
        missing = dict(spec.gen.get("missing", {}))
        mcar = float(missing.get("mcar", 0.05))
        mar = float(missing.get("mar", 0.0))
        mnar = float(missing.get("mnar", 0.0))
        empty_str_rate = float(missing.get("empty_str_rate", 0.0))

        drift_sig = _drift_component(month_idx, drift) * float(drift_strength)

        # 稳定特征：用 risk_base_score；漂移特征：用 risk_score（含 month effect）
        risk_for_feature = risk_score if drift != "none" else risk_base_score

        p_miss = mcar + mar * (1.0 - coverage_score) + mnar * risk_for_feature
        p_miss = np.clip(p_miss, 0.0, 0.95)
        miss_mask = rng.random(n) < p_miss

        if kind == "count":
            lam = np.exp(-0.2 + 1.6 * signal * (risk_for_feature - 0.4) + 0.8 * drift_sig)
            lam = np.clip(lam, 0.05, 30.0)
            vals_i = rng.poisson(lam).astype(np.float64)
            vals_i[miss_mask] = np.nan
            s = pl.Series(spec.feature_name, vals_i).fill_nan(None)
            feature_series.append(s)
            continue

        if kind == "bool":
            logit = -0.5 + 4.0 * signal * (risk_for_feature - 0.5) + 1.2 * drift_sig
            p = sigmoid(logit)
            vals_b = (rng.random(n) < p).astype(np.float64)
            vals_b[miss_mask] = np.nan
            s = pl.Series(spec.feature_name, vals_b).fill_nan(None).cast(pl.Int8)
            feature_series.append(s)
            continue

        if kind == "cat":
            score = risk_for_feature + 0.3 * signal * rng.normal(0.0, 1.0, size=n) + 0.15 * drift_sig
            score = np.clip(score, 0.0, 1.0)
            bins = np.array([0.2, 0.4, 0.6, 0.8])
            idx = np.digitize(score, bins, right=False)
            cats = np.array(["A", "B", "C", "D", "E"], dtype=object)[idx]
            out = cats.astype(object)
            if empty_str_rate > 0:
                empty_mask = miss_mask & (rng.random(n) < empty_str_rate)
                out[empty_mask] = ""
                out[miss_mask & ~empty_mask] = None
            else:
                out[miss_mask] = None
            s = pl.Series(spec.feature_name, out.tolist())
            feature_series.append(s)
            continue

        if kind == "str":
            vocab = np.array(["android", "ios", "huawei", "xiaomi", "oppo", "vivo"], dtype=object)
            choice = rng.integers(0, len(vocab), size=n)
            out = vocab[choice].astype(object)
            if empty_str_rate > 0:
                empty_mask = miss_mask & (rng.random(n) < empty_str_rate)
                out[empty_mask] = ""
                out[miss_mask & ~empty_mask] = None
            else:
                out[miss_mask] = None
            s = pl.Series(spec.feature_name, out.tolist())
            feature_series.append(s)
            continue

        # 默认 num
        base = rng.normal(0.0, 1.0, size=n)
        vals = base + (signal * 3.0) * (risk_for_feature - 0.5) + 0.9 * drift_sig
        vals = vals * (1.0 + 0.25 * signal)
        vals[miss_mask] = np.nan
        s = pl.Series(spec.feature_name, vals.astype(np.float64)).fill_nan(None)
        feature_series.append(s)

    return x_df.hstack(feature_series)


def compute_hit(pl, df: Any, feature_cols: list[str]) -> Any:
    """
    功能描述:
    - 按契约计算 hit：可用特征集合任意一列非空则 hit=1，否则 0。

    参数:
    - pl (module): polars 模块
    - df (pl.DataFrame): 输入数据
    - feature_cols (list[str]): 可用特征列集合

    返回值:
    - (pl.Series): hit（int 0/1）

    关键规则:
    - 空字符串 "" 视为空
    - 只要有任意列满足“非空”即命中

    示例:
    - hit = compute_hit(pl, x_df, feature_cols)

    实现说明(<=100字):
    - 基于 schema 判断字符串列需 strip 后判断非空；最后用 any_horizontal 汇总。
    """

    if not feature_cols:
        return pl.Series("hit", np.zeros(df.height, dtype=np.int8))

    exprs = []
    schema = df.schema
    for c in feature_cols:
        dt = schema.get(c)
        if dt == pl.String:
            exprs.append(pl.col(c).is_not_null() & (pl.col(c).str.strip_chars() != ""))
        else:
            exprs.append(pl.col(c).is_not_null())
    hit_expr = pl.any_horizontal(exprs).cast(pl.Int8).alias("hit")
    return df.select(hit_expr).get_column("hit")


def build_default_source_specs() -> list[SourceSpec]:
    """
    功能描述:
    - 构造一组默认 SourceSpec（覆盖 Bank/Rate24/Rate36 + dpd30/60/90）。

    参数:
    - 无

    返回值:
    - (list[SourceSpec]): 来源画像列表

    关键规则:
    - hit/bad 方向性遵循权威规范区间：
      - Bank：命中高、坏账低
      - Rate36：命中低、坏账高
    - sample_flag 对坏账率单调：dpd90 > dpd60 > dpd30

    示例:
    - sources = build_default_source_specs()

    实现说明(<=100字):
    - 组合机构/渠道/口径笛卡尔积生成；区间按 Org_class+sample_flag 映射。
    """

    hit_ranges: dict[str, tuple[float, float]] = {
        "Bank": (0.60, 0.90),
        "Rate24": (0.40, 0.70),
        "Rate36": (0.20, 0.50),
    }
    bad_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "Bank": {"dpd30": (0.01, 0.03), "dpd60": (0.02, 0.04), "dpd90": (0.03, 0.05)},
        "Rate24": {"dpd30": (0.03, 0.06), "dpd60": (0.05, 0.08), "dpd90": (0.07, 0.10)},
        "Rate36": {"dpd30": (0.08, 0.12), "dpd60": (0.11, 0.16), "dpd90": (0.14, 0.20)},
    }

    orgs = {
        "Bank": ["微众银行", "百信银行"],
        "Rate24": ["零钱罐", "分期乐"],
        "Rate36": ["拍拍贷", "美团月付"],
    }
    channels = {
        "Bank": ["api", "京东白条"],
        "Rate24": ["api", "小程序"],
        "Rate36": ["api", "h5"],
    }
    sample_flags: list[Literal["dpd30", "dpd60", "dpd90"]] = ["dpd30", "dpd60", "dpd90"]
    sample_flag_weight = {"dpd30": 1.0, "dpd60": 0.8, "dpd90": 0.6}

    sources: list[SourceSpec] = []
    for cls in ["Bank", "Rate24", "Rate36"]:
        for org in orgs[cls]:
            for ch in channels[cls]:
                for sf in sample_flags:
                    sources.append(
                        SourceSpec(
                            Org_class_new=cls,  # type: ignore[arg-type]
                            Org_new=org,
                            channel_new=ch,
                            sample_flag=sf,
                            weight=float(sample_flag_weight[sf]),
                            base_hit_range=hit_ranges[cls],
                            base_bad_range=bad_ranges[cls][sf],
                        )
                    )
    return sources


def _infer_feature_cols_from_x(x_df: Any) -> list[str]:
    """
    功能描述:
    - 从 x_df 列名推断“可用特征集合”（按前缀匹配）。

    参数:
    - x_df (pl.DataFrame): x 数据

    返回值:
    - (list[str]): 认为是特征列的列名列表

    关键规则:
    - 仅匹配默认前缀：cr_/cons_/traj_/dev_/rule_

    示例:
    - cols = _infer_feature_cols_from_x(x_df)

    实现说明(<=100字):
    - 逐列 startswith 判断，返回顺序与 x_df.columns 一致。
    """

    prefixes = ("cr_", "cons_", "traj_", "dev_", "rule_")
    return [c for c in x_df.columns if c.startswith(prefixes)]


def generate_y_df(
    pl,
    seed: int,
    x_df: Any,
    sources: list[SourceSpec],
    max_sources_per_x: int,
    reject_rate: float,
) -> Any:
    """
    功能描述:
    - 生成 y.csv：同 key 允许 1:N，且额外生成一部分无法 join 到 x 的记录（覆盖不足模拟）。

    参数:
    - pl (module): polars 模块
    - seed (int): 随机种子
    - x_df (pl.DataFrame): x 数据（需含 PID/ID/app_dt/month_idx/risk_score）
    - sources (list[SourceSpec]): 来源画像集合
    - max_sources_per_x (int): 每条 x key 的来源条数上限（>=1）
    - reject_rate (float): target=-2 占比

    返回值:
    - (pl.DataFrame): y 数据（包含 ind 派生列）

    关键规则:
    - target ∈ {-2,0,1}
    - ind = Org_new + '#' + sample_flag + '#' + channel_new
    - 必须存在一部分 y key 无法 join 到 x

    示例:
    - y = generate_y_df(pl, 1, x, sources, max_sources_per_x=3, reject_rate=0.08)

    实现说明(<=100字):
    - 先用 np.repeat 扩展 x key 生成 covered y；再按 Org_class 命中目标补充 uncovered y。
    """

    if x_df.height == 0:
        return pl.DataFrame()
    if max_sources_per_x <= 0:
        raise ValueError("max_sources_per_x 必须 >= 1")
    if not sources:
        raise ValueError("sources 不能为空")

    rng = np.random.default_rng(int(seed) + 7)

    # covered: 对每条 x key 采样 1..K 个来源
    n_x = int(x_df.height)
    k = rng.integers(1, int(max_sources_per_x) + 1, size=n_x, dtype=np.int16)
    row_idx = np.repeat(np.arange(n_x, dtype=np.int64), k.astype(np.int64))
    n_cov = int(row_idx.size)

    pid_x = x_df.get_column("PID").to_numpy()
    id_x = x_df.get_column("ID").to_numpy()
    app_dt_x = x_df.get_column("app_dt").to_numpy()
    month_idx_x = x_df.get_column("month_idx").to_numpy()
    risk_x = x_df.get_column("risk_score").to_numpy()

    feature_cols = _infer_feature_cols_from_x(x_df)
    x_hit = compute_hit(pl=pl, df=x_df, feature_cols=feature_cols).to_numpy()

    pid = pid_x[row_idx]
    ids = id_x[row_idx]
    app_dt = app_dt_x[row_idx]
    month_idx = month_idx_x[row_idx]
    risk = risk_x[row_idx]
    hit_cov = x_hit[row_idx]

    weights = np.array([max(0.0, float(s.weight)) for s in sources], dtype=float)
    if weights.sum() <= 0:
        weights[:] = 1.0
    p_src = weights / weights.sum()
    src_idx = rng.choice(len(sources), size=n_cov, replace=True, p=p_src)

    src_cls = np.array([s.Org_class_new for s in sources], dtype=object)[src_idx]
    src_org = np.array([s.Org_new for s in sources], dtype=object)[src_idx]
    src_ch = np.array([s.channel_new for s in sources], dtype=object)[src_idx]
    src_sf = np.array([s.sample_flag for s in sources], dtype=object)[src_idx]
    bad_mid = np.array([(s.base_bad_range[0] + s.base_bad_range[1]) / 2.0 for s in sources], dtype=float)[src_idx]

    trend = _drift_component(month_idx, "trend")
    seasonal = _drift_component(month_idx, "seasonal")
    bad_month = 0.012 * trend + 0.008 * seasonal

    reject_mask = rng.random(n_cov) < float(reject_rate)
    target = np.zeros(n_cov, dtype=np.int8)
    target[reject_mask] = -2

    non_reject = ~reject_mask
    p_bad = bad_mid[non_reject] + 0.18 * (risk[non_reject] - 0.5) + bad_month[non_reject]
    p_bad = np.clip(p_bad, 0.001, 0.60)
    target[non_reject] = (rng.random(non_reject.sum()) < p_bad).astype(np.int8)

    cov_df = pl.DataFrame(
        {
            "PID": pid,
            "ID": ids,
            "app_dt": app_dt,
            "target": target.astype(np.int16),
            "Org_class_new": src_cls,
            "Org_new": src_org,
            "channel_new": src_ch,
            "sample_flag": src_sf,
            "month_idx": month_idx.astype(np.int16),
            "_hit_cov": hit_cov.astype(np.int8),
        }
    ).with_columns((pl.col("app_dt") // 100).cast(pl.Int32).alias("app_ym"))
    cov_df = cov_df.with_columns(
        (
            pl.col("Org_new")
            + pl.lit("#")
            + pl.col("sample_flag")
            + pl.lit("#")
            + pl.col("channel_new")
        ).alias("ind")
    )

    # uncovered: 按 Org_class 目标 hit_rate 补齐覆盖不足
    class_target_hit = {"Bank": 0.75, "Rate24": 0.55, "Rate36": 0.35}
    uncovered_parts: list[Any] = []

    max_x_id = int(x_df.get_column("ID").max())
    next_id = max_x_id + 1

    cov_nonrej = cov_df.filter(pl.col("target").is_in([0, 1]))
    for cls, h_target in class_target_hit.items():
        sub = cov_nonrej.filter(pl.col("Org_class_new") == cls)
        if sub.height == 0:
            continue
        s_hit = float(sub.get_column("_hit_cov").sum())
        c = float(sub.height)
        if h_target <= 0:
            continue
        u_nonrej = max(0, int(math.ceil(s_hit / h_target - c)))
        u_total = int(math.ceil(u_nonrej / max(1e-6, 1.0 - float(reject_rate))))
        if u_total <= 0:
            continue

        idx_pool = [i for i, s in enumerate(sources) if s.Org_class_new == cls]
        if not idx_pool:
            continue
        w_pool = np.array([weights[i] for i in idx_pool], dtype=float)
        if w_pool.sum() <= 0:
            w_pool[:] = 1.0
        p_pool = w_pool / w_pool.sum()

        src_u_idx = rng.choice(idx_pool, size=u_total, replace=True, p=p_pool)
        u_cls = np.array([sources[i].Org_class_new for i in src_u_idx], dtype=object)
        u_org = np.array([sources[i].Org_new for i in src_u_idx], dtype=object)
        u_ch = np.array([sources[i].channel_new for i in src_u_idx], dtype=object)
        u_sf = np.array([sources[i].sample_flag for i in src_u_idx], dtype=object)
        u_bad_mid = np.array(
            [(sources[i].base_bad_range[0] + sources[i].base_bad_range[1]) / 2.0 for i in src_u_idx],
            dtype=float,
        )

        u_ids = np.arange(next_id, next_id + u_total, dtype=np.int64)
        next_id += u_total
        u_pid = 10_000_000 + (u_ids // 3)

        # app_dt：按 x 覆盖的 months 随机
        months_n = int(x_df.get_column("month_idx").max()) + 1 if "month_idx" in x_df.columns else 24
        months_list = month_sequence(int(x_df.get_column("app_dt").min()), months_n)
        u_midx = rng.integers(0, len(months_list), size=u_total, dtype=np.int16)
        u_app_ym = np.array(months_list, dtype=np.int32)[u_midx]
        u_day = rng.integers(1, 29, size=u_total, dtype=np.int16)
        u_app_dt = u_app_ym.astype(np.int64) * 100 + u_day.astype(np.int64)

        u_trend = _drift_component(u_midx.astype(np.int32), "trend")
        u_seasonal = _drift_component(u_midx.astype(np.int32), "seasonal")
        u_bad_month = 0.012 * u_trend + 0.008 * u_seasonal
        pseudo_risk = rng.random(u_total)

        u_reject = rng.random(u_total) < float(reject_rate)
        u_target = np.zeros(u_total, dtype=np.int8)
        u_target[u_reject] = -2
        nr = ~u_reject
        u_p_bad = u_bad_mid[nr] + 0.10 * (pseudo_risk[nr] - 0.5) + u_bad_month[nr]
        u_p_bad = np.clip(u_p_bad, 0.001, 0.70)
        u_target[nr] = (rng.random(nr.sum()) < u_p_bad).astype(np.int8)

        u_df = pl.DataFrame(
            {
                "PID": u_pid,
                "ID": u_ids,
                "app_dt": u_app_dt,
                "target": u_target.astype(np.int16),
                "Org_class_new": u_cls,
                "Org_new": u_org,
                "channel_new": u_ch,
                "sample_flag": u_sf,
                "month_idx": u_midx.astype(np.int16),
                "_hit_cov": np.zeros(u_total, dtype=np.int8),
                "app_ym": (u_app_dt // 100).astype(np.int32),
                "ind": [f"{o}#{sf}#{ch}" for o, sf, ch in zip(u_org, u_sf, u_ch)],
            }
        )
        uncovered_parts.append(u_df)

    y_df = pl.concat([cov_df] + uncovered_parts, how="vertical") if uncovered_parts else cov_df
    return y_df


def _psi_numeric(baseline: np.ndarray, compare: np.ndarray, n_bins: int = 10) -> float:
    """
    功能描述:
    - 计算 numeric PSI（含缺失作为额外 bucket）。

    参数:
    - baseline (np.ndarray): 基准期数值（float；nan 视为缺失）
    - compare (np.ndarray): 对比期数值（float；nan 视为缺失）
    - n_bins (int): 分箱数

    返回值:
    - (float): PSI 值

    关键规则:
    - bucket 比例加 epsilon，避免 log(0)
    - baseline 分位点切分（稳健）

    示例:
    - psi = _psi_numeric(np.array([1,2,np.nan]), np.array([2,3,np.nan]))

    实现说明(<=100字):
    - 基于 baseline 分位点做分箱；统计 bucket 占比并套 PSI 公式求和。
    """

    base = np.asarray(baseline, dtype=float)
    comp = np.asarray(compare, dtype=float)
    if base.size == 0 or comp.size == 0:
        return 0.0

    base_nm = base[~np.isnan(base)]
    comp_nm = comp[~np.isnan(comp)]
    if base_nm.size < 50 or comp_nm.size < 50:
        return 0.0

    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]
    edges = np.quantile(base_nm, qs)
    edges = np.unique(edges)
    if edges.size == 0:
        return 0.0

    def _props(x: np.ndarray) -> np.ndarray:
        miss = np.isnan(x)
        nm = x[~miss]
        bucket = np.digitize(nm, edges, right=False)
        counts = np.bincount(bucket, minlength=int(edges.size) + 1).astype(float)
        counts = np.concatenate([counts, [float(miss.sum())]])
        return counts / float(x.size)

    p = _props(base)
    q = _props(comp)

    eps = 1e-6
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum((p - q) * np.log(p / q)))


def validate_demo_data(
    pl,
    x_df: Any,
    y_df: Any,
    x_dict_cols: list[str] | None = None,
    feature_specs: list[FeatureSpec] | None = None,
) -> None:
    """
    功能描述:
    - 对生成结果做最小自检断言（失败即抛 AssertionError）。

    参数:
    - pl (module): polars 模块
    - x_df (pl.DataFrame): x 数据
    - y_df (pl.DataFrame): y 数据
    - x_dict_cols (list[str], default=None): x_dict 中的 feature_name 列表
    - feature_specs (list[FeatureSpec], default=None): 可选，提供 drift 信息以增强 PSI 校验

    返回值:
    - None

    关键规则:
    - 断言参考 `docs/plans/2026-02-23-demo-data-design.md` 的验收断言
    - 统计口径：hit_rate / bad_rate 均只用 target∈{0,1}

    示例:
    - validate_demo_data(pl, x_df, y_df, x_dict_cols=[...])

    实现说明(<=100字):
    - 用 polars 做唯一性/覆盖/分组统计；PSI 用 numpy 计算并比较漂移与稳定特征。
    """

    keys = ["PID", "ID", "app_dt"]
    assert x_df.height > 0
    assert y_df.height > 0

    x_unique = x_df.select(pl.struct(keys).n_unique()).item()
    assert int(x_unique) == int(x_df.height), "x.csv 主键不唯一"

    assert int(y_df.height) > int(x_df.height), "y.csv 行数必须 > x.csv"
    y_unique = y_df.select(pl.struct(keys).n_unique()).item()
    assert int(y_unique) < int(y_df.height), "y.csv 必须存在 1:N（至少一个 key 重复）"

    x_keys = x_df.select(keys).with_columns(pl.lit(1).alias("_in_x"))
    y_join = y_df.select(keys).join(x_keys, on=keys, how="left")
    uncovered = int(y_join.get_column("_in_x").is_null().sum())
    assert uncovered > 0, "y.csv 必须存在一部分无法 join 到 x.csv 的记录"

    target_vals = set(y_df.get_column("target").unique().to_list())
    assert target_vals.issubset({-2, 0, 1}), f"target 取值异常: {sorted(target_vals)}"

    # hit 口径：y join x_hit（未 join 视为 0）
    if feature_specs is not None:
        feature_cols = [s.feature_name for s in feature_specs if s.feature_name in x_df.columns]
        drift_cols = [
            s.feature_name
            for s in feature_specs
            if str(s.gen.get("drift_profile", s.gen.get("drift", "stable"))) != "stable"
        ]
        stable_cols = [
            s.feature_name
            for s in feature_specs
            if str(s.gen.get("drift_profile", s.gen.get("drift", "stable"))) == "stable"
        ]
    else:
        feature_cols = [c for c in (x_dict_cols or []) if c in x_df.columns]
        drift_cols = []
        stable_cols = []
    if not feature_cols:
        feature_cols = _infer_feature_cols_from_x(x_df)

    x_hit = compute_hit(pl=pl, df=x_df, feature_cols=feature_cols).alias("hit")
    x_hit_df = x_df.select(keys).with_columns(x_hit)
    y_h = y_df.join(x_hit_df, on=keys, how="left").with_columns(pl.col("hit").fill_null(0))

    y01 = y_h.filter(pl.col("target").is_in([0, 1]))
    grp = (
        y01.group_by("Org_class_new")
        .agg(
            pl.col("hit").mean().alias("hit_rate"),
            pl.col("target").mean().alias("bad_rate"),
            pl.len().alias("n"),
        )
        .sort("Org_class_new")
    )
    by_cls = {r["Org_class_new"]: r for r in grp.to_dicts()}
    if {"Bank", "Rate36"}.issubset(by_cls):
        assert by_cls["Bank"]["hit_rate"] > by_cls["Rate36"]["hit_rate"], "Bank hit_rate 应高于 Rate36"
        assert by_cls["Bank"]["bad_rate"] < by_cls["Rate36"]["bad_rate"], "Bank bad_rate 应低于 Rate36"

    sf_grp = (
        y01.group_by("sample_flag")
        .agg(pl.col("target").mean().alias("bad_rate"))
        .to_dicts()
    )
    by_sf = {r["sample_flag"]: float(r["bad_rate"]) for r in sf_grp}
    if {"dpd30", "dpd60", "dpd90"}.issubset(by_sf):
        assert by_sf["dpd90"] > by_sf["dpd60"] > by_sf["dpd30"], "sample_flag 坏账率单调应成立"

    # PSI：漂移特征应显著大于稳定特征（若有 specs 信息）
    if "month_idx" in x_df.columns:
        base = x_df.filter(pl.col("month_idx") < 6)
        comp = x_df.filter(pl.col("month_idx") >= 18)

        def _psi_for_cols(cols: list[str], k: int) -> list[float]:
            out: list[float] = []
            for c in cols:
                if c not in x_df.columns:
                    continue
                dt = x_df.schema.get(c)
                if dt not in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8):
                    continue
                b = base.get_column(c).to_numpy()
                d = comp.get_column(c).to_numpy()
                out.append(_psi_numeric(b, d, n_bins=10))
                if len(out) >= k:
                    break
            return out

        drift_psis = _psi_for_cols(drift_cols, k=3) if drift_cols else []
        stable_psis = _psi_for_cols(stable_cols, k=3) if stable_cols else []
        if drift_psis and stable_psis:
            assert float(np.nanmedian(drift_psis)) > float(np.nanmedian(stable_psis)), "漂移特征 PSI 应高于稳定特征"
        elif drift_psis:
            assert max(drift_psis) > 0.05, "至少一个漂移特征 PSI 应显著"


def build_demo_meta(
    pl,
    config: DemoConfig,
    x_df: Any,
    y_df: Any,
    feature_specs: list[FeatureSpec],
) -> dict[str, Any]:
    """
    功能描述:
    - 构造 demo_meta.json 内容：参数 + 关键汇总 + 分组指标 + PSI 摘要。

    参数:
    - pl (module): polars 模块
    - config (DemoConfig): 生成参数
    - x_df (pl.DataFrame): x 数据（含 month_idx/app_ym）
    - y_df (pl.DataFrame): y 数据（含 app_ym）
    - feature_specs (list[FeatureSpec]): 特征配置（用于 drift/stable 选择）

    返回值:
    - (dict): 可 JSON 序列化的 meta 字典

    关键规则:
    - 汇总口径与 validate_demo_data 一致：hit_rate/bad_rate 用 target∈{0,1}
    - PSI 仅做摘要（不追求非常精确）

    示例:
    - meta = build_demo_meta(pl, cfg, x, y, specs)

    实现说明(<=100字):
    - polars 聚合生成统计表；PSI 对比前 6 月 vs 后 6 月并输出 top 特征。
    """

    keys = ["PID", "ID", "app_dt"]
    feature_cols = [s.feature_name for s in feature_specs if s.feature_name in x_df.columns]

    x_unique = int(x_df.select(pl.struct(keys).n_unique()).item())
    y_unique = int(y_df.select(pl.struct(keys).n_unique()).item())

    x_keys = x_df.select(keys).with_columns(pl.lit(1).alias("_in_x"))
    uncovered = int(y_df.select(keys).join(x_keys, on=keys, how="left").get_column("_in_x").is_null().sum())

    x_hit = compute_hit(pl=pl, df=x_df, feature_cols=feature_cols).alias("hit")
    y_h = y_df.join(x_df.select(keys).with_columns(x_hit), on=keys, how="left").with_columns(pl.col("hit").fill_null(0))
    y01 = y_h.filter(pl.col("target").is_in([0, 1]))

    by_org = (
        y01.group_by("Org_class_new")
        .agg(
            pl.col("hit").mean().alias("hit_rate"),
            pl.col("target").mean().alias("bad_rate"),
            pl.len().alias("n"),
        )
        .sort("Org_class_new")
    )
    by_sf = (
        y01.group_by("sample_flag")
        .agg(pl.col("target").mean().alias("bad_rate"), pl.len().alias("n"))
        .sort("sample_flag")
    )
    by_month = (
        y01.group_by(["app_ym", "Org_class_new"])
        .agg(pl.col("hit").mean().alias("hit_rate"), pl.col("target").mean().alias("bad_rate"), pl.len().alias("n"))
        .sort(["app_ym", "Org_class_new"])
    )

    drift_cols = [
        s.feature_name
        for s in feature_specs
        if s.dtype in ("num", "bool") and str(s.gen.get("drift_profile", s.gen.get("drift", "stable"))) != "stable"
    ]
    stable_cols = [
        s.feature_name
        for s in feature_specs
        if s.dtype in ("num", "bool") and str(s.gen.get("drift_profile", s.gen.get("drift", "stable"))) == "stable"
    ]

    psi_rows: list[dict[str, Any]] = []
    if "month_idx" in x_df.columns:
        base = x_df.filter(pl.col("month_idx") < 6)
        comp = x_df.filter(pl.col("month_idx") >= max(0, int(config.months) - 6))

        def _psi_one(col: str) -> float:
            b = base.get_column(col).to_numpy()
            d = comp.get_column(col).to_numpy()
            return _psi_numeric(b, d, n_bins=10)

        for col in drift_cols[:10]:
            if col in x_df.columns:
                psi_rows.append({"feature_name": col, "psi": _psi_one(col), "kind": "drift"})
        for col in stable_cols[:10]:
            if col in x_df.columns:
                psi_rows.append({"feature_name": col, "psi": _psi_one(col), "kind": "stable"})
        psi_rows.sort(key=lambda r: float(r["psi"]), reverse=True)

    meta = {
        "params": {
            "seed": int(config.seed),
            "n_x": int(config.n_x),
            "start_dt": int(config.start_dt),
            "months": int(config.months),
            "n_features": int(config.n_features),
            "drift_strength": float(config.drift_strength),
            "max_sources_per_x": int(config.max_sources_per_x),
            "reject_rate": float(config.reject_rate),
        },
        "summary": {
            "x_rows": int(x_df.height),
            "x_unique_keys": x_unique,
            "y_rows": int(y_df.height),
            "y_unique_keys": y_unique,
            "uncovered_y_rows": uncovered,
        },
        "rates_by_org_class": by_org.to_dicts(),
        "rates_by_sample_flag": by_sf.to_dicts(),
        "rates_by_month_org_class": by_month.to_dicts(),
        "psi_samples": psi_rows[:20],
        "feature_groups": (
            pl.DataFrame(
                {
                    "feature_class": [s.feature_class for s in feature_specs],
                    "dtype": [s.dtype for s in feature_specs],
                }
            )
            .group_by(["feature_class", "dtype"])
            .agg(pl.len().alias("n"))
            .sort(["feature_class", "dtype"])
            .to_dicts()
        ),
        "contract_ref": "docs/contracts/Y_X_Xdict_contract.md",
        "design_ref": "docs/plans/2026-03-09-x-feature-semantic-catalog-design.md",
        "generated_at": None,
    }
    return meta


def refuse_overwrite(out_dir: Path) -> None:
    """
    功能描述:
    - 按约定拒绝覆盖已有输出文件（避免误覆盖）。

    参数:
    - out_dir (Path): 输出目录

    返回值:
    - None

    关键规则:
    - 若 out_dir 下任一目标文件已存在则抛 FileExistsError
    - 目标文件：x.csv/y.csv/x_dict.csv/demo_meta.json

    示例:
    - refuse_overwrite(Path("data/demo"))

    实现说明(<=100字):
    - 逐个检查 Path.exists()，命中即抛异常。
    """

    targets = ["x.csv", "y.csv", "x_dict.csv", "demo_meta.json"]
    for name in targets:
        p = out_dir / name
        if p.exists():
            raise FileExistsError(f"输出文件已存在，拒绝覆盖：{p}")


def write_outputs(
    pl,
    out_dir: Path,
    x_df: Any,
    y_df: Any,
    x_dict_df: Any,
    meta: dict[str, Any],
    feature_specs: list[FeatureSpec],
) -> None:
    """
    功能描述:
    - 把 x/y/x_dict/meta 落盘到 out_dir。

    参数:
    - pl (module): polars 模块
    - out_dir (Path): 输出目录
    - x_df (pl.DataFrame): x 数据（可含内部列）
    - y_df (pl.DataFrame): y 数据（可含内部列）
    - x_dict_df (pl.DataFrame): x_dict（严格 4 列）
    - meta (dict): demo_meta.json 内容
    - feature_specs (list[FeatureSpec]): 特征配置（用于选择 x 输出列）

    返回值:
    - None

    关键规则:
    - 输出编码 UTF-8 with BOM（Windows 友好）
    - x.csv 输出列：PID/ID/app_dt + feature_cols（不输出 risk_score 等内部列）
    - y.csv 输出列：PID/ID/app_dt/target/Org_class_new/Org_new/sample_flag/channel_new/ind

    示例:
    - write_outputs(pl, Path("data/demo"), x, y, x_dict, meta, specs)

    实现说明(<=100字):
    - mkdir 后用 polars.write_csv 写 3 个 csv；meta 用 json.dump 写文件。
    """

    out_dir.mkdir(parents=True, exist_ok=True)

    x_cols = ["PID", "ID", "app_dt"] + [s.feature_name for s in feature_specs if s.feature_name in x_df.columns]
    y_cols = [
        "PID",
        "ID",
        "app_dt",
        "target",
        "Org_class_new",
        "Org_new",
        "sample_flag",
        "channel_new",
        "ind",
    ]

    x_out = x_df.select([c for c in x_cols if c in x_df.columns])
    y_out = y_df.select([c for c in y_cols if c in y_df.columns])

    x_out.write_csv(out_dir / "x.csv", include_bom=True)
    y_out.write_csv(out_dir / "y.csv", include_bom=True)
    x_dict_df.write_csv(out_dir / "x_dict.csv", include_bom=True)

    with (out_dir / "demo_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args(argv: list[str] | None = None) -> DemoConfig:
    """
    功能描述:
    - 解析 CLI 参数并返回 DemoConfig。

    参数:
    - argv (list[str] | None): 传入的参数列表；None 表示读 sys.argv

    返回值:
    - (DemoConfig): 结构化配置

    关键规则:
    - 默认值遵循 `docs/plans/2026-02-23-demo-data-design.md`

    示例:
    - cfg = parse_args(["--out","data/demo","--n-x","1000"])

    实现说明(<=100字):
    - argparse 解析；类型转换后构造 DemoConfig。
    """

    p = argparse.ArgumentParser(description="Generate demo credit risk data (x/y/x_dict).")
    p.add_argument("--out", default="data/demo", help="output directory (default: data/demo)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-x", type=int, default=100_000)
    p.add_argument("--start-dt", type=int, default=20240301)
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--n-features", type=int, default=100)
    p.add_argument("--drift-strength", type=float, default=0.6)
    p.add_argument("--max-sources-per-x", type=int, default=3)
    p.add_argument("--reject-rate", type=float, default=0.08)

    a = p.parse_args(argv)
    return DemoConfig(
        out_dir=Path(a.out),
        seed=int(a.seed),
        n_x=int(a.n_x),
        start_dt=int(a.start_dt),
        months=int(a.months),
        n_features=int(a.n_features),
        drift_strength=float(a.drift_strength),
        max_sources_per_x=int(a.max_sources_per_x),
        reject_rate=float(a.reject_rate),
    )


def main(argv: list[str] | None = None) -> int:
    """
    功能描述:
    - CLI 入口：生成数据、自检、落盘。

    参数:
    - argv (list[str] | None): 参数列表；None 表示读 sys.argv

    返回值:
    - (int): 进程退出码（0=成功，1=失败）

    关键规则:
    - 若输出文件已存在则失败退出（不覆盖）
    - 自检失败（validate_demo_data）则失败退出

    示例:
    - python demo_data.py --out data/demo --seed 42

    实现说明(<=100字):
    - 组装 specs/sources，生成 x/y/x_dict/meta；validate 后写文件。
    """

    cfg = parse_args(argv)
    pl = require_polars()

    refuse_overwrite(cfg.out_dir)

    feature_specs = build_default_feature_specs(cfg.n_features)
    x_dict_df = specs_to_x_dict_df(feature_specs, pl=pl)

    base_keys = build_base_keys(pl=pl, seed=cfg.seed, n_x=cfg.n_x, start_dt=cfg.start_dt, months=cfg.months)
    x_df = generate_x_df(pl=pl, seed=cfg.seed, base_keys=base_keys, feature_specs=feature_specs, drift_strength=cfg.drift_strength)

    sources = build_default_source_specs()
    y_df = generate_y_df(
        pl=pl,
        seed=cfg.seed,
        x_df=x_df,
        sources=sources,
        max_sources_per_x=cfg.max_sources_per_x,
        reject_rate=cfg.reject_rate,
    )

    validate_demo_data(pl=pl, x_df=x_df, y_df=y_df, feature_specs=feature_specs)
    meta = build_demo_meta(pl=pl, config=cfg, x_df=x_df, y_df=y_df, feature_specs=feature_specs)
    write_outputs(pl=pl, out_dir=cfg.out_dir, x_df=x_df, y_df=y_df, x_dict_df=x_dict_df, meta=meta, feature_specs=feature_specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
