# Demo Data CLI 生成器设计（V1, B-lite）

日期：2026-02-27  
作者：Codex（与用户共创）

## 目标

实现一个单文件 CLI：`python demo_data.py ...`，自动生成一套**可复现**的模拟信贷风控 demo 数据，用于：

- pipeline 端到端冒烟与回归
- 指标口径（坏账率/击中率/IV/PSI 等）可视化演示

输出文件固定为 4 个：

- `x.csv`：特征表（主键唯一）
- `y.csv`：标签/样本表（允许同 key 1:N）
- `x_dict.csv`：特征字典（必选；定义“可用特征集合”）
- `demo_meta.json`：记录参数 + 关键汇总 + 自检结果（便于回归）

## 权威约定（必须遵循）

- 数据契约：`docs/contracts/Y_X_Xdict_contract.md`
- 造数规范：`docs/plans/2026-02-23-demo-data-design.md`

关键口径摘录（以契约为准）：

- 主键：`(PID, ID, app_dt)`，其中 `app_dt:int(YYYYMMDD)`
- `y.csv.target ∈ {-2,0,1}`，`-2=拒绝样本`
- 可用特征集合：`x_dict.csv.feature_name` 与 `x.csv` 列名交集
- `hit`：对每个样本，若可用特征集合中任意一列非空（空字符串也视为空），则 `hit=1`，否则 `hit=0`
- `hit_rate`：对 `target ∈ {0,1}` 的样本分组后 `mean(hit)`

## 非目标（V1 不做）

- 不追求“真实业务数据分布”，只追求方向性与可解释性满足 demo/回归
- 不支持外部 schema 文件（JSON/YAML）驱动（V1 schema 内置在代码里）
- 不做包发布/安装脚手架（单文件即可）

## CLI 设计

命令：`python demo_data.py`

核心参数（默认值参考 2026-02-23 规范）：

- `--out`：输出目录（默认 `data/demo/`）
- `--seed`：随机种子（默认 42）
- `--n-x`：`x.csv` 行数（默认 100000）
- `--start-dt`：起始日（默认 `20240301`）
- `--months`：月份数（默认 24）
- `--n-features`：特征数（默认 100，包含多组前缀）
- `--drift-strength`：漂移强度（默认 0.6）
- `--max-sources-per-x`：每条 X key 对应的 y 来源数上限（默认 3）
- `--reject-rate`：`target=-2` 占比（默认 0.08）

覆盖策略（避免误覆盖）：若 `--out` 下已存在任一同名文件（`x.csv/y.csv/x_dict.csv/demo_meta.json`），直接报错退出（exit!=0）。

## Schema（B-lite，内置配置驱动）

### FeatureSpec（驱动 x.csv 与 x_dict.csv）

用一个内置列表定义每个特征：

- `feature_name`：列名（如 `cr_query_cnt_6m`）
- `feature_class`：`cr/cons/traj/dev/rule`
- `dtype`：`num/cat/bool/str`
- `desc`：中文含义（可空）
- `gen`：生成配置（如：与 `risk_score` 的相关强度、漂移类型、缺失机制）

`x_dict.csv` 严格输出 4 列：`feature_name, feature_class, dtype, desc`（不额外加 `is_feature`）。

### SourceSpec（驱动 y.csv）

用一个内置列表定义来源画像：

- `Org_class_new`：`Bank/Rate24/Rate36`
- `Org_new`、`channel_new`、`sample_flag`（`dpd30/60/90`）
- `weight`：来源采样权重
- `base_hit_range`、`base_bad_range`：方向性区间（随月份可做趋势/季节性微调）

并输出派生列：

- `ind = Org_new + '#' + sample_flag + '#' + channel_new`

## 生成逻辑（核心数据流）

### 1) 时间与主键池（X keys）

- 构造 24 个月的 `app_ym` 序列（`YYYYMM`），并为每条样本生成合法 `app_dt`（默认 day=1~28）。
- 生成 `n_x` 条唯一 `(PID,ID,app_dt)`：
  - `ID` 用自增保证唯一性
  - `PID` 可用可复现的哈希/映射得到（用于模拟“同 PID 多 ID”也可做扩展）

### 2) 潜变量

对每条 key 生成：

- `risk_score`：0~1，包含个体差异 + 月度趋势/季节性（用于坏账与特征信号）
- `coverage_score`：0~1（用于缺失/覆盖控制，可与月份弱相关）

### 3) 生成 x.csv（FeatureSpec 驱动）

按 `FeatureSpec` 逐列生成，覆盖：

- 不同相关强度（形成不同 IV）
- 缺失机制：MCAR + MAR(coverage_score) + MNAR(risk_score)
- 漂移：至少一组特征开启漂移（趋势/季节性），用于 PSI 拉开
- 规则类：`rule_*` 稀疏二值/计数

生成阶段计算 `x_hit`（不强制输出到 x.csv）：按契约“任一可用特征非空则 hit=1”。

### 4) 生成 y.csv（SourceSpec 驱动）

两段式：

1. 覆盖内（covered）：对每条 X key 采样 1..K 个来源，生成 1:N 的 y 记录，确保 `|y| > |x|`。
2. 覆盖外（uncovered）：额外生成一批 y key（不在 x 中），模拟“覆盖不足”，使总体 hit_rate 可落在预期区间。

`target` 生成：

- 先按 `reject_rate` 采样 `-2`
- 否则按 `(来源画像 base_bad + sample_flag 单调影响 + 月份效应 + risk_score)` 得到坏账概率，再采样 `0/1`

### 5) demo_meta.json 与自检

写入：

- 参数（seed、n_x、months、n_features 等）
- 关键汇总（行数、唯一性、uncovered 占比、按 Org_class/sample_flag/月 的 hit_rate 与 bad_rate）
- 漂移特征 vs 稳定特征的 PSI（用于回归对照）
- 自检断言结果（失败即 CLI 退出非 0）

## 依赖

- Python 3.11
- `numpy`
- `polars`（优先；若环境缺失需安装）
- `pytest`（用于 tests）

## 预期文件结构（V1）

- `demo_data.py`：单文件 CLI + 核心逻辑
- `tests/test_demo_data.py`：最小 smoke tests（小数据、固定 seed、<10s）

备注：当前目录未检测到 `.git`，因此设计文档与计划文档可落盘，但无法执行“commit”步骤（如需可由用户后续 `git init`）。

