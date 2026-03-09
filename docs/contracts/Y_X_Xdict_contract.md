# Y_X_Xdict_contract（信贷风控）

目的：可复用信贷风控业务先验
约定：中文描述为主，`list`、`pl.Float64` 等专有名词保留英文。

## 1. 数据契约（Y / X / X_dict，V1）

### 1.1 文件

- `x.csv`：特征表（主键唯一）
- `y.csv`：标签/样本表（允许同 key 1:N）
- `x_dict.csv`：特征字典（必选；定义“可用特征集合”）

默认编码：UTF-8（可带 BOM）。

### 1.2 主键与日期

统一使用复合键：

- `PID`
- `ID`
- `app_dt`：`int`，格式 `YYYYMMDD`（申请日期）

常用派生：

- `app_ym=int(YYYYMM)`（逐月统计与 PSI）

### 1.3 y.csv（标签表）核心列

- `target`：`int`（`1=坏`，`0=好`，`-2=拒绝样本`）
- `Org_new`：机构（string）
- `sample_flag`：口径（如 `dpd30/dpd60/dpd90/fpd30`）
- `channel_new`：渠道（string）
- `Org_class_new`：粗分三类（`Bank/Rate24/Rate36`）

常用机构粒度：

- `ind = Org_new + '#' + sample_flag + '#' + channel_new`

业务口径约定（默认）：

- 建模/IV/PSI/QC 等统计通常使用 `target in {0,1}` 的样本
- `target=-2`（拒绝样本）默认不参与坏账率与建模，但会单独统计占比与击中率分布

### 1.4 x.csv（特征表）核心约定

- `(PID, ID, app_dt)` 唯一
- 特征列按业务组前缀组织（常见示例）：
  - 征信：`cr_*`
  - 消费：`cons_*`
  - 轨迹：`traj_*`
  - 设备画像：`dev_*`
  - 规则命中：`rule_*`（二值/计数，稀疏）

缺失机制建议先验：

- 同时存在 MCAR + MAR + MNAR（缺失与渠道/月份/风险相关是合理的）

### 1.5 x_dict.csv（特征字典）最小列

- `feature_name`：特征名（必须在 `x.csv` 存在）
- `feature_class`: 变量所属类别
- `dtype`：`num/cat/bool/str`
- `desc`：含义（可空）

## 2. hit / hit_rate 口径（默认）

用于描述数据覆盖度与可用性（尤其是 demo data / 数据商覆盖场景）。

- 可用特征集合：`x_dict.csv` 中 `feature_name`和 `x.csv`列名的重合列 
- `hit`：对每个样本，如果可用特征集合中**任意一列**非空（空字符串 `""` 也视为空），则 `hit=1`，否则 `hit=0`
- `hit_rate`：对 `target ∈ {0,1}` 的样本，在分组后计算 `mean(hit)`

## 3. 造数（demo data）先验

权威来源：`docs/plans/2026-02-23-demo-data-design.md`。

当让 AI 生成 demo 数据时，默认希望满足：

- 24 个月时间范围；`app_dt` 为 `int(YYYYMMDD)`
- `x.csv` ~10w 行；`y.csv` 行数 > `x.csv` 且同 key 存在 1:N
- 允许一部分 `y` 无法 join 到 `x`（覆盖不足模拟）

分 `Org_class_new` 的方向性先验（用区间更稳健）：

- `Bank`：`hit_rate` 高（约 60%~90%），`bad_rate` 低（约 1%~5%）
- `Rate24`：中等（命中 40%~70%，违约 3%~10%）
- `Rate36`：`hit_rate` 低（约 20%~50%），`bad_rate` 高（约 8%~20%）

并且：

- `sample_flag` 对 `bad_rate` 单调（dpd90 > dpd60 > dpd30）
- 至少一类特征要有逐月漂移（使 PSI 能显著拉开）

## 4. 代码风格默认约定（便于 AI 生成可用代码）

- 语言：Python；数据处理优先 `polars`（`pl.DataFrame` / `pl.LazyFrame` / `pl.Expr`）
- 函数式优先：尽量不读写外部文件，不依赖全局状态（必要 I/O 作为显式参数）
- 函数签名显式传列名：`df, x_cols, target_col, weight_col, ...`
- 任何业务口径（比如 `target=-2` 怎么处理）写在函数 docstring 的「关键规则」段
## Semantic X Feature Naming Addendum

- `x.csv` 中的特征列应使用业务语义命名，推荐格式：`{feature_class}_{entity}_{metric}_{window}`。
- 推荐示例：`cr_nonbank_apply_cnt_30d`、`cons_online_spend_amt_30d`、`traj_home_city_stay_days_30d`、`dev_device_share_pid_cnt_90d`、`rule_blacklist_hit_30d`。
- 不应再使用 `_001/_002/...` 这类编号型占位命名。
- `x_dict.csv.desc` 必须写具体中文业务含义，例如“近30天非银机构申请次数”，不能只写“特征”“变量”等泛化描述。
- `--n-features` 的含义是从语义特征目录中按 `cr/cons/traj/dev/rule` 五组做均衡轮转选择。

