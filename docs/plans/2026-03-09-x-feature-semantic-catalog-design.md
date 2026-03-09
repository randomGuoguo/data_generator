# X Feature Semantic Catalog Design

日期：2026-03-09
作者：Codex（与用户共创）

## 目标

在现有 `demo_data.py` 基础上，重构 X 特征默认定义方式，使输出的 `x.csv` 与 `x_dict.csv` 满足以下要求：

- 特征列名使用真实业务语义命名，而不是序号型或泛描述型命名
- `x_dict.csv.desc` 明确写出每个特征的具体业务含义
- 特征生成逻辑与业务含义基本一致，避免“名字真实、数据失真”
- 保留未来继续扩展到数百/上千个有实际含义特征的能力

## 当前问题

当前生成器已经能产出可用的 `x.csv/y.csv/x_dict.csv/demo_meta.json`，但 X 特征仍存在两个问题：

- 一部分列名可看出大类前缀，但缺少具体业务动作与口径
- `x_dict.csv.desc` 存在“征信特征”“规则命中”这类泛描述，不利于 demo 展示与后续衍生

本次任务不再从“凑够 N 个特征”出发，而是从“构造一套可扩展的真实业务语义目录”出发。

## 方案选择

讨论过三种方案：

1. 固定特征清单
2. 完全模板化自由拼装
3. 语义目录 + 受控扩展

最终选择方案 3。

原因：

- 固定清单质量高，但扩展到 1000 个特征时维护成本过高
- 完全自由拼装最容易扩容，但会快速退化成“形式像业务、实质不可信”的变量
- 语义目录驱动可以同时保证语义真实性、可解释性和扩展能力

## 整体架构

X 特征定义改为两层结构：

### 1. Feature Catalog（语义目录）

维护一份受控的业务特征目录。每个目录项必须显式定义：

- `feature_name`
- `feature_class`
- `dtype`
- `desc`
- `entity`
- `metric`
- `window`
- `generator_kind`
- `risk_direction`
- `missing_profile`
- `drift_profile`

目录是未来扩容的唯一来源。新增特征时，优先新增目录项，而不是临时拼接匿名变量。

### 2. FeatureSpec（运行时实例）

从语义目录选取若干特征，转为现有生成器消费的 `FeatureSpec`。`FeatureSpec` 继续作为运行时配置对象，但其内容不再手工零散构造，而是由目录统一派生。

### 3. Feature Selection（选取器）

保留 `--n-features` 参数，但其含义调整为：

- 从语义目录中按策略选取 N 个特征
- 默认策略采用“五组尽量均衡抽取”，避免特征数较小时只集中在某一组

## 命名规范

统一命名为：

`{feature_class}_{entity}_{metric}_{window}`

示例：

- `cr_nonbank_apply_cnt_30d`
- `cr_bank_query_org_cnt_90d`
- `cons_online_spend_amt_30d`
- `traj_home_city_stay_days_30d`
- `dev_device_share_pid_cnt_90d`
- `rule_blacklist_hit_30d`

命名硬约束：

- 禁止使用 `_001/_002/...` 等序号型命名
- 禁止只有类别、没有业务动作的列名
- 列名尽量同时体现主体、统计内容、时间窗
- 列名应能反推出中文含义和生成规则

## x_dict 描述规范

`x_dict.csv.desc` 必须写成可直接给业务/算法演示使用的中文描述，例如：

- 近30天非银机构申请次数
- 近90天银行机构查询机构数
- 近12个月历史最大逾期天数
- 近30天夜间跨城市活动次数
- 近30天命中手机号异常规则次数

禁止使用以下风格：

- 征信特征
- 消费特征
- 轨迹类变量
- 规则命中

即：`desc` 必须具体到“主体 + 动作/指标 + 时间窗”。

## 五个特征组的业务原子

本次目录先覆盖五组高频真实业务特征。

### 1. cr（征信）

原子方向：

- 申请：`apply_cnt`、`apply_org_cnt`
- 查询：`query_cnt`、`query_org_cnt`
- 授信：`credit_amt`、`used_credit_amt`、`util_rate`
- 逾期：`overdue_cnt`、`max_od_days`
- 账户：`loan_acc_cnt`、`active_loan_acc_cnt`

主体建议：

- `bank`
- `nonbank`
- `all`

时间窗建议：

- `7d/30d/90d/180d/12m`

示例：

- `cr_nonbank_apply_cnt_30d`
- `cr_bank_query_org_cnt_90d`
- `cr_all_credit_amt_12m`
- `cr_all_max_od_days_12m`

### 2. cons（消费）

原子方向：

- 金额：`spend_amt`
- 次数：`spend_cnt`
- 客单：`avg_ticket_amt`
- 类目：`online_spend_amt`、`offline_spend_amt`
- 波动：`spend_cv`
- 压力：`repay_amt_income_ratio`

时间窗建议：

- `30d/90d/180d/12m`

示例：

- `cons_online_spend_amt_30d`
- `cons_offline_spend_cnt_90d`
- `cons_avg_ticket_amt_30d`
- `cons_repay_amt_income_ratio_12m`

### 3. traj（轨迹）

原子方向：

- 稳定性：`stay_city_cnt`、`home_city_stay_days`
- 变化性：`city_switch_cnt`
- 活跃性：`active_days`
- 异常性：`night_active_cnt`、`cross_region_cnt`

时间窗建议：

- `7d/30d/90d`

示例：

- `traj_city_switch_cnt_30d`
- `traj_night_active_cnt_30d`
- `traj_cross_region_cnt_90d`
- `traj_home_city_stay_days_30d`

### 4. dev（设备画像）

原子方向：

- 稳定性：`device_active_days`
- 共享度：`device_share_pid_cnt`
- 变更频率：`device_change_cnt`
- 异常登录：`night_login_cnt`
- 关联复杂度：`linked_mobile_cnt`

时间窗建议：

- `30d/90d/180d`

示例：

- `dev_device_active_days_30d`
- `dev_device_share_pid_cnt_90d`
- `dev_device_change_cnt_30d`
- `dev_linked_mobile_cnt_90d`

### 5. rule（规则命中）

原子方向：

- 黑名单：`blacklist_hit`
- 多头申请：`multi_apply_hit`
- 身份异常：`id_inconsistent_hit`
- 联系方式异常：`mobile_inconsistent_hit`
- 设备异常：`device_risk_hit`
- 地址异常：`address_risk_hit`

规则类输出形式：

- `bool`：是否命中
- `count`：命中次数

时间窗建议：

- `7d/30d/90d`

示例：

- `rule_blacklist_hit_30d`
- `rule_multi_apply_hit_7d`
- `rule_mobile_inconsistent_hit_30d`
- `rule_device_risk_cnt_90d`

## 生成逻辑映射

造数不再仅按 `dtype` 粗分，而按 `generator_kind` 选择分布模板。

### generator_kind 建议

- `count`
  - 场景：申请次数、查询次数、规则计数、城市切换次数
  - 分布：Poisson 或 zero-inflated Poisson
- `amount`
  - 场景：授信金额、消费金额、已用额度
  - 分布：lognormal 或其他右偏分布
- `rate`
  - 场景：额度使用率、还款压力比
  - 分布：受上下界约束的连续分布
- `days`
  - 场景：最大逾期天数、设备活跃天数、常驻城市停留天数
  - 分布：整数分布，受窗口上限约束
- `binary`
  - 场景：规则命中、黑名单命中、身份异常命中
  - 分布：Bernoulli
- `level/cat`
  - 场景：少量等级型或类别型业务变量

### 风险方向

每个目录项显式定义 `risk_direction`：

- `positive`：风险越高，值越高
- `negative`：风险越高，值越低
- `mixed`：弱非单调或分群后方向不同
- `neutral`：弱相关/近似无关

示例：

- `cr_nonbank_apply_cnt_30d`：`positive`
- `cr_all_max_od_days_12m`：`positive`
- `traj_home_city_stay_days_30d`：`negative`
- `rule_blacklist_hit_30d`：`positive`
- `cons_online_spend_amt_30d`：通常 `mixed`

### 缺失机制

缺失也按业务组和语义配置，而不是统一比例：

- `cr`：整体缺失较低，但受机构覆盖和主体差异影响
- `cons`：更受渠道与授权影响
- `traj/dev`：更容易受采集权限、设备授权、时间窗影响
- `rule`：缺失通常较低，但稀疏度较高

### 漂移机制

仍保留逐月漂移能力，但是否漂移、漂移方式由目录项决定，而不是简单按索引位置决定。

## 兼容策略

本次重构保持以下外部接口不变：

- CLI 入口不变
- 输出文件仍为 `x.csv/y.csv/x_dict.csv/demo_meta.json`
- `--n-features` 参数保留

内部变化：

- `build_default_feature_specs` 改为从语义目录生成
- 旧的匿名/序号型默认特征全部淘汰，不做双轨兼容
- 小特征数场景下采用“五组尽量均衡抽取”

## 验收标准

至少满足以下验收条件：

1. `x_dict.feature_name` 不包含 `_001/_002` 等序号型命名
2. `x_dict.desc` 不包含“征信特征”“规则命中”这类泛描述
3. 同一列名、中文描述、生成规则三者语义一致
4. 不同 `generator_kind` 的数据范围符合业务直觉
5. 抽样检查若干高置信方向性特征时，风险方向成立
6. `--n-features` 取不同值时，不出现重复列名、组别极端失衡或描述错配

## 非目标

本次不做以下内容：

- 不重构 Y 侧 `sample_flag`（`mob + dpd/fpd`）逻辑
- 不引入外部 JSON/YAML schema 文件
- 不追求一次性沉淀 1000 个特征目录项

## 后续实施建议

实施顺序建议为：

1. 先引入语义目录数据结构
2. 再替换默认特征构造逻辑
3. 再按 `generator_kind` 收敛造数分布
4. 最后补齐测试，验证命名、字典描述和风险方向
