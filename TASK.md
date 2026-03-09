# TASK

## 0. 目标
- 写一个自动生成demo数据的.py

## 1. 背景
- 公司有很多真实信贷业务数据，但是由于合规要求无法落到本地，因此希望基于业务规则说明生成模拟数据用于验证算法和测试算法demo

## 2. 项目当前进度信息
- 读取`coding_style.md`明确编程规范
- 读取`docs\contracts\Y_X_Xdict_contract.md`明确当前XY数据规范
- 读取`docs\diary\2026-02-27_context.md`明确上一次已经完成的任务
- 读取`plans\`下三个md文件，明确之前的设计方案和执行步骤
- 读取`demo_data.py`，明确当前数据生成器的具体实现

## 3.todo list
- 对于X数据，希望变量名称是具体的，而非“征信计数类特征1”这种无明确含义的变量
- 对于Y数据，希望sample_flag列包含dpd/fpd信息，同时还包含账期信息，类似mob3_dpd30




## 4. 2026-03-09 status update
- DONE: X feature names switched from anonymous placeholders to semantic catalog names such as `cr_nonbank_apply_cnt_30d` and `rule_blacklist_hit_30d`.
- DONE: `x_dict.csv.desc` now exports concrete Chinese business descriptions instead of generic placeholder text.
- DONE: `build_default_feature_specs` now selects features from a balanced `cr/cons/traj/dev/rule` catalog.
- DONE: `generate_x_df` now uses `generator_kind`, `risk_direction`, `missing_profile`, and `drift_profile`.
- TODO: extend Y-side `sample_flag` semantics to include richer `dpd/fpd + mob` style definitions.
