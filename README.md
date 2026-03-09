# data_generator

生成信贷风控演示数据，输出 `x.csv`、`y.csv`、`x_dict.csv` 和 `demo_meta.json`。

当前 X 特征使用业务语义命名，例如 `cr_nonbank_apply_cnt_30d`、`traj_home_city_stay_days_30d`、`rule_blacklist_hit_30d`。`x_dict.csv` 只保留 `feature_name,feature_class,dtype,desc` 四列，其中 `desc` 必须是具体中文业务含义。

`--n-features` 会从内置语义目录中按 `cr/cons/traj/dev/rule` 五组均衡轮转选取特征，而不是生成 `_001/_002` 这类编号占位列。

```powershell
C:\Users\god_d\.conda\envs\dl_new\python demo_data.py --out data/demo_semantic_smoke --seed 42 --n-x 3000 --months 24 --n-features 40
```
