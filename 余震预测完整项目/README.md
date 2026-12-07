## 快速运行

需要 Python 3.10+、pandas、numpy、matplotlib。进入项目目录后运行：

```powershell
python .\code\prepare_data.py
python .\code\model_and_backtest.py
```

原始数据在 `data/raw/`，派生表在 `data/processed/`，预测和指标在 `results/`，图表在 `figures/`。

## 文件结构

```text
plan.md / todo.md               项目方案和阶段状态
data/processed/                 主震汇总、窗口目标、质量检查
code/                           可重复运行的数据与回测程序
results/                        留一序列预测和指标 CSV
figures/                        数据图与非数据流程图
```

## 解释结果时的边界

主回测只使用 Mw 家族记录 (`mw/mwc/mwb/mwr/mww`) 构造目标，避免将 mb、ML、Ms、未知 `M` 的数字直接混比。该目标仍只是“目录观测到的最大 Mw 家族事件”，不保证等于完整目录里真实的最大物理余震。

赛事规则依据：[天池赛事说明](https://tianchi.aliyun.com/competition/entrance/532460/information)。

## 为新主震生成预测

项目提供新案例推理与比赛格式导出程序。先阅读 `examples/如何生成预测文件.md`，按 `examples/new_case_template.json` 填写主震参数、提交时刻和截至该时刻的目录快照，再运行：

```powershell
python .\code\predict_and_export.py --case .\examples\case.json --windows T1,T2
python .\code\predict_and_export.py --case .\examples\case.json --windows T3
python .\code\validate_submission.py --directory .\submission --mainshock-id YYYYMMDDhhmmss --windows T1,T2,T3 --issue-time "YYYY-MM-DD HH:MM:SS"
```
