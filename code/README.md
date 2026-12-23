# 信用卡违约预警中的性别公平性优化与性能权衡

## 运行

解压后进入 `code` 目录。复核环境为 Python 3.13.9 和 `requirements.txt` 中的四个依赖版本。若本机已有这些依赖，可直接执行 `python run.py`。数据已经随附，实验本身无需联网。

Windows PowerShell 新建独立环境的示例

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

macOS 或 Linux 下可使用 `python3 -m venv .venv`，再通过 `.venv/bin/python` 执行上述安装和运行命令。

默认输出到脚本所在目录下的 `results/`。重复运行会更新同名结果，可通过 `python run.py --out another_run` 指定新目录。使用 `--jobs 1` 可降低并行训练的资源占用，`--no-plots` 可跳过绘图。图中文字优先使用系统中文字体，缺少支持的中文字体时使用英文。

## 代码与论文对应关系

| 程序 | 功能 | 对应材料 |
|---|---|---|
| `run.py` | 调度、环境记录、输入与结果校验 | 全流程与附录 |
| `prepare.py` | 检查两份数据、固定分层划分、保留 18 个字段 | 表 1、表 2 |
| `models.py` | 训练原始 LR、RF 和重加权 LR，验证集选择 RF 叶节点下限 | 表 3、表 4 |
| `metrics.py` | 计算混淆矩阵、误报率、召回率及标记率 | 表 4、表 5 |
| `audit.py` | 选择验证阈值、分组审计、预警名单配对、分层配对自助法 | 表 4 至表 8 |
| `plots.py` | 绘制测试集误报率、验证集阈值曲线 | 图 1、图 2 |

## 输出与复核

`reference/` 是提交时复跑生成的汇总结果，可直接阅览。程序从 `source/` 开始训练，不读取这些表生成模型。重新运行后，在 `results/` 查看下列文件。

| 文件 | 说明 |
|---|---|
| `quality_checks.json`、`german_code_counts.csv` | 样本量、缺失与特殊编码、南德复合编码计数 |
| `splits.csv`、`taiwan_clean.csv`、`sample_counts.csv` | 客户划分、清洗数据和分组人数 |
| `training_weights.csv`、`rf_search.csv` | 四类训练权重和随机森林三档选参记录 |
| `scores.csv` | 每行一个客户，验证集、测试集各 4,500 行，每行三种分数，保留六位小数 |
| `overall.csv`、`gender_audit_detail.csv` | 阈值、AUC、总体与分组计数、误报率与召回率等 |
| `changes.csv` | 相对 LR 的新增、解除、净变化及标记改变人数 |
| `patterns.csv`、`intervals.csv` | 三模型预警组合人数和 10,000 次抽样所得百分位区间 |
| `threshold_curve_data.csv`、`sensitivity.csv` | 验证集的完整扫描记录和五个召回目标对应的结果 |
| `figures/` | 两张论文插图 |
| `run_info.json` | 运行版本、种子、预测特征、输入和预测摘要比对结果 |

`SEX` 的 1、2 分别代表男性、女性。`default` 的 1、0 分别代表违约、未违约。模型列顺序为 `lr`、`rf`、`lr_reweighted`。预警组合 101 表示两版 LR 预警、RF 未预警。FPR、TPR 和 precision 为 0 至 1 的比例，列名以 `_pp` 结尾的差值以百分点计。表 6 的变化量使用未舍入的总体比率减去原始 LR 的对应比率，再乘以 100。人数变化由同一列计数相减得到。

运行结束后，`run.py` 以 `reference.json` 中的原始输入、划分、预测摘要及原实验计数执行回归检查。预测摘要来自组员原始三份分数按 ID 和划分对齐后的结果，使用固定列序、六位小数和 LF 换行。三个测试集误报数应依次为 686、632、688，漏报数为 418、413、421。权重只应用于训练集分类器，阈值仅由验证集选取。重加权前后改变标记的 17 人中有 14 名未违约者和 3 名违约者。

遇到摘要不匹配，先核对原始文件是否被表格软件重存，再检查 Python、依赖版本和 `run_info.json`。跨平台数值计算差异可能影响临界分数。检查失败时保留生成结果供对比，不用预存计数代替实算结果。

## 数据来源

- [Yeh, I. Default of Credit Card Clients，UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，DOI 10.24432/C55S3H。随附的 `taiwan_uci.csv` 源自[公开镜像](https://github.com/baopuzi/Credit_Default/blob/master/UCI_Credit_Card.csv)，已统一列名与整数格式，并和 [UCI 官方 CSV](https://archive.ics.uci.edu/static/public/350/data.csv) 核对全部 30,000 行、25 列。
- [South German Credit，UCI](https://archive.ics.uci.edu/dataset/522/south+german+credit)，DOI 10.24432/C5X89F。`SouthGermanCredit.asc` 和 `codetable.txt` 来自 UCI 原始下载包，限用于数据适用性核查。
- 两份数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。样本划分、字段筛选、权重、预测及汇总统计为本项目的处理结果。
