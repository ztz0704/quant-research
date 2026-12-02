# 金融机器学习

本项目研究 A 股日频收益能否被截面特征预测，以及非线性模型能否在同一批股票和日期上提供增量。两套实验均使用同一个回溯指定的 60 股篮子，并按各自的特征时点和收益区间独立训练。

| 实验 | 模型 | 特征与标签 | 样本外规模 |
|---|---|---|---|
| [七模型收盘收益比较](#七模型收盘收益比较) | 均值基线、OLS、Ridge、Lasso、Elastic Net、Random Forest、HGB | 10 个特征，数据截至 $t-1$，预测 $t$ 收盘至 $t+1$ 收盘收益 | 4 折，168 个交易日，每个模型 10,079 条预测 |
| [Ridge 与 HGB 开盘收益比较](#ridge-与-hgb-开盘收益比较) | 预先固定 Ridge、HGB 两种模型 | 7 个特征，$t$ 日 18:00 决策，预测 $t+1$ 开盘至 $t+2$ 开盘收益 | 7 折，294 个交易日，每个模型 17,577 条预测 |

七模型比较的最高原始平均 RankIC 来自 Elastic Net（0.02243），相对 Ridge 的区间跨零。开盘收益比较的主要指标是原始分数 RankIC，HGB−Ridge 平均差为 −0.01312，95% 日期块区间为 [−0.02989, 0.00468]，Holm p=0.5906。两套测试日期有重叠，结果应按各自的输入、时点和标签解释。[七模型配对表](outputs/tables/paired_model_comparison.csv) · [开盘配对表](outputs/research_v3/historical_integration/oos_model_comparison.csv)

## 先复算模型融合

从仓库根目录执行第一段，进入本项目并同步仓库根目录的 Python 3.12 环境。后续命令均在 `nonstationary_financial_ml` 中运行。如果目标是看两个模型怎样比较，已有开盘实验归档时可以直接用第二段读取预测。

~~~powershell
Set-Location .\nonstationary_financial_ml
uv --directory .. sync --locked --dev
~~~

~~~powershell
$run = '.\outputs\research_v3\historical_integration'
Test-Path "$run\oos_predictions.parquet"
Test-Path "$run\oos_model_daily_ic.csv"
..\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, '../alpha_research_playbook/deployment'); from evaluate_daily_evidence import model_blend; model_blend()"
Import-Csv .\outputs\oos_rank_blend\summary.csv | Format-Table
Import-Csv .\outputs\oos_rank_blend\folds.csv | Format-Table
~~~

如果有一项显示 `False`，按[输入文件、产物与复现](#输入文件产物与复现)运行 Ridge–HGB 开盘实验。收盘实验也会产生名为 `oos_predictions.parquet` 的文件，使用上面 `$run` 对应的开盘归档才能匹配同一收益期限与 7 折预测。

融合时先按交易日、股票和折核对两模型的标签，再在当天全部可预测股票中分别计算分数的百分位排名，两个排名各取 50%。最后只对有收益标签的观测评价，并把两个原模型的每日 RankIC 与归档逐日核对。294 日的平均 RankIC 为 **Ridge 0.0158、HGB 0.0026、融合 0.0109**。融合只在 7 折中的 3 折领先 Ridge，配对均差为 **−0.0048**，十日块 95% 区间为 **[−0.0147, 0.0050]**。这次追加比较复用了已有样本外预测。[逐日对照](outputs/oos_rank_blend/daily.csv) · [逐折对照](outputs/oos_rank_blend/folds.csv) · [配对区间](outputs/oos_rank_blend/summary.csv)

## 数据怎么得到

1. **固定证券范围。** 相邻风险项目的股票清单记录 60 只沪深 A 股及六个业务组。分组由研究者指定，范围覆盖银行、其他金融、消费、工业、资源公用和科技医疗。样本范围代表这组股票。[股票与分组清单](../risk_aware_portfolio/configs/ashare_universe.csv)
2. **获取新浪原始数据。** 上游脚本取得 2022-01-01 至 2023-12-29 的原始日线、股本记录和后复权因子。使用 AKShare 的来源地址和解码器解析数据，每个原始响应旁保存请求地址、抓取时间和 SHA256。日线含日期、开高低收（元）、成交量（股）及成交额（元）。股本从万股换成股，常规股本记录缺失时按配置使用有日期的流通 A 股历史。[采集入口](../risk_aware_portfolio/scripts/fetch_ashare_data.py) · [来源与解码实现](../risk_aware_portfolio/src/risk_aware_portfolio/data/sina.py)
3. **建立研究日历与缓存。** 采用新浪 sh000001 原生报价日期作为研究日历。按证券和日期整理原始报价，股本与复权因子按生效日向后匹配使用，即选择不晚于报价日的最后一条记录。产物保存在上游 data/raw/ashare/，包括 quotes.parquet（原生行情）、valuation_quotes.parquet（估值、股本、复权及状态）、calendar.parquet 与 data_manifest.json。估值面板只对有声明的停牌缺口沿用此前估值，原生行情文件保留缺口。[缓存生成](../risk_aware_portfolio/src/risk_aware_portfolio/data/ashare.py) · [原始清单](../risk_aware_portfolio/data/raw/ashare/data_manifest.json)
4. **构造两个实验输入。** 收盘实验直接读取上游 data/processed/ashare_panel.parquet。上游在这份面板中去掉每股 127 个预热日，ML 再本地存档，检查键唯一、日期排序、全量日期网格、收益范围、市值为正、特征日期早于决策日。样本为 2022-07-15 至 2023-12-29，357 日 × 60 股，共 21,420 行。开盘实验从原生报价重新关联复权、股本与估值状态，在交易所日历上获得 484 日 × 60 股的 29,040 行，其中 29,030 行有原生报价，10 行保留缺失。[收盘面板清单](outputs/tables/data_manifest.json) · [开盘来源审计](outputs/research_v3/historical_integration/data_quality_report.json) · [开盘输入适配器](../Robust_Alpha_Discovery/src/robust_alpha/data/research_adapters.py)

复权研究价格以原始价格乘后复权因子计算。股本与复权数据有生效日期，历史发布时间和修订记录尚待核证。开盘实验用原生报价和停牌声明推导可买卖情景，字段可用时间按上海时间 18:00 标记。ST、涨跌停、上市退市状态及公司行动现金的证据范围见来源审计。

## 七模型收盘收益比较

### 特征、标签和预处理

令 $C^*_t$ 为复权收盘价，$r_t=C^*_t/C^*_{t-1}-1$。代码按单股交易日顺序计算特征，全部价格衍生特征截止于 $t-1$。

| 入模字段 | 计算 |
|---|---|
| rev_1、rev_5 | 前 1、5 日复合简单收益取负。rev_1 为 $-r_{t-1}$ |
| mom_20、mom_60 | 截止于 $t-1$ 最近 20、60 日复合简单收益，例如 mom_20 为 $C^*_{t-1}/C^*_{t-21}-1$ |
| vol_20、vol_60 | 截止于 $t-1$ 最近 20、60 日简单收益的样本标准差 |
| size | $t-1$ 日原始收盘价乘股数，再取对数 |
| momentum | 在 $t-1$ 日取已跳过最近 21 日的长期动量，即 $\ln(C^*_{t-22}/C^*_{t-127})$ |
| volatility | 截止于 $t-1$ 最近 63 日简单收益的样本标准差 |
| liquidity | 截止于 $t-1$ 最近 21 日换手率均值取对数，日换手率为成交股数除以股数 |

每个决策日先筛出可交易且 10 个特征齐全的证券，截面至少 20 股。对合格证券的每个特征在当日按中位数上下 $5\times1.4826\times MAD$ 截尾，MAD 为零时保留原值，随后用当日均值和总体标准差做 z 标准化，常数列置零。训练标签为 $y_{i,t}=C^*_{i,t+1}/C^*_{i,t}-1$，要求两端可交易。仅根据当日信息决定预测范围，收益标签缺失的预测保留在档案中。面板有 17,817 行达到预测资格。[特征清单](outputs/tables/feature_manifest.json) · [特征](src/financial_ml/features.py) · [标签](src/financial_ml/labels.py) · [截面处理](src/financial_ml/preprocessing.py)

### 七种模型及每折实际参数

线性模型将特征乘回归系数后加截距。OLS 最小化平方误差。Ridge 增加 L2 惩罚以缩小系数，Lasso 增加 L1 惩罚可将部分系数变为零，Elastic Net 同时使用两种惩罚。Random Forest 平均多棵在自助抽样和候选特征子集上训练的树。HGB 把连续特征分箱，逐轮用树减少平方损失，按学习率叠加每轮输出。

| 模型 | 实现与候选参数 | 4 折实际值，按折 0 到 3 |
|---|---|---|
| 均值基线 Dummy | DummyRegressor，预测拟合期标签均值，每日所有证券同分 | 无调参 |
| 线性回归 OLS | LinearRegression，无正则化 | 无调参 |
| Ridge | Ridge，L2 强度 1 或 100 | 1、100、1、1 |
| Lasso | Lasso，L1 强度 0.00001 或 0.0001 | 0.0001、0.0001、0.0001、0.00001 |
| Elastic Net | ElasticNet，强度 0.00001 或 0.0001，L1 比例 0.5 | 0.0001、0.0001、0.0001、0.00001 |
| 随机森林 Random Forest | RandomForestRegressor，60 棵树，深度 4 或 6，叶节点至少 80 行，每次分裂的候选特征比例为 0.7 | 深度 6、4、6、6 |
| 直方图梯度提升 HGB | HistGradientBoostingRegressor，80 轮、学习率 0.05、L2 为 1，最多 7 或 15 个叶节点，关闭自动提前停止 | 叶节点 15、7、15、15 |

[七模型配置](configs/base.yaml) · [模型实现](src/financial_ml/models.py) · [逐折拟合](outputs/tables/model_fits.csv) · [候选验证分数](outputs/tables/tuning_results.csv)

### 如何做时间验证和判断好坏

1. 按交易日滚动切分，每折 126 日训练、42 日验证、42 日测试，推进 42 日。训练与验证、验证与测试之间各隔 2 个交易日。剔除标签终点不早于下一阶段起点的拟合行。训练段要求至少 1,000 条合法记录，验证段至少 100 条。
2. 每组选用只在训练段拟合的候选，在验证段按**每日 RankIC 的均值**选参数。用训练加验证重新拟合，再一次性预测该折测试段。四个测试区间依次为 2023-03-30 至 06-01、06-02 至 08-02、08-03 至 10-09、10-10 至 12-06。每个模型预测 10,079 行，其中 10,078 行有有效收益标签。[切分边界](outputs/tables/fold_boundaries.csv) · [训练实现](src/financial_ml/training.py)
3. 保存两种预测。原始预测直接来自模型。中性化预测在每个测试日将原始预测对截距、行业虚拟变量及 size、momentum、volatility 做最小二乘回归，取残差。这个步骤只用当日暴露。
4. 每日对股票截面计算 Pearson IC 和 Spearman RankIC，再沿日期平均。常数分数的截面相关性未定义。RankICIR 为平均 RankIC 除以日度样本标准差，未年化。用 5 阶 Newey-West HAC 检验平均 RankIC 是否为零，对全部 12 个可检验的模型与分数形式做 Holm 修正。平均绝对误差 MAE、均方误差 MSE 和 $R^2$ 汇集全部合法预测行计算。另对“某模型减 Ridge”的每日原始 RankIC 差做配对移动日期块 Bootstrap，块长 10 日、300 次重采样，取 2.5% 和 97.5% 分位数。[指标实现](src/financial_ml/metrics.py) · [配对实现](src/financial_ml/robustness.py)

### 七模型结果

MAE 使用 bp，MSE 使用 bp²，原始文件以小数收益单位存储。$R^2$ 的参照为评价样本的整体均值。下表的 HAC p 对应 RankIC 零均值检验。

| 模型 | 原始 IC | 原始 RankIC | RankICIR | MAE（bp） | MSE（bp²） | $R^2$ | HAC p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | — | — | — | 116.57 | 28080.2 | −0.00360 | — | — |
| OLS | 0.01016 | 0.02150 | 0.0876 | 116.67 | 28117.5 | −0.00493 | 0.2467 | 1.000 |
| Ridge | 0.01102 | 0.02158 | 0.0879 | 116.67 | 28116.1 | −0.00488 | 0.2425 | 1.000 |
| Lasso | 0.00700 | 0.02036 | 0.0827 | 116.60 | 28089.6 | −0.00394 | 0.2864 | 1.000 |
| Elastic Net | 0.00974 | 0.02243 | 0.0898 | 116.62 | 28096.9 | −0.00420 | 0.2376 | 1.000 |
| Random Forest | −0.00198 | −0.01119 | −0.0675 | 116.88 | 28191.8 | −0.00759 | 0.4091 | 1.000 |
| HGB | 0.01460 | 0.01778 | 0.1133 | 117.52 | 28497.4 | −0.01851 | 0.1491 | 1.000 |

| 模型 | 中性化 IC | 中性化 RankIC | RankICIR | MAE（bp） | MSE（bp²） | $R^2$ | HAC p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | — | — | — | 115.57 | 27979.9 | −0.00002 | — | — |
| OLS | −0.00402 | 0.00105 | 0.0068 | 115.69 | 28011.4 | −0.00114 | 0.9255 | 1.000 |
| Ridge | −0.00342 | 0.00130 | 0.0085 | 115.69 | 28010.5 | −0.00111 | 0.9072 | 1.000 |
| Lasso | −0.00381 | 0.00359 | 0.0236 | 115.63 | 27992.5 | −0.00047 | 0.7695 | 1.000 |
| Elastic Net | −0.00360 | 0.00367 | 0.0239 | 115.65 | 27998.0 | −0.00066 | 0.7650 | 1.000 |
| Random Forest | −0.01100 | −0.01692 | −0.1170 | 115.91 | 28077.5 | −0.00350 | 0.2076 | 1.000 |
| HGB | 0.00645 | 0.00509 | 0.0318 | 116.51 | 28283.3 | −0.01086 | 0.6773 | 1.000 |

[完整绩效表](outputs/tables/model_performance.csv) · [逐日 IC](outputs/tables/daily_ic.csv)

| 模型减 Ridge | 原始 RankIC 均差 | 95% 日期块区间 |
|---|---:|---|
| OLS | −0.00007 | [−0.00101, 0.00076] |
| Lasso | −0.00122 | [−0.01519, 0.01135] |
| Elastic Net | +0.00085 | [−0.01057, 0.01007] |
| Random Forest | −0.03277 | [−0.05871, −0.00350] |
| HGB | −0.00380 | [−0.03339, 0.03039] |

各差值使用相同的 168 日。随机森林是唯一单项区间完全为负的比较，这些配对区间未作多重比较修正。Elastic Net 的原始 RankIC 最高，HGB 的原始 Pearson IC 最高，Dummy 的原始预测误差最低。12 个 RankIC 零均值检验修正后的 p 值均为 1.000，所有版本的 $R^2$ 均为负。[配对原表](outputs/tables/paired_model_comparison.csv)

另按预测分数构造前十分位等权多头和首尾十分位多空诊断组合。每期净收益等于加权标签收益减费用，费用等于费率乘半 L1 换手，换手用当期目标与上期收益漂移后的权重之差计算。以 **10 bp / 半 L1 换手**的多头结果为例，原始分数的样本年化净收益依次为 OLS −6.39%、Ridge −4.92%、Lasso −4.53%、Elastic Net +2.60%、随机森林 −11.87%、HGB −8.08%。对应的六种中性化分数均为负。Dummy 每日同分，诊断组合退化为全池等权，有一期持仓收益缺失，完整年化结果留空。费率 0、5、10、20 bp 下的覆盖、收益、换手、Sharpe 和回撤见完整表。[组合表](outputs/tables/portfolio_summary.csv) · [十分位收益](outputs/tables/decile_returns.csv)

## Ridge 与 HGB 开盘收益比较

### 七个特征和开盘标签

设 $\ell_t=\ln(C_t^*/C_{t-1}^*)$，$V_t$ 为成交量，$A_t$ 为成交额。窗口沿交易所日历滚动，缺口保留为空。

| 入模字段 | 计算 |
|---|---|
| rev | 五日反转 $-\ln(C^*_t/C^*_{t-5})$ |
| volshock | 当天成交量除以前 20 个交易日平均量，再取对数 |
| rev_x_volshock | 当日截面标准化后的 rev 与 volshock 相乘 |
| size | 总市值取对数，缺总市值时取原始收盘价乘流通股数的对数 |
| momentum_20 | $\ln(C^*_t/C^*_{t-20})$ |
| volatility_20 | 截至 $t$ 的最近 20 日对数收益样本标准差 |
| illiquidity_20 | 最近 20 日 $\lvert\ell_t\rvert/A_t$ 的均值，非正成交额视为缺失 |

证券累计至少有 60 个有效历史观测，行业与全部基础特征齐全，每天至少 20 只合格证券。六个基础特征按当日合格截面做 z 标准化，再计算交互项。$t$ 日 18:00 形成信号，标签 $y_{i,t}=O^*_{i,t+2}/O^*_{i,t+1}-1$ 要求有效开盘价、入场可买及退出可卖，在退出日 18:00 成熟。[资格与标签](../Robust_Alpha_Discovery/src/robust_alpha/data/research_contract.py) · [特征实现](../Robust_Alpha_Discovery/src/robust_alpha/evaluation/conditional_reversal.py)

### 怎样训练、校准并配对

1. 仍使用 126 日训练、42 日验证、42 日测试和 2 日隔离。验证前半用于调参，后半用于收益校准，中间再隔 2 个交易日。候选按调参段平均每日 RankIC 选择，随后用训练加调参段重拟合。Ridge 七折的 L2 强度为 100、1、100、100、100、100、100，HGB 的最大叶节点数为 7、7、15、7、7、15、7，其余参数同七模型表。
2. 冻结模型后预测校准段。按每行 $1/N_t$ 加权拟合 $\hat r=a+b\,score$，使每个校准日总权重相同。拟合和校准只用截至各自时点已成熟的标签，校准至少要求 10 个有效日期和非常数分数。测试段复用同一个模型与映射。预测档案保存原始分数和校准后的小数简单收益。[训练、校准与配对实现](src/financial_ml/research_v2.py) · [逐折参数与校准系数](outputs/research_v3/historical_integration/model_fits.csv)
3. 先按日期和证券取共同预测支持，做当日中性化时在共同范围内回归掉截距、行业、size、momentum_20、volatility_20 和 illiquidity_20。再要求共同的有效收益标签，计算两模型在同一批股票上的每日 IC 和 RankIC。覆盖 2022-09-19 至 2023-12-05 的 294 个样本外决策日，每日均有 59–60 只共同预测证券，未因模型覆盖差异排除证券。每个模型有 17,577 行预测，其中 17,571 行有有效标签。[覆盖表](outputs/research_v3/historical_integration/oos_model_coverage.csv) · [逐日 IC](outputs/research_v3/historical_integration/oos_model_daily_ic.csv)
4. 每日用 HGB 指标减 Ridge 同日指标，主要比较原始 RankIC。对四个配对差序列使用 5 阶 HAC、10 日移动日期块 Bootstrap（500 次）及四项 Holm 修正。原始与中性化分数衡量排序。误差诊断另比较校准后的预期收益与实际收益。

### 294 日对照结果

| 分数与指标 | Ridge 均值 | HGB 均值 | HGB−Ridge | 95% 日期块区间 | HAC p | Holm p |
|---|---:|---:|---:|---|---:|---:|
| 原始 IC | 0.02498 | −0.00504 | −0.03002 | [−0.04841, −0.00617] | 0.0130 | 0.0522 |
| 原始 RankIC | 0.01576 | 0.00264 | −0.01312 | [−0.02989, 0.00468] | 0.1969 | 0.5906 |
| 中性化 IC | 0.01157 | −0.00086 | −0.01243 | [−0.02967, 0.00931] | 0.2630 | 0.5906 |
| 中性化 RankIC | −0.00139 | 0.00068 | +0.00207 | [−0.01567, 0.02074] | 0.8374 | 0.8374 |

HGB 在主要指标上的点估计低于 Ridge。中性化后的 RankIC 均差小幅为正，区间仍跨零。原始 Pearson IC 的差为负，单项日期块区间低于零，四项 Holm 修正后的 p 为 0.0522。[配对结果](outputs/research_v3/historical_integration/oos_model_comparison.csv)

校准收益的每日截面误差中，HGB−Ridge 的平均 MSE 差约为 −79.21 bp²，平均 MAE 差约为 −0.069 bp，两个指标的 Holm p 分别为 0.0755 和 0.4122。这两项是探索性比较。组合回放在 10 bp / 整段 L1 成本下，HGB 与 Ridge 排序组合只有 16 个共同有效收益日，HGB−Ridge 平均净收益差为 −18.90 bp/期，95% 日期块区间为 [−72.67, 11.88]。风险加成本组合只有 11 个共同有效日，均差为 +0.20 bp/期，95% 区间为 [−7.70, 10.32]。估值缺口使完整窗口绩效留空，样本无法确认经济增量。[校准误差](outputs/research_v3/historical_integration/model_error_paired_inference.csv) · [组合配对](outputs/research_v3/historical_integration/portfolio_paired_inference.csv) · [风险接口](../risk_aware_portfolio/README.md#开盘事件组合)

## 输入文件、产物与复现

| 实验 | 配置与输入 | 主要产物 |
|---|---|---|
| 七模型收盘收益 | [base.yaml](configs/base.yaml)，相邻风险项目的收盘收益面板 | [特征清单](outputs/tables/feature_manifest.json)、[逐折模型清单](outputs/tables/training_manifest.json)、[样本外预测](outputs/predictions/oos_predictions.parquet)、[结果表](outputs/tables/model_performance.csv)、[核验记录](outputs/tables/artifact_verification.json) |
| Ridge–HGB 开盘收益 | [research_v3_historical.yaml](configs/research_v3_historical.yaml)，相邻风险项目的新浪缓存、日历、股票池和来源清单 | [研究面板](outputs/research_v3/historical_integration/research_panel.parquet)、[样本外预测](outputs/research_v3/historical_integration/oos_predictions.parquet)、risk_inputs/ 三份 Parquet 和合约、portfolio/、[运行清单](outputs/research_v3/historical_integration/experiment_manifest.json)、[重放核验](outputs/research_v3/historical_integration/verification.json) |

在本目录使用 Python 3.12。两套实验都读取本地数据。需要从新浪准备缓存和上游收盘面板时，先按[风险项目的数据命令](../risk_aware_portfolio/README.md#运行与复核)构建。

~~~powershell
uv --directory .. sync --locked --dev
..\.venv\Scripts\python.exe scripts\prepare_data.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\build_features.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\train_models.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\evaluate_models.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\run_diagnostics.py --config configs\base.yaml
~~~

七模型的配对表由 `run_diagnostics.py` 写出，该脚本也运行模型与数据扰动、种子及参数敏感性诊断。若要从头生成报告并复核保存的模型，接着运行以下三步。核验会逐折重算预测，现有归档共 4 折 × 7 个模型。

~~~powershell
..\.venv\Scripts\python.exe scripts\analyze_drift.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\generate_report.py --config configs\base.yaml
..\.venv\Scripts\python.exe scripts\verify_artifacts.py --config configs\base.yaml
~~~

**运行开盘实验。** 已准备好风险项目的新浪缓存时，可从下面的命令开始。开盘实验通过同一解释器调用风险组合子进程，可用 `--no-diagnostics` 跳过额外模型诊断。

~~~powershell
uv --directory .. sync --locked --dev
..\.venv\Scripts\python.exe scripts\run_research_v3.py --config configs\research_v3_historical.yaml
..\.venv\Scripts\python.exe scripts\run_research_v3.py --config configs\research_v3_historical.yaml --verify
~~~

`run_research_v3.py` 会从相邻项目读取 Alpha 的特征实现和冻结协议，先写 `risk_inputs/`，再用当前运行 ML 的解释器启动风险子进程。运行失败时先看实验目录里的 `experiment_manifest.json`；若终端提示 `V3 Risk subprocess failed`，具体错误在同目录 `risk_stderr.log`。成功归档的 `status` 为 `complete`，随后 `--verify` 会重放已存模型预测并检查输入、实现和时序。最后可回到上面的融合步骤生成对照表。

复制或移动仓库后，旧归档里的原始文件路径、合约输出目录可能仍指向旧位置。需要重做组合或运行完整核验时，用本目录的开盘运行命令重新生成本机输入包；同配置重跑会重写原实验的预测、合约和组合产物。只读融合表或复算已有预测时可直接使用本地 Parquet 与每日 IC 表。
