# 因子发现

本项目以交易日历、固定股票池和日线量价为输入，生成截面分数，检验未来收益排序并比较扣费后的配置规则。主入口为 [run_real_research.py](scripts/run_real_research.py)，默认使用 [real_research_incremental.yaml](configs/real_research_incremental.yaml)。[核心实现](src/robust_alpha/practical_research.py)

## 1. 输入与输出

### 先复算低波动因子

这个项目有两个可以分别复核的问题。首先，每天把股票按过去 20 日波动率从低到高排序，这个排序与未来五日收益的排序有多接近？其次，按这个分数建仓、调仓和扣费，相比同股票池等权组合多赚了多少？前者读 RankIC，后者读每个持有期的净主动收益。

从仓库根目录进入 `Robust_Alpha_Discovery`，后续命令都在该目录执行。从这里同步一次仓库根环境，因子主实验和流动性检验均使用同一解释器。已有根环境时可直接检查输入。

~~~powershell
Set-Location .\Robust_Alpha_Discovery
uv --directory .. sync --locked --dev
~~~

已有主实验的特征表和每日 IC 时，可以只复算流动性检验。在 `reports/independent_daily_incremental/` 缺少下面任一文件时，先按[完整运行步骤](#7-如何运行)生成主实验产物。

~~~powershell
Test-Path .\reports\independent_daily_incremental\features.parquet
Test-Path .\reports\independent_daily_incremental\daily_ic.csv
..\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, '../alpha_research_playbook/deployment'); from evaluate_daily_evidence import factor_universe; factor_universe()"
Import-Csv .\reports\liquidity_universe_check\summary.csv | Format-Table
Import-Csv .\reports\liquidity_universe_check\quarters.csv | Format-Table
~~~

`eligible` 是全体合格股。`liquid_100` 先按当时可见的 20 日平均成交额降序取前 100 股，再匹配未来标签，至少有 50 只有效股票才计算当天 RankIC。脚本同时逐日核对全池结果与原实验归档。记录覆盖 2023 年 236 个交易日，全池均值为 **0.0817**，流动性前 100 股为 **0.0742**，后者的 95% 日期块区间为 **[0.0245, 0.1218]**。四个季度的流动性子池均值依次为 0.0617、0.0304、0.1121、0.0905。[逐日明细](reports/liquidity_universe_check/daily.csv) · [季度结果](reports/liquidity_universe_check/quarters.csv) · [区间与差值](reports/liquidity_universe_check/summary.csv)

要判断能否转化为收益，打开 `policy_summary.csv`，找到 `validation_selected=True` 的一行，读取 `net_active_bps_per_period`。原配置剔除最低分 20%，47 个完整五日期间平均净主动收益 **+6.11 bp**，区间跨零。追加的股票池比较沿用同一批测试日，使用十日循环块重采样 5,000 次，其置信区间口径与原实验各自对应。[组合结果](reports/independent_daily_incremental/policy_summary.csv)

### 主实验的数据流

| 阶段 | 输入 | 输出 |
|---|---|---|
| 采集 | 固定股票名单、起止日、行情与日历来源 | data/independent_daily/ 下的 cohort.csv、calendar.parquet、protocol.json、checkpoint.json 和逐股行情 quotes/ |
| 面板与特征 | 逐股行情、市场日历、因子窗口和资格门槛 | 默认增量配置写到 reports/independent_daily_incremental/ 的 panel.parquet 和 features.parquet，保留每日资格、分数和收益标签 |
| 配置选择与评价 | 截面因子、验证/测试年份、组合规则和费率 | reports/independent_daily_incremental/ 下的验证选择、样本外 IC、期间净收益和配对增量 |
| 信号与复核 | 验证选中的配置、合格测试行、原始输入和代码身份 | signal.parquet、contract.json、manifest.json 和 verification.json |

## 2. 输入数据与日历对齐

### 2.1 股票池与时间

固定名单来自 [cohort_source.csv](reports/empirical_v4_qlib/cohort_source.csv)，基于 2015-01-05 可取的历史证券名单。构建名单时，在符合代码范围的证券中按 seed:code 的 SHA256 键排序取 300 股。固定队列保留获取失败的成员。

当前请求 2015-01-01—2023-12-31。独立日历由 AKShare 的 tool_trade_date_hist_sina 获得。固定起点队列只代表该队列，不能代表每年的动态全 A 股。

### 2.2 来源、字段与单位

[collect_independent_daily.py](scripts/collect_independent_daily.py) 串行采集，优先 Eastmoney，失败后新浪，再尝试 Dolt 的 chenditc/investment_data 库、final_a_stock_eod_price 表。主来源累计至少十只证券发生请求错误后，只尝试后续来源；规则由连接失败触发，不看收益。

当前实际为新浪 273 股、Dolt 15 股、未取得 12 股，没有成功使用 Eastmoney 的成员。成功行情共 596,178 行，有效量价观测为 593,449 行。逐股记录见 [source_coverage.csv](reports/independent_daily_incremental/source_coverage.csv)；失败原因、抓取时间和 SHA256 在 data/independent_daily/checkpoint.json。

| 标准字段 | 含义 | 来源处理 |
|---|---|---|
| date, asset | 本地交易日期、字符串证券代码 | 日期归一化；一股一天唯一 |
| open, high, low, close | 研究用复权 OHLC | Eastmoney/新浪请求 hfq；Dolt 使用 adjclose/close 同比例调整 |
| volume | 成交股数 | Eastmoney 手数乘 100；Dolt 原量乘 100；新浪按接口返回单位保留 |
| amount | 人民币成交额 | Dolt 原额乘 1,000；其他来源保留返回金额 |
| turnover | 换手比例 | Eastmoney 百分数除以 100；Dolt 缺失；实验分数不依赖此列 |
| provider, observed | 来源与有效观测标志 | 研究阶段补充，缺失不伪装成有效行情 |

Dolt 转换为 a_t=adjclose_t/close_t，再计算 P_t^research=a_t P_t^raw；原始字段另存 .raw.parquet。复权研究价格不是可直接提交订单的报价。

### 2.3 清洗与对齐顺序

1. 采集器检查空响应、重复日期、非正价格和 low ≤ open/close ≤ high；数值解析失败报错。
2. 每股按独立市场日历重新索引。缺少行情的交易日保留缺失；12 只失败成员也保留完整日期网格。
3. OHLC、成交量、成交额六列均大于零时才置 observed=True；否则这些研究输入统一置为缺失。
4. 不向前填价格、不跳过缺失日拼标签、不因未来收益缺失而提前删掉当前股票。
5. 程序按配置选择面板和特征缓存位置。本文使用的增量配置将两表写到 `reports/independent_daily_incremental/`，基础配置 `real_research.yaml` 使用 `data/independent_daily/`。

## 3. 因子如何计算

令 C 为复权收盘价，V 为股数，A 为人民币成交额。窗口按市场交易日计算；std 为样本标准差，ddof=1。

| 因子 | 实际公式 | 高分含义 |
|---|---|---|
| 五日反转 reversal_5 | −ln(C_t/C_(t−5)) | 过去五日下跌更多 |
| 低波动 low_vol_20 | −std(ln(C_s/C_(s−1)), s=t−19,…,t) | 过去二十日波动更低 |
| 压力反转 pressure_reversal_5 | reversal_5 × [1+max(shock_t,0)] | 放量时放大原反转分数的正负幅度 |
| 中期动量 momentum_60_5 | ln(C_(t−5)/C_(t−60)) | 从第 60 到第 5 个滞后交易日涨幅更大 |
| 中期动量 momentum_120_20 | ln(C_(t−20)/C_(t−120)) | 从第 120 到第 20 个滞后交易日涨幅更大 |

其中：

$$
shock_{i,t}=\ln\left(\frac{V_{i,t}}{\frac1{20}\sum_{k=1}^{20}V_{i,t-k}}\right),\qquad
ADV20_{i,t}=\frac1{20}\sum_{k=0}^{19}A_{i,t-k}.
$$

量的比较基准不含当天，避免当天放量同时抬高自己的基准；成交额门槛包含当天。

假设价格由 10 跌到 9.5，反转值 −ln(0.95)≈0.05129；当天量为此前二十日均量两倍，压力反转为 −ln(0.95)×(1+ln2)≈0.08685。这是计算示例，不是样本结果。

### 3.1 当日资格与预处理

资格要求连续 121 个市场交易日（含信号日）有有效观测，覆盖 120 日滞后价格。ADV20 至少 1,000 万元，所有原始候选分数均有效。所有方案共享该股票池。

在当日合格证券集合 U_t 内逐因子做百分位排名：

$$
score_{i,t}=\frac{\operatorname{rank}_{j\in U_t}(f_{j,t})}{|U_t|}.
$$

同值使用 pandas 默认平均排名。组合候选将两个因子的当日百分位分数各取一半，分别检验普通反转加压力反转，以及低波动加两种中期动量。输出为无量纲排序分数。

## 4. 标签、时间切分与方案选择

### 4.1 预测哪段收益

当前 horizon=5：

$$
y_{i,t}=\frac{O_{i,t+6}}{O_{i,t+1}}-1.
$$

t 收盘后形成分数，下一开盘进入，五个交易日后开盘退出。入场、退出两天都须有有效观测，缺失则标签为空。标签保守地在退出日 18:00 视为成熟；该时间是研究约定，不是供应商公开时间认证。

### 4.2 数据如何分工

| 时间 | 用途 |
|---|---|
| 2015—2020 | 历史背景与滚动特征支持；当前流程没有在此拟合 ML 模型 |
| 2021—2022 | 选择因子和配置，只用截至 2022-12-31 18:00 成熟的结果 |
| 2023 | 时间外评价。该年份已用于研究，候选比较属于回顾性检验 |

development_end 标明开发区间；当前函数实际按 validation_years、test_years 选择和评价。结束日期超过 2023-12-31 会被当前脚本拒绝，以免自动扩展到另一封存期间。

### 4.3 组合权重规则

每五个市场交易日决策一次，网格从完整日历首日开始。每次在合格证券中按 ADV20 降序、代码升序取最多 100 股；不足 50 股不评价该期。基准为同一批证券等权。

令 r_i 为这批证券内再次排名的百分位，同分按代码顺序打破：

$$
u_i=\begin{cases}
\mathbf1(r_i>0.8),&top\_20\\
\mathbf1(r_i>0.2),&exclude\_bottom\_20\\
1+0.5(2r_i-1),&bounded\_tilt
\end{cases},\qquad w_i=\frac{u_i}{\sum_j u_j}.
$$

bounded_tilt 使原始权重随排名平滑变化，再归一化；这里没有使用均值方差求解器。基准也按自己的漂移后持仓付费。

普通反转和低波动均测试三种规则。配对候选统一使用 `exclude_bottom_20` 规则。候选须有至少 26 个有效期间、有效期间覆盖至少 50%，且 2021、2022 各自平均净主动收益均大于零。新增候选还要用同一门槛检验相对指定基线的配对净增量。合格者中选验证平均主动收益最高者。无合格者时不导出信号。见 [validation_selection.csv](reports/independent_daily_incremental/validation_selection.csv)。

## 5. 收益、成本与统计公式

### 5.1 自融资记账

成本为每整段 L1 10 bp，冲击系数为零。令 p 是交易前漂移权重，w 是费用后目标权重，q 是费用后资本占比：

$$
TC(\Delta)=0.001\sum_i|\Delta_i|,\qquad q+TC(qw-p)=1.
$$

求根得到 q，实际交易为 Δ=qw−p，费用通过减少投入资本支付：

$$
R^{gross}=w^\top y,\quad R^{net}=q(1+w^\top y)-1,\quad
p_i^{next}=\frac{w_i(1+y_i)}{1+w^\top y}.
$$

主动收益=策略净收益−同股票池基准净收益。实现复用 [accounting.py](../risk_aware_portfolio/src/risk_aware_portfolio/backtest/accounting.py) 与 [transaction_cost.py](../risk_aware_portfolio/src/risk_aware_portfolio/costs/transaction_cost.py)。例如空仓起步、满仓投资、纯线性费率 c=0.001，则 q=1/(1+c)，开仓也付费。

任何一只当时入选证券缺失未来标签，该策略/基准成对期间均记缺失，不事后剔除证券。状态重置，下个完整期间从新分段开始；不把中断前后拼成连续净值。

### 5.2 IC、HAC、日期块与多重检验

每天对全部合格证券中的有效标签计算 Pearson IC 和 Spearman RankIC，至少 50 股且分数、标签非常数。IC 不限制为组合的 100 股。

daily_icir=mean(RankIC_t)/std(RankIC_t)，未乘年化系数。五日标签每天形成，存在重叠，因此按日期估计标准误。

当前 block_summary 保留完整日期位置。设有效日数 n，缺失日残差 e_t=0，其他日 e_t=x_t−x̄：

$$
S=\sum_t e_t^2+2\sum_{\ell=1}^L\left(1-\frac\ell{L+1}\right)\sum_t e_te_{t-\ell},\qquad
SE(\bar x)=\frac{\sqrt{\max(S,0)n/(n-1)}}n.
$$

hac_t=x̄/SE，双侧 p 值为正态近似。IC 的 L=10；区间使用长度 20 日的循环日期块、2,000 次 bootstrap，取均值分布 2.5% 和 97.5% 分位数。缺失日位置保留。

组合期间统计用 HAC 滞后 2、块长 4 个五日期间。配对增量逐期计算候选净主动收益减基线净主动收益。两边使用同一个等权基准，差值等于候选策略净收益减基线策略净收益。新增候选与基线共享股票池、时点、调仓规则和费率。IC 与配对收益分别在各自检验族内做 Holm 修正。配对表中的置信区间为单项日期块区间。

## 6. 输出文件与已有结果

| 指标 | 当前记录 |
|---|---|
| 验证选择 | low_vol_20 + exclude_bottom_20 |
| 2023 低波动 RankIC | 0.081706（236 个可评价日期） |
| RankIC 95% 日期块区间 | [0.032949, 0.129934] |
| 八个分数的 IC 检验族 Holm p | 0.002763 |
| 完整组合期间 | 47 个，占 48 个记录期间的 97.92% |
| 相对等权的净主动收益均值 | +6.11 bp/五日期间 |
| 净主动收益 95% 日期块区间 | [−7.95, +20.32] bp/五日期间 |

六项配对比较均使用 2021—2022 的 87 个完整期间和 2023 的 47 个完整期间。收益单位为扣费后的 bp/五日期间。

| 候选相对基线 | 2021—2022 净增量 | 2023 净增量 | 2023 95% 日期块区间 |
|---|---:|---:|---:|
| 压力反转相对五日反转 | −0.24 | +0.32 | [−2.42, +3.08] |
| 五日反转加压力反转相对五日反转 | +0.23 | +0.22 | [−1.38, +1.81] |
| 60–5 日动量相对低波动 | −9.09 | −4.87 | [−28.34, +18.13] |
| 120–20 日动量相对低波动 | −8.25 | −3.73 | [−25.50, +18.89] |
| 低波动加 60–5 日动量相对低波动 | −11.48 | −5.59 | [−25.87, +13.92] |
| 低波动加 120–20 日动量相对低波动 | −6.43 | −3.07 | [−21.14, +16.09] |

2023 年压力反转与普通反转每日截面排名的平均 Spearman 相关为 0.9944。替换和混合的配对净增量都只在一个验证年为正。中期动量的两种窗口在 2023 年单独相对等权分别取得 +1.23 和 +2.37 bp/五日期间，均低于低波动，叠加到低波动后净收益也下降。六个候选均未通过逐年净增量门槛，2023 年的配对区间均跨零。压力反转和中期动量分数保留用于比较，验证选出的信号仍为低波动。

排序关系有证据，净主动收益区间仍跨零。复权价格研究尚未完整核证 ST、停牌、涨跌停、退市结算、公司行动现金；10 bp/L1 也没有证明资金容量。已有工程测试通过不等于真实成交验证。

| 产物 | 用途 |
|---|---|
| [experiment.json](reports/independent_daily_incremental/experiment.json)、[selection.json](reports/independent_daily_incremental/selection.json) | 配置、截止时间与固定方案 |
| [incremental_summary.csv](reports/independent_daily_incremental/incremental_summary.csv) | 相对指定基线的配对净收益、区间与测试期排名相关 |
| [daily_coverage.csv](reports/independent_daily_incremental/daily_coverage.csv) | 每日有效观测、合格证券和可用标签数量 |
| [daily_ic.csv](reports/independent_daily_incremental/daily_ic.csv)、[ic_summary.csv](reports/independent_daily_incremental/ic_summary.csv) | 每日 IC 与日期序列推断 |
| [all_policy_periods.csv](reports/independent_daily_incremental/all_policy_periods.csv)、[policy_summary.csv](reports/independent_daily_incremental/policy_summary.csv) | 全部方案、缺失期间、分段、双方换手和主动收益 |
| [signal.parquet](reports/independent_daily_incremental/signal.parquet)、[contract.json](reports/independent_daily_incremental/contract.json) | 测试期全部合格股票的 date、asset、entry_date、exit_date、score，以及分数、收益和费用口径 |
| [manifest.json](reports/independent_daily_incremental/manifest.json)、[verification.json](reports/independent_daily_incremental/verification.json) | 输入输出与代码哈希、未来扰动和选择隔离核验 |

## 7. 如何运行

完整因子实验沿用本页开头建立的根环境。

首次或断点续采先确认 [300 股名单](reports/empirical_v4_qlib/cohort_source.csv) 存在，再执行采集。中途中断后使用同一份配置和数据目录继续，检查 `checkpoint.json` 中每只股票的状态与来源错误。

~~~powershell
..\.venv\Scripts\python.exe scripts\collect_independent_daily.py --config configs\real_research_incremental.yaml
~~~

已有完整缓存时直接从下面的 `run` 开始。只想验证现有归档则运行 `verify`。正常结束会打印 `verification passed`，并在实验目录中写入 `verification.json`。

~~~powershell
..\.venv\Scripts\python.exe scripts\run_real_research.py run --config configs\real_research_incremental.yaml
..\.venv\Scripts\python.exe scripts\run_real_research.py verify --config configs\real_research_incremental.yaml
~~~

成功文件校验 SHA 后复用，失败信息保留。run 要求 300 个成员均已被访问。修改股票池、采集选择或研究协议时使用新实验目录。

verify 检查输入、输出和代码哈希。把 2022-06-30 后 OHLC、量额乘 1.73，确认此前分数与资格逐值相同。再把 2023 主动收益改为 999，确认验证选择与原记录一致。

## Qlib 模型对照

[empirical_v4_qlib.yaml](configs/empirical_v4_qlib.yaml) 以同一固定 300 股名单、Qlib 日频子集和已有 BaoStock 缓存为输入。请求区间为 2015–2022 年。公共快照的日历缺口和价格归一化接缝进入审计，跨价格段的标签保留为空。部分成交额是代理量。其余数据处理见 [Qlib 适配器](src/robust_alpha/data/qlib_public.py)。

六个输入为五日反转、二十日反转、二十日低波动、120–20 日动量、负向量能冲击 $-\ln(V_t/\overline V_{t-20:t-1})$ 和日内反转 $-\ln(C_t/O_t)$。每日把合格截面因子百分位从 $(0,1]$ 映射到 $(-1,1]$。标签同为未来五个开盘到开盘区间的简单收益，训练目标使用当日有效标签的截面 z 分数。

2019 年按正的验证 RankIC 均值和 Holm p≤0.05 筛选等权因子组合。Ridge 和 HGB 每年重新拟合，用该年开始前至多 756 个交易日窗口内的已成熟标签，并让每个训练日总权重相同。测试逐年覆盖 2020、2021、2022 年。配置给定两个模型的超参数。输出位于 reports/empirical_v4_qlib/，包含预测、逐年 IC、配对比较、分组收益与成本情景、覆盖和来源审计。[模型实现](src/robust_alpha/empirical_v4.py) · [逐年 IC](reports/empirical_v4_qlib/annual_ic.csv) · [配对比较](reports/empirical_v4_qlib/paired_comparison.csv)

在本目录准备 data/empirical_v4/cohort.csv、data/qlib_public/ 的子集和相应来源缓存后运行。需要下载 Qlib 子集时，使用同一命令的 fetch 阶段。

~~~powershell
..\.venv\Scripts\python.exe scripts\run_empirical_v4.py run --config configs\empirical_v4_qlib.yaml
..\.venv\Scripts\python.exe scripts\run_empirical_v4.py verify --config configs\empirical_v4_qlib.yaml
~~~
