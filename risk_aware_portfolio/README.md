# 风险组合

本项目把排序分数或预期收益转换为受风险、仓位和交易约束的目标权重，并记录现金、持仓、收益及归因。

| 运行入口 | 输入 | 主要输出 |
|---|---|---|
| [开盘事件组合](scripts/run_research_v3.py) | ML 生成的 risk_inputs/ | 逐日目标、开盘订单与持仓事件、收益覆盖、组合和风险诊断 |
| [独立收盘收益研究](scripts/validate_ashare.py) | [ashare.yaml](configs/ashare.yaml) 与 60 股收盘收益面板 | 日频风险快照、权重、收益、归因和约束诊断 |

## 先看交易成本归因

第一次上手可以先回答一个问题：保持同一组风险约束，在优化目标中加入交易成本惩罚，最终省下了多少费用？以下从仓库根目录开始，第一行进入本项目。首次运行同步仓库共享环境，其中包含真实数据采集依赖。已有根环境时可直接查看下面三项输入。

~~~powershell
Set-Location .\risk_aware_portfolio
uv --directory .. sync --locked --dev
~~~

~~~powershell
Test-Path .\outputs\ashare\backtests\experiments\cost_penalty_0.0\returns.parquet
Test-Path .\outputs\ashare\backtests\experiments\cost_penalty_1.0\returns.parquet
Test-Path ..\nonstationary_financial_ml\outputs\research_v3\historical_integration\portfolio\portfolio_orders.parquet
..\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, '../alpha_research_playbook/deployment'); from evaluate_daily_evidence import portfolio_evidence; portfolio_evidence()"
Import-Csv .\outputs\ashare\paired_cost_check\summary.csv | Format-Table
~~~

前两份收益表来自[独立收盘回测的参数实验](#运行与复核)。第三份订单表来自[ML 开盘实验](../nonstationary_financial_ml/README.md#输入文件产物与复现)，用于生成首次估值中断清单。脚本先写成本归因，再读订单表，三项齐备才能完成全部输出。

`mean`、`ci_low`、`ci_high` 的单位是 **bp/收益日**。2023 年的两组组合有 241 个共同收益日，调仓日也完全对应。按同一日配对，程序逐日校验下面的净收益恒等式，再按十日块重采样。[逐日归因](outputs/ashare/paired_cost_check/daily.csv) · [结果与区间](outputs/ashare/paired_cost_check/summary.csv)

| 字段 | 怎么读 | 当前日均值 |
|---|---|---:|
| `gross_delta_bp` | 启用惩罚后，持仓毛收益相对原组合的变化 | +0.38985 |
| `fee_saving_bp` | 原组合费用减去启用惩罚后的费用 | +0.60956 |
| `fee_capital_effect_bp` | 费用占用资金后，该部分资金少赚或少亏的收益差 | +0.00037 |
| `net_delta_bp` | 前三项相加，等于启用惩罚后的净收益差 | +0.99978 |

日均节费的 95% 区间为 **[0.56, 0.66] bp**，净收益差的区间为 **[−1.07, 3.14] bp**。在[绩效总表](outputs/ashare/tables/performance_summary.csv)中比较 `Risk-Aware Portfolio` 和 `Risk-Aware + TC`，平均每次调仓双边换手从 31.41% 降至 7.96%。这里的日均差、调仓日换手与净值曲线的复合年化收益各有不同分母。

## 开盘事件组合

### 输入

| 输入包文件 | 必需信息 |
|---|---|
| panel.parquet | 证券、日期、交易所、原始开收盘价和可用时间、可买卖状态、成交比例、公司行动字段、风险暴露和收益标签 |
| calendar.parquet | 每个交易所的交易日，用于下一个开盘、收益区间和最后一次退出 |
| signals.parquet | 决策日期和证券、Ridge/HGB、score、expected_return、rev、模型版本、特征与决策时刻、拟合及校准截止时间和收益口径 |
| contract.json | 输入文件和实现的 SHA256、决策日历、组合及风险参数、输出目录和执行情景 |

ML 的 expected_return 是 $O^*_{t+2}/O^*_{t+1}-1$ 的预期小数收益。入口校验信号覆盖和模型时间线，同日两模型须覆盖同一证券范围。风险估计可读取已成熟的历史标签，交易决策只使用当时可见的状态与信号。[ML 包生成](../nonstationary_financial_ml/README.md#输入文件产物与复现) · [接口校验与组合入口](src/risk_aware_portfolio/backtest/research_v3.py)

### 风险、权重与事件账

1. 每个历史决策日使用当时的行业及 size、momentum_20、volatility_20、illiquidity_20 暴露，对该日对应的开盘区间收益做截面 WLS。当前快照取标签可用时间不晚于当天 18:00 的回归结果，至少 63 次，最多 126 次。因子协方差与特异方差使用 EWMA。某股不足 20 个残差观测时，配置允许用历史残差方差的截面 90% 分位数作为先验并记录；之后向截面中位数收缩，构造 $\Sigma=XFX^\top+D$。[开盘风险实现](src/risk_aware_portfolio/risk/open_model.py)
2. 排序策略将反转、Ridge 或 HGB 的前 20% 证券等权。优化策略直接使用校准收益和对应开盘风险矩阵，使用收盘估值计算交易前权重，按日生成目标。优化器沿用下文的仓位、敞口和风险约束，并设单股最小目标权重为 0.000001。基准是当日共同股票池的等权、零费用组合。费用情景为实际成交额的 0、5、10、20 bp，成本惩罚只在对应策略的目标函数启用。
3. 18:00 根据原始收盘价、净值和费用预留把目标权重换成股数。次个交易日 09:30 按原始开盘价和输入的可成交比例回放，先卖出已结算库存，再用可用现金为买单按统一比例分配资金。回放允许小数股数。开盘重新按行情、状态和公司行动检查；未完成的订单留在队列中，可由下一次目标取消或替换。
4. 对带符号成交股数 $q$，现金变化为 $-qP_{\rm open}-fee$，库存变化为 $q$。每次开盘用现金加持仓市值核算净值，检查交易后净值等于交易前净值减费用。终端尝试清算并记录剩余库存。未知公司行动或缺失估值会阻断完整收益，完整窗口要求体现在 performance_status 中。[事件实现](src/risk_aware_portfolio/backtest/open_events.py)

### 输出与运行

默认随 ML 实验写入 outputs/research_v3/historical_integration/portfolio/。现有历史整合使用原生日线状态推导的全额成交情景。现有等权基准只有 11/294 个有效收益区间，完整窗口绩效字段留空。[已有组合产物](../nonstationary_financial_ml/outputs/research_v3/historical_integration/portfolio/portfolio_performance.csv)

| 输出 | 内容 |
|---|---|
| portfolio_targets、portfolio_decisions、actual_fill_constraint_audit | 目标权重、求解状态、约束余量和实际成交权重约束 |
| portfolio_orders、portfolio_events、portfolio_holdings | 委托、拒绝、成交和未成交，开盘现金/净值事件，持仓和在途数量 |
| portfolio_periods、portfolio_performance、portfolio_attribution | 区间净收益、费用、覆盖、结果状态和归因 |
| open_risk_snapshot_audit、risk_calibration_daily、risk_manifest.json | 风险可用时间、残差先验、预测及实现风险、输入输出哈希 |

想追踪开盘估值为何中断，可在[首次未解决持仓事件表](outputs/ashare/paired_cost_check/first_unresolved_by_asset.csv)中筛选 `strategy=Benchmark_equal`。首项为 `sh600019`、2022-10-13、`corporate_action_unknown`。持仓记录确认该日受影响的股数，公司公告给出每股税前 0.18 元；完整事件账还要覆盖其他持仓的公司行动和现金到账。当前等权基准有效收益区间为 11/294，`performance_status` 记录了这个覆盖缺口。[开盘区间绩效](../nonstationary_financial_ml/outputs/research_v3/historical_integration/portfolio/portfolio_performance.csv) · [公司披露](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=9125681&stockid=600019)

通常由 ML 入口调用风险子进程。已有输入包、只想单独回放时，在本目录先检查合约的绝对输出路径。旧工作区迁移过的包应先从 ML 开盘入口重建，本机新生成的结果会落在下面的预期目录。运行将更新该目录的组合产物。

~~~powershell
$run = (Resolve-Path '..\nonstationary_financial_ml\outputs\research_v3\historical_integration').Path
$bundle = Join-Path $run 'risk_inputs'
$contract = Get-Content (Join-Path $bundle 'contract.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($contract.output_directory -eq (Join-Path $run 'portfolio')) {
    ..\.venv\Scripts\python.exe scripts\run_research_v3.py --bundle $bundle
} else {
    Write-Output "当前合约指向 $($contract.output_directory)，请从 ML 项目的开盘入口生成本机合约。"
}
~~~

## 独立收盘收益研究

以下公式的收益为日频小数，协方差为日频收益平方。年化跟踪误差预算进入约束时换算为日频。

### 面板输入与处理

#### 固定 60 股和新浪原始缓存

[ashare_universe.csv](configs/ashare_universe.csv) 声明 60 股和六个业务组：银行、其他金融、消费、工业、资源公用、科技医疗。它是研究者回溯指定的篮子，不是历史指数成员数据，业务组也不是认证的 PIT 行业。

采集范围为 2022-01-01—2023-12-29。原始价格、股数、后复权因子和必要的历史流通 A 股数据由 [sina.py](src/risk_aware_portfolio/data/sina.py) 直接保存响应，再使用 AKShare 相关解码器处理。每个响应有地址、抓取时间、SHA256；缓存复用前校验哈希。

| 输入 | 标准化与用途 |
|---|---|
| OHLC、volume、amount | 原始报价与量额，保留真实日期，不接受库隐式补齐行情 |
| outstanding_share | 上游万股单位乘 10,000；普通接口缺失时可使用有日期的流通 A 股历史 |
| hfq_factor | 按供应商生效日期向后 as-of 拼接，不使用未来事件 |
| 交易日历 | 由 sh000001 原生报价日期形成该实验参考日历 |
| 停牌声明 | [ashare_suspensions.csv](configs/ashare_suspensions.csv)，包含停牌日期与公告日期 |

股本代理的类别随来源记录；close×outstanding_share 不应一概描述为已认证总市值。生效日期可得不等于当年公开/修订时间已核证，清单明确 pit_certified=false。

#### 缺口和停牌

[insert_suspension_marks](src/risk_aware_portfolio/data/suspensions.py) 只对已声明且公告不晚于停牌日的缺口允许估值延续。停牌行沿用此前 OHLC 估值，成交量和金额为零，tradable=false、native_quote=false；复权估值也按此前值延续。

未知缺口报错，不删除股票，也不把它自动解释为停牌。缺少更早估值、停牌声明与原生报价矛盾、日期重复、非正原生价格/量都会报错。

调仓当日如有任一证券停牌，推迟整批周度调仓，并在后续可交易日重试。

#### 复权收益与特征

[ashare.py](src/risk_aware_portfolio/data/ashare.py) 使用：

$$
P_t^*=C_t^{raw}a_t,\quad r_t=P_t^*/P_{t-1}^*-1,\quad
M_t=C_t^{raw}S_t,\quad turn_t=V_t/S_t.
$$

其中 a 为后复权因子，S 为来源声明的股数。风格和信号的原始定义：

| 列 | 原始公式 |
|---|---|
| size | ln(M_t) |
| momentum | ln(P*_(t−21))−ln(P*_(t−126)) |
| volatility | std(r_(t−62),…,r_t)，ddof=1 |
| liquidity | ln(mean(turn_(t−20),…,turn_t)) |
| alpha | −[ln(P*_t)−ln(P*_(t−5))] |

market_cap 和所有这些特征随后整体滞后一交易日，记录 feature_asof；当前 return 不滞后。每股去掉固定预热 127 行，处理后本地面板为 2022-07-15—2023-12-29、357 日×60 股=21,420 行。随后还需风险回归预热。评价决策从 2023-01-03 开始，后续日收益共 241 期。

价格收益是公司行动的复权代理，没有单独核对每笔分红、送转和结算现金。alpha 是固定五日反转管线信号，不能仅凭它被使用就称为已发现有效 alpha。

### 信号到预期收益

默认先在当日截面做 MAD 截尾，再标准化：

$$
x^{clip}=\operatorname{clip}(x,m-5\times1.4826MAD,m+5\times1.4826MAD),\qquad
\mu_i=0.0006\,z_i.
$$

m 为中位数、MAD 为绝对偏差中位数，z 使用总体标准差；风险项目 MAD 为零时返回中位数常数。固定 0.0006 表示“每一个 z 分数对应 6 bp 日预期收益”的事前尺度假设，不是从当前评价样本估计出的校准关系。

若开启中性化，回归到截距、行业和指定风格，取残差后再 z 标准化、乘同一尺度。raw_input、raw_alpha、neutralized_alpha 和 selected_alpha 都保留。

若输入本来就是历史独立校准的 expected_return，则必须使用相应契约及 input_mode=expected_return，禁止再次截尾或按 score 缩放；否则会丢失原来的收益单位。开盘和收盘收益契约还须分别匹配引擎。

### 风险模型

#### 暴露矩阵与横截面回归

暴露矩阵 X_t 包含市场截距、六行业中的五个虚拟变量，以及当日标准化的 size、momentum、volatility、liquidity。删除一个行业是为避免与截距完全共线；行业约束时重建完整六行业矩阵。

每次先用前一天暴露解释当天已实现收益：

$$
r_t=X_{t-1}f_t+\epsilon_t,\qquad
\hat f_t=\arg\min_f\sum_i\omega_{i,t-1}(r_{i,t}-X_{i,t-1}f)^2.
$$

WLS 权重为 M_i^0.5，再除以截面均值；数值求解把设计矩阵和响应各乘权重平方根。因此矩阵变换乘子相当于市值四次方根，不能重复解释为再加一次市值权重。

停牌证券不参与该日横截面拟合，但持仓和残差网格保留。用秩揭示最小二乘检查可识别性，保存秩、条件数和加权 R²。

#### 因子协方差与特异风险

至少 63 次实际回归后才产生风险快照，最多使用最近 126 日。默认 EWMA 衰减 λ=0.94。由旧到新的标准化权重为 a_k∝λ^(n−1−k)，Σa_k=1。

$$
\bar f=\sum_k a_k f_k,\qquad
F_t=\frac{\sum_k a_k(f_k-\bar f)(f_k-\bar f)^\top}{1-\sum_k a_k^2}.
$$

这是一种有限窗口、去加权均值并有修正分母的估计，不是无限递归未去均值二阶矩。sample 模式则用 ddof=1 样本协方差。

每股特异残差方差 v_i 用相同 EWMA 方法估计，再向当日截面中位数收缩：

$$
d_i=\max\{0.85v_i+0.15\operatorname{median}_j(v_j),10^{-6}\}.
$$

#### 股票风险矩阵与数值修复

当日快照预测下一日风险：

$$
\Sigma_t=X_tF_tX_t^\top+D_t,\qquad D_t=\operatorname{diag}(d_i).
$$

矩阵先检查有限值和对称性；实质不对称直接报错。对称矩阵特征分解后，对小于 10^−10 的特征值截到下限。修复前后特征值、最小值、条件数与修复标志均保存，不能静默把病态风险矩阵当正常结果。

### 约束优化

[optimizer.py](src/risk_aware_portfolio/portfolio/optimizer.py) 最大化：

$$
\max_w\ \mu^\top w-\lambda_r w^\top\Sigma w-\gamma TC(w-p).
$$

这里风险项没有额外的 1/2。p 是价格变化后、此次调仓前的持仓权重，不是上次下单权重。默认 λ_r=5、γ=1。

| 约束 | 当前真实配置 |
|---|---|
| 预算与方向 | Σw_i=1，w_i≥0 |
| 单股 | w_i≤0.03 |
| 毛敞口 | Σ\|w_i\|≤1 |
| 换手 | Σ\|w_i−p_i\|≤0.30；初始部署豁免此上限 |
| 行业 | 每个行业相对等权基准的主动权重绝对值≤0.10 |
| 风格 | 每个标准化风格的主动暴露绝对值≤0.30 |
| 跟踪误差 | sqrt[(w−b)ᵀΣ(w−b)]≤0.12/sqrt(252) |

采用 CLARABEL。目标整体乘 10,000 改善数值精度，不改变最优解。求解后独立复算每条约束余量，容差 2×10^−6；失败、不合法状态或不可行会报错，不能通过事后裁剪权重掩盖约束违例。

约束作用于调仓目标。持有期间价格漂移后，单股权重可能超过 3%；结果表的 maximum_position 因而可能高于目标上限。应结合调仓日 solver_status 和约束余量判断。

### 交易成本与自融资

当前日频成本为：

$$
TC(\Delta)=\frac{c}{10^4}\sum_i|\Delta_i|
+\frac{s_t}{10^4}\sum_i\max(-\Delta_i,0)
+\eta\sum_i|\Delta_i|^{3/2}.
$$

c=5 bp，η=0.002；配置中的历史卖出税参数为 2022-01-01 起 10 bp、2023-08-28 起 5 bp，按执行日期选择。这里说明的是该历史实验配置，不代替其他市场、日期或账户的费率输入。冲击是净值权重的简化模型，没有 ADV/参与率容量含义。

优化使用 Δ=w−p 的凸惩罚；实际记账须考虑费用本身减少投资资本，令 q 满足：

$$
q+TC(qw-p)=1,\quad \Delta^{actual}=qw-p.
$$

随后：

$$
R^{net}=q(1+w^\top r)-1,\qquad
p_i^{next}=\frac{w_i(1+r_i)}{1+w^\top r}.
$$

真实换手记录 Σ|Δactual_i|，不是半 L1。非调仓日不收费，权重自然漂移。例：空仓满仓部署且只有 5 bp 线性费，q=1/1.0005；不能先用全部资本买入、再额外扣费形成隐藏负现金。

实现见 [accounting.py](src/risk_aware_portfolio/backtest/accounting.py) 和 [transaction_cost.py](src/risk_aware_portfolio/costs/transaction_cost.py)。该入口在 t 日确定权重，用 t+1 日收盘收益推进账本。

### 归因与风险诊断

实现收益可分解为 r=Xf+ε。费用后资本比例为 q，则：

$$
R^{net}=q\,w^\top Xf+q\,w^\top\epsilon-TC.
$$

alpha_forecast=q wᵀμ 是事前预测，不是已经识别出的因果 alpha。为了核对账本，specific_after_alpha=q wᵀ(ε−μ)，所以两者相加仍为特异收益。

累计归因不是每个分量单独复利，而是每期分量乘期初净值后累加：

$$
PnL_j(T)=\sum_{t=1}^{T}NAV_{t-1}\,contribution_{j,t},\qquad
\sum_jPnL_j(T)=NAV_T-1.
$$

风险拆为因子方差 (Xᵀw)ᵀF(Xᵀw)、特异方差 Σw_i²d_i，并单列 PSD 修复可能引入的方差调整。股票对总波动的贡献为 w_i(Σw)_i/sqrt(wᵀΣw)。

还检查预测方差对实际收益波动、风险分桶、行业/风格暴露、权重集中度、约束触及频率、成本和参数扰动。Sharpe、最大回撤等只在完整连续收益链上解释。

### 输出与已有结果

同一历史日历上比较排序 Baseline、风险优化、风险+成本、以及中性化信号的风险+成本版本。排序 Baseline 持有最高 20% 约 12 股，未套用优化器的 3% 单股限制，因此不是风险预算完全相同的对照。

[performance_summary.csv](outputs/ashare/tables/performance_summary.csv) 记录的历史净年化收益约为 −6.50%、6.42%、9.13%、11.65%；这反映集中度、风险约束、中性化与交易成本处理的共同作用。不能只据这些数值断言发现独立 alpha；配对主动收益推断及覆盖须同时看。

| 产物 | 应查看什么 |
|---|---|
| data/raw/ashare/data_manifest.json | 原始文件哈希、股票池、来源和限制 |
| outputs/ashare/risk_model/ | 因子/特异收益、每日暴露和风险快照 |
| outputs/ashare/backtests/ | 目标/交易前权重、收益、暴露、信号、归因、求解器诊断的 Parquet |
| [performance_summary.csv](outputs/ashare/tables/performance_summary.csv) | 收益、波动、回撤、换手、费用和配对推断 |
| outputs/ashare/tables/ | risk_calibration、risk_contributions、industry/style exposures、solver_status、weight_sensitivity |
| [no_lookahead_checks.csv](outputs/ashare/tables/no_lookahead_checks.csv) | 实际面板前缀与未来扰动的权重逐值一致性 |

### 运行与复核

在本目录使用 Python 3.12：

~~~powershell
uv --directory .. sync --locked --dev
~~~

首次采集或明确重建真实面板：

~~~powershell
..\.venv\Scripts\python.exe scripts\fetch_ashare_data.py --config configs\ashare.yaml
~~~

已有缓存时验证输入并运行真实样本研究：

~~~powershell
..\.venv\Scripts\python.exe scripts\prepare_data.py --existing --config configs\ashare.yaml
..\.venv\Scripts\python.exe scripts\validate_ashare.py --config configs\ashare.yaml
~~~

prepare_data 默认不带 --existing 会生成合成面板；验证已有真实文件时必须显式带该参数。base.yaml 用于工程样本，输出与真实实验分开。

风险核验比较历史前缀和未来行情扰动后的过去权重，并检查约束、成本、净值及归因恒等式。
