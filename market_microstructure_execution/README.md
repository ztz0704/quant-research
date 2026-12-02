# 微观结构与执行

本项目从逐笔委托及成交/撤单消息重建盘口，预测短周期价格变化，再在延迟、容量、费用和库存约束下回放成交。Almgren–Chriss 模块以父订单和时间预算为输入，输出执行轨迹和解析成本。

## 从哪条实验开始

| 想做什么 | 数据及入口 | 跑完先看 |
|---|---|---|
| 衡量同一笔母单拆成几批更便宜 | 2026 年 5 月沪深六股的五档快照，运行 `run_parent_execution.py` | [拆单成本表](outputs/parent_execution/comparison.csv) |
| 从逐笔数据重建盘口、训练方向模型和回放成交 | 2022-06-01 深市单股消息，从 `reconstruct_public_sample.py` 开始，按[运行顺序](#9-运行顺序和产物)往下走 | [重建审计](outputs/tables/reconstruction_audit.json)、[样本外预测](outputs/tables/model_oos_summary.csv)、[模拟损益](outputs/tables/execution_summary.csv) |
| 研究冲击成本与库存风险如何影响计划 | `run_optimal_execution.py` 读取单股实验首折训练盘口与配置中的父单参数 | [解析成本与轨迹比较](outputs/tables/optimal_execution_summary.csv) |

首次在仓库根目录打开 PowerShell，进入本项目。后续命令从本项目目录运行。多日母单实验的数量、时间窗口、拆单计划和费率写在[回放实现](src/market_microstructure/optimal_execution/parent_replay.py)中。单日模型与回测读取 [base.yaml](configs/base.yaml)，两份原始逐笔文件的版本由 [public_sample.yaml](configs/public_sample.yaml) 固定。

~~~powershell
Set-Location .\market_microstructure_execution
uv --directory .. sync --locked --dev
~~~

## 五分钟母单执行成本

在 2026 年 5 月 6 日至 29 日的公开五档快照上，比较五分钟内等量释放 2 批或 10 批的主动成交计划。6 股、18 日共 531,531 条原始快照。4,860 个预定窗口中，4,811 个具有合格的起止报价，每个窗口各模拟一个独立买单和一个有可售库存的卖单。两种计划共享起止时间、母单数量、盘口与费率。[行情来源](https://huggingface.co/datasets/cooronxon/AShareTickData) · [逐文件版本与哈希](outputs/parent_execution/sources.json) · [覆盖表](outputs/parent_execution/coverage.csv)

| 母单股数 | 10 批平均成本 | 2 批平均成本 | 2 批节省 | 取消最低佣金后 2 批节省 |
|---:|---:|---:|---:|---:|
| 1,000 | 22.11 bp | 9.79 bp | 12.32 bp | −0.21 bp |
| 5,000 | 9.73 bp | 8.75 bp | 0.98 bp | −0.26 bp |
| 10,000 | 8.75 bp | 8.62 bp | 0.13 bp | −0.22 bp |

1,000 股是主对照，大单是后续规模敏感性检查。表中每个交易日等权。按连续三个交易日为块重采样，1,000 股平均节省的 95% 区间为 [12.13, 12.52] bp。把对手方一档可用深度从 10% 收紧至 5%，节省仍为 11.73 bp。股票间存在差异，例如 300274 的卖单平均多花 0.54 bp。对 10,000 股母单，2 批与 10 批的平均成交比例分别为 98.06% 和 98.35%。[成本对照与成交量](outputs/parent_execution/comparison.csv) · [分股票与方向](outputs/parent_execution/by_asset_side.csv)

![不同母单规模和最低佣金下的拆单成本差异](outputs/parent_execution/schedule_cost.png)

窗口从 09:35 和 13:05 起按五分钟排列，最后一组分别在 11:30 和 14:55 截止。起止中间价取当时最近一条双边有效且不超过六秒的快照。买卖方向各自独立回放，各批在等长时间段中点释放，最早一秒后按下一有效报价尝试，按百股取整，未成交数量继续参与后续尝试至截止。每次有成交的尝试按一笔独立委托计费，因此实际付佣笔数可能多于释放批数。假定资金或已结算库存充足，历史行情不受模拟订单影响。

成本为相对起始中间价的成交价差、费用及剩余股数按截止中间价计算的机会成本之和，除以母单起始金额。滑点为固定 0.1 bp 加成交量占对手一档深度比例乘 1 bp，另计该比例平方根乘 1 bp 的冲击。佣金为成交金额的 3 bp，每笔最低 5 元，双边过户费 0.1 bp，卖出另计 5 bp。所有费率、盘口可用比例及传输延迟均为模拟假设。18 个交易日来自同一个月份。

**首次下载。** 下载器读取固定版本的元数据，将 108 个 Parquet 保存到 `data/raw/mirro_ex/L1_snapshot/日期/`，并生成 `outputs/parent_execution/sources.json`。终端显示 `Verified 108 files` 表示文件内容已通过校验。原站连接超时时，可把下载命令改为 `..\.venv\Scripts\python.exe scripts\fetch_execution_quotes.py --endpoint https://hf-mirror.com`。两条命令使用同一固定版本和文件身份。

~~~powershell
..\.venv\Scripts\python.exe scripts\fetch_execution_quotes.py
~~~

**从缓存回放并读取主结果。** 已有文件和清单时从此处开始；回放入口会再次校验本地文件的 SHA256。股票日数据缺失或报 `Changed quote file` 时，重新运行下载器校验并补齐缓存。

~~~powershell
..\.venv\Scripts\python.exe scripts\run_parent_execution.py
Import-Csv .\outputs\parent_execution\comparison.csv |
    Where-Object { $_.parent -eq '1000' -and [double]$_.cap -eq 0.1 } |
    Format-Table metric, ten, two, ten_minus_two, ci_low, ci_high
~~~

先读 `shortfall_bp`。它给出相对起始中间价的总执行成本，`ten_minus_two` 为正表示 2 批节费。再读 `zero_floor_bp`，它沿用相同成交、按比例佣金和其他费用，只去掉单笔最低佣金。`filled` 是每笔母单平均成交股数，除以 `parent` 才是成交比例。`commission_yuan` 的单位为元。

若要检查均值来自哪些股票，可打开 [by_asset_side.csv](outputs/parent_execution/by_asset_side.csv)，`side=1` 为买、`side=-1` 为卖；`positive_share` 是 2 批成本较低的配对比例。该表和[逐日结果](outputs/parent_execution/daily.csv)对应 1,000 股、10% 深度上限的主情景。每种规模与容量对应的逐笔母单结果保存在 [parent_orders.parquet](outputs/parent_execution/parent_orders.parquet)。[已实现的固定盘口与未成交情形测试](tests/test_parent_replay.py)

## 1. 输入、处理与输出

| 阶段 | 输入 | 输出 | 入口 |
|---|---|---|---|
| 重建 | data/raw/szse_public/ 的 orders.csv、trans.csv | data/raw/ashare_orderbook.parquet 和重建审计 | [reconstruct_public_sample.py](scripts/reconstruct_public_sample.py) |
| 校验与特征 | 原始盘口 Parquet、盘口层数和窗口配置 | data/processed/ashare_orderbook.parquet、ashare_features.parquet 和数据审计 | [prepare_data.py](scripts/prepare_data.py) · [build_features.py](scripts/build_features.py) |
| 时序训练 | 盘口特征、未来中间价标签、训练与验证窗口 | data/processed/predictions.parquet、逐折模型、折边界和预测诊断 | [train_signal.py](scripts/train_signal.py) |
| 执行回放 | 盘口与样本外分数，延迟、参与率、费用和账户参数 | outputs/backtests/ 对应模式的 orders、fills、events、closed_lots Parquet，以及执行与损益表 | [run_backtest.py](scripts/run_backtest.py) |
| 最优执行 | 父订单股数、时间预算、首折训练盘口、风险厌恶和冲击参数 | 执行轨迹、预期成本与成本方差、参数来源及审计 | [run_optimal_execution.py](scripts/run_optimal_execution.py) |

## 2. 实际数据是什么

### 2.1 公开逐笔样本

来源为公开仓库 Agnes252/LOB-Reconstruction，固定提交 12c60567d4a20aece2dd6e27f63e30339ec233e7 的 data_test 目录。版本、原下载地址和 SHA256 记录在 [public_sample_manifest.json](outputs/tables/public_sample_manifest.json)。

| 数据 | 规模/主要字段 |
|---|---|
| orders.csv | 365,025 行；日期、证券、通道、序号、接收时间、订单类型、方向、价格、股数 |
| trans.csv | 324,007 行；相同身份字段，买卖委托号、成交/撤单类型、成交价和股数 |
| 预先指定研究范围 | 000400.SZ，2022-06-01，通道 2011；222,651 条消息 |
| 重建输出 | 14,179 个一秒五档快照；价格为人民币元，数量为股 |

原始文件还包含其他证券。研究先固定证券范围，再过滤出该证券，未使用其他证券的后续表现选择它。它仍只是单证券单日公开样本，缺少官方盘口快照复核。

### 2.2 怎样重建，为什么这样排序

[reconstruction.py](src/market_microstructure/data/reconstruction.py) 的顺序：

1. 按 SecurityID 选证券，要求单证券、单日期、单通道，共享 ApplSeqNum 不重复。
2. 委托和成交合并后按通道序号回放。ReceiveDateTime 从上海时间转为 UTC；如接收时间倒退，用截至该条的累计最大值作为可用时间，并记录修正。
3. 委托以订单号保存，价位以整数“分”聚合，避免浮点价格键误差。
4. 类型 2 为限价委托；类型 1 市价委托不编造挂单价格；类型 3 使用当时同侧最优价。实际成交/撤单消息才能减少对应订单量。
5. 本供应商导出中 TradeType=0 为成交、1 为撤单。缺失订单号、超量扣减等计入审计，不从未来消息补造过去状态。
6. 在一秒网格终点输出截至该时刻已收到的消息。消息恰在终点时先处理再输出；静默区间保留盘口，但区间成交统计重置。
7. 只输出上海连续时段 09:30—11:30、13:00—14:57 内的端点；买卖任一侧不足五档或盘口交叉则跳过并计数，不补造深档或模拟成交清除交叉。

现有 [reconstruction_audit.json](outputs/tables/reconstruction_audit.json) 记录 41 个交叉快照被跳过。序号有间隙可能来自同通道其他证券，不能直接把间隙数说成目标证券丢包数。

### 2.3 清洗后的盘口字段

每行含 timestamp、asset、session_id、bid/ask_price_1…5、bid/ask_size_1…5，及上一秒成交量、带方向量、成交次数、成交均价等。AM/PM 分会话，滚动特征和标签不跨午休。

[data/validation.py](src/market_microstructure/data/validation.py) 检查全局时间有序、同证券时间唯一、层级连续、价格为正、数量非负、买价严格递减/卖价严格递增、买一低于卖一。默认 invalid_policy=raise；显式 drop 模式也须报告原因，且删除比例不得超过配置上限 1%。

## 3. 盘口特征的具体公式

令 b、a 为买一/卖一价，B、A 为对应数量。下列计算只用当前及过去快照。

### 3.1 中间价、价差、不平衡和微价格

$$
m_t=(a_t+b_t)/2,\quad spread_t=a_t-b_t,\quad
spread^{bp}_t=10^4\frac{a_t-b_t}{m_t}.
$$

$$
I_{1,t}=\frac{B_t-A_t}{B_t+A_t},\qquad
micro_t=\frac{A_tb_t+B_ta_t}{B_t+A_t}.
$$

总深度为零时 I=0、micro=m。microprice_deviation_bps=10,000×(micro−m)/m。

例如买一 9.99、卖一 10.01、买量 300、卖量 100，则中间价 10、价差 20 bp、I=0.5、微价格 10.005，比中间价高 5 bp。买量更大时微价格偏向卖价。

默认五档距离衰减。买档权重 α_k=1/[1+(b_1−b_k)/spread]，卖档 β_k=1/[1+(a_k−a_1)/spread]：

$$
I_{5,t}=\frac{\sum_k\alpha_kB_{k,t}-\sum_k\beta_kA_{k,t}}
{\sum_k\alpha_kB_{k,t}+\sum_k\beta_kA_{k,t}}.
$$

普通 total_depth 为五档未加权总量，log_depth=ln(1+total_depth)。

### 3.2 订单流与历史状态

最优报价 OFI 单步贡献为：

$$
e_t=\mathbf1(b_t\ge b_{t-1})B_t-\mathbf1(b_t\le b_{t-1})B_{t-1}
-\mathbf1(a_t\le a_{t-1})A_t+\mathbf1(a_t\ge a_{t-1})A_{t-1}.
$$

order_flow_imbalance 为过去 50 个快照 e 的和除以当前五档总深度。另有：

| 特征 | 定义 |
|---|---|
| return_1_bps | 10,000×(m_t/m_(t−1)−1) |
| realized_vol_bps | 10,000×sqrt(mean(过去 50 个快照简单收益²))；RMS，不是去均值标准差 |
| spread_change_bps | 相邻快照价差 bp 差 |
| depth_change_pct | 总深度相对变化 |
| imbalance_change | 相邻 I_1 差 |
| trade_intensity | 过去 50 个快照内“发生过成交”的比例；不是每秒成交笔数 |
| signed_volume_imbalance | 滚动带方向成交量之和/滚动总成交量，无成交时为零 |

默认滚动最少 10 个观测，预热缺失保留。只有显式特征白名单进入模型；标签、未来收益、重建审计量或合成真值不会自动成为数值预测列。

## 4. 标签、模型和样本外验证

### 4.1 标签

默认预测同证券、同会话之后十个可用快照的中间价收益：

$$
y_t^{bp}=10^4\frac{m_{t+10}-m_t}{m_t}.
$$

若中间有被跳过快照，十个可用事件不保证恰好十秒。也支持 horizon_ms，以第一次不早于 t+Δ 的观测作为终点；事件和毫秒窗口只能选一个。

三分类阈值为 0.5 bp：收益大于阈值为 +1，小于负阈值为 −1，其余为 0。二分类时中性样本缺失，不被当成下跌；末尾不足未来观测时标签保持缺失。

### 4.2 模型和分数

| 模型 | 实际行为 |
|---|---|
| linear | OLS 预测未来收益 bp，再令 signal=tanh(预测值/2 bp) |
| logistic | L2 Logistic 预测三类概率，signal=P(上涨)−P(下跌) |
| forest | 60 棵分类树、最大深度 5、叶节点至少 40 样本，概率同样变成方向分数 |

每折管线先用训练集的中位数填补特征缺失，再用训练均值/标准差缩放；验证和测试使用冻结的变换。不会用测试数据估计填充值。Logistic 的 C=1 是正则强度的倒数。

### 4.3 时间切分

默认 expanding：最初 2,500 个唯一时间戳训练，之后 500 个验证、750 个测试，每次推进 750 个时间戳。训练/验证边界各留 10 事件 embargo，并要求 label_end 早于相应切分截止。所有同时间戳证券同属一个分区。

当前模型参数预先固定；验证用于评价及重要性，不在测试样本上搜索阈值。测试预测保留无成熟标签的行，计算准确率、balanced accuracy、AUC、误差、IC 时再按合法标签评价。

线性系数的统计量使用逐证券 HAC 回归；随机森林重要性在验证集置换。结果不是独立日期的重复实验，不能从单日事件数推导跨年度稳定性。

## 5. 分数怎样变成订单

默认阈值 θ=0.20、最大目标库存 1,000 股、单次请求最多 100 股：

$$
Q_t^*=\begin{cases}1000,&signal>\theta\\-1000,&signal<-\theta\\0,&其他\end{cases},\qquad
q_t=\operatorname{clip}(Q_t^*-Q_t,-100,100).
$$

这是通用策略层的目标；A 股现金模式随后限制不借券、不透支、买单 100 股整手、卖出仅限较早交易日买入的可卖库存。因此负目标不意味着本样本会真的卖空。

事件循环先按新中间价估值原库存，再处理此前到达的订单，然后由当前分数生成新订单。默认一事件延迟，订单到达时重新根据目标和持仓计算数量，避免过时订单突破库存上限。零延迟的执行分支也有明确顺序。

买单提交按整手约束，但成交容量可使一笔部分成交为整数股，不要求每笔 fill 都是 100 股。收盘清算也受 T+1、容量和现金规则限制，不强制把不可卖库存“变现”。

## 6. 主动成交、被动成交与成本

### 6.1 Taker

买入使用到达时卖一，卖出使用买一。最大实际量为对手一档深度的 10%：

$$
|q^{fill}|=\min(|q^{request}|,0.1D^{opposite}).
$$

滑点与临时冲击每股价格量为：

$$
slip=P\frac{c_0+c_d|q|/D}{10^4},\qquad
impact=P\frac{c_I}{10^4}(|q|/D)^{1/2}.
$$

配置 c_0=0.10 bp、c_d=1 bp、c_I=1 bp。买价加 slip+impact，卖价减去它们；外部行情不因本策略成交而永久改变，故这里只是外生回放上的临时冲击情景。

### 6.2 Maker

被动单固定在到达时限价，必须等后续事件，且出现符合价格条件的对向成交或报价穿越才可尝试成交。概率为：

$$
p_{fill}=\operatorname{sigmoid}\left[
\beta_0+\beta_I\{intensity+\ln(1+flow/50)\}
-\beta_B\,side\,I_1-\beta_Q\ln(1+queue/1000)
\right].
$$

默认 β_0=−1、β_I=1、β_B=1.5、β_Q=1。队列位置只是近似；这些系数未由自身真实订单拟合，是敏感性参数。不会用成交后的未来 markout 决定当时能否成交。

订单有十事件有效期，可在信号变化时撤销。相同时间不能“挂单后立即成交”。单纯 mid 模式则是无费用中间价成交的理论上界，产物明确标注。

### 6.3 佣金和税费

真实样本配置的 maker/taker 佣金均为 3 bp、最低每订单 5 元、卖出附加 10 bp、过户附加 0.1 bp。这是 2022-06-01 样本的配置假设，其他日期和账户应另行配置。

部分成交按同一 order_id 累计成交额计算最低佣金，本次只收累计应收额减已收额：

$$
commission_{cum}=\max(5,0.0003\,notional_{cum}),\quad
fee_{increment}=commission_{cum}-commission_{paid}+other\_fees.
$$

A 股现金模式不使用 maker 返佣假设。

## 7. 损益和库存怎样核对

成交股数 q 带买正卖负符号：

$$
Cash_{new}=Cash_{old}-qP^{fill}-fee,\quad
Q_{new}=Q_{old}+q,\quad
Equity=Cash+\sum_iQ_im_i.
$$

完整损益桥为：

$$
NetPnL=RealizedGrossAlpha+InventoryMTM-SpreadCost-Fees-Slippage-Impact.
$$

库存由 FIFO 批次保存，已平仓和未平仓估值分别报告；InventoryMTM 已包含在总损益中，不能再加一次。

本地 [execution_summary.csv](outputs/tables/execution_summary.csv) 中，logistic/taker 净损益约 803.41 元，期末仍有 940 股、已平仓批次为零；同规则 always_long/taker 净损益约 857.29 元。空账户只有一个交易日，T+1 下当日买入不能卖出，表现主要含持仓估值，不足以证明完成了短周期往返套利。

单日样本不输出有跨日含义的年化 Sharpe。maker 较高的模拟收益也需要与未校准成交概率、同父订单完成率和剩余库存一起读。

## 8. 最优执行如何计算

该部分研究一个已持有且可卖的假设父订单，不是前述空账户信号回放。设总卖量 X=10,000 股，20 个间隔，T=20 秒，τ=T/N，剩余库存 x_0=X、x_N=0、每段卖量 n_k=x_(k−1)−x_k。

离散价格与执行时序假设为：

$$
\widetilde S_k=S_{k-1}-h-\eta n_k/\tau,\qquad
S_k=S_{k-1}+\sigma\sqrt{\tau}z_k-\gamma n_k.
$$

h 是半价差，σ 单位为元/√秒，η 为元·秒/股，γ 为元/股。计划的执行损失均值与方差：

$$
E[C]=hX+\frac{\eta}{\tau}\sum_kn_k^2+
\frac{\gamma}{2}\left(X^2-\sum_kn_k^2\right),\qquad
Var(C)=\sigma^2\tau\sum_{k=1}^{N}x_k^2.
$$

最小化 E[C]+λVar(C)。令 a=η/τ−γ/2>0、b=λσ²τ，内部库存满足：

$$
-a x_{k-1}+(2a+b)x_k-a x_{k+1}=0.
$$

[almgren_chriss.py](src/market_microstructure/optimal_execution/almgren_chriss.py) 用三对角求解；λ=0 或 σ=0 时为线性库存轨迹，即 TWAP。a≤0 直接拒绝，不裁剪成表面可行计划。

σ 和半价差仅从第一折测试前的真实训练行情估计，排除午休/隔夜跳跃；VWAP_style 用历史时钟相位平均量预测，不用未来实际成交量。η=0.00002、γ=0.000001 为配置情景参数，并非真实订单冲击估计。

比较 TWAP、VWAP_style、前置、后置和最优轨迹，均用同父订单和时间预算。用最大余数法将子单取整为 100 股并保持总量；这不是整数最优解。解析成本没有盘口容量、券商最低佣金或真实成交承诺，应与事件执行实验分开解释。

## 9. 运行顺序和产物

**首次准备单日逐笔数据。** 已有 `data/raw/szse_public/orders.csv`、`trans.csv` 和 `outputs/tables/public_sample_manifest.json` 可直接重建。首次获取时运行下列命令，脚本先探测行情来源，再获取固定提交中的两个 CSV 并校验哈希。

~~~powershell
..\.venv\Scripts\python.exe scripts\probe_ashare_sources.py --historical-sample
~~~

在本目录沿用上方环境，按顺序运行单日研究。运行会重新生成对应模型、回测表和报告；公开样本核验还需要保留原始文件及其清单。

~~~powershell
uv --directory .. sync --locked --dev
..\.venv\Scripts\python.exe scripts\reconstruct_public_sample.py
..\.venv\Scripts\python.exe scripts\prepare_data.py
..\.venv\Scripts\python.exe scripts\build_features.py
..\.venv\Scripts\python.exe scripts\train_signal.py
..\.venv\Scripts\python.exe scripts\run_backtest.py
..\.venv\Scripts\python.exe scripts\run_optimal_execution.py
..\.venv\Scripts\python.exe scripts\generate_report.py
..\.venv\Scripts\python.exe scripts\verify_artifacts.py
~~~

已有重建盘口可从 prepare_data 开始。最优执行读取 train_signal 写出的首折时间审计。核验检查原始哈希、预测时序、成交账本恒等式和报告引用的产物。若需核验 notebook 执行结果，先运行 scripts/verify_notebooks.py，再用 scripts/verify_artifacts.py --require-notebooks。

| 产物 | 含义 |
|---|---|
| [reconstruction_audit.json](outputs/tables/reconstruction_audit.json)、data_audit.json | 原消息、异常、快照与删除审计 |
| [model_oos_summary.csv](outputs/tables/model_oos_summary.csv)、fold_audit.csv | 样本外预测效果和合法时间边界 |
| outputs/tables/signal_decay.csv、signal_half_life.csv | 多预测期限的分数衰减 |
| outputs/tables/execution_summary.csv、pnl_decomposition.csv | 成交、成本、库存和损益核对 |
| outputs/tables/robustness_summary.csv | 延迟、费用、深度、价差等情景 |
| outputs/tables/optimal_execution_summary.csv、optimal_execution_trajectories.csv | 解析成本和计划轨迹 |
| outputs/tables/optimal_execution_audit.json、verification_summary.json | 训练期参数来源与产物核验 |

[synthetic_validation.yaml](configs/synthetic_validation.yaml) 用于合成场景工程检查，使用自己的输出目录。公开逐笔样本用于单日研究回放。
