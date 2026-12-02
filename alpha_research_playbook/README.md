# 操作工具

本目录提供三项日频实验的追加检验、本地研究盘点、近期日线来源检查和人工订单规划。订单规划器接收目标权重、账户、当前原始报价和交易日历，输出可供人工复核的限价、股数和现金预留。

各研究入口见[仓库总览](../README.md)。

## 从现有缓存复算三项日频结果

第一次想复核最新的日频结果，使用 `deployment/evaluate_daily_evidence.py`。它按顺序检查因子选股范围、模型融合和组合成本归因，同时输出首次未解决持仓事件清单。盘口的多日母单实验有独立的数据和入口。[执行项目上手说明](../market_microstructure_execution/README.md#从哪条实验开始)

从仓库根目录进入本目录。工具使用仓库根环境中的 pandas、NumPy、SciPy 和 PyArrow。首次使用时执行 `uv` 一行，已有该环境时直接检查输入。

~~~powershell
Set-Location .\alpha_research_playbook
uv --directory .. sync --locked --dev
$factorRun = '..\Robust_Alpha_Discovery\reports\independent_daily_incremental'
$mlRun = '..\nonstationary_financial_ml\outputs\research_v3\historical_integration'
$riskRuns = '..\risk_aware_portfolio\outputs\ashare\backtests\experiments'
$requiredFiles = @(
    "$factorRun\features.parquet"
    "$factorRun\daily_ic.csv"
    "$mlRun\oos_predictions.parquet"
    "$mlRun\oos_model_daily_ic.csv"
    "$riskRuns\cost_penalty_0.0\returns.parquet"
    "$riskRuns\cost_penalty_1.0\returns.parquet"
    "$mlRun\portfolio\portfolio_orders.parquet"
)
$requiredFiles | ForEach-Object { [pscustomobject]@{ Found = Test-Path $_; File = $_ } } | Format-Table -AutoSize
~~~

| 缺失的输入 | 生成方法 |
|---|---|
| 因子 `features.parquet`、`daily_ic.csv` | 在因子项目运行默认增量研究的 `run` 阶段。[采集、研究与核验](../Robust_Alpha_Discovery/README.md#7-如何运行) |
| ML `oos_predictions.parquet`、`oos_model_daily_ic.csv` 或 `portfolio_orders.parquet` | 从风险项目准备新浪缓存后，运行 ML 的开盘收益实验，等待同一次运行的风险子进程完成。[开盘实验命令](../nonstationary_financial_ml/README.md#输入文件产物与复现) |
| 两个 `cost_penalty_*/returns.parquet` | 使用风险项目的真实收盘面板运行 `validate_ashare.py`，由其参数实验写出两组逐日账本。[收盘组合命令](../risk_aware_portfolio/README.md#运行与复核) |

七项均为 `True` 后运行下段。脚本正常结束时标准输出为空，退出码为 0，结果写回各研究项目。脚本依次写表；若中途报错，应先看最后一个异常涉及的输入，前面阶段已有表并不代表这次全部完成。

~~~powershell
..\.venv\Scripts\python.exe .\deployment\evaluate_daily_evidence.py
if ($LASTEXITCODE -ne 0) { throw '日频复算未完成，请查看上方异常。' }
Import-Csv ..\Robust_Alpha_Discovery\reports\liquidity_universe_check\summary.csv | Format-Table
Import-Csv ..\nonstationary_financial_ml\outputs\oos_rank_blend\summary.csv | Format-Table
Import-Csv ..\risk_aware_portfolio\outputs\ashare\paired_cost_check\summary.csv | Format-Table
~~~

读表时对照 `series`、`mean` 和 `dates`。因子表的 `liquid_100` 应为 0.0742、236 日，模型表的 `blend_minus_ridge` 应为 −0.0048、294 日，组合表的 `fee_saving_bp` 应为 +0.6096、241 日。前两张表衡量排序相关性，组合表以 bp/日计量。每个输出目录还保留逐日明细，便于从汇总值追到具体日期。[复算脚本](deployment/evaluate_daily_evidence.py)

## 1. 输入与输出

| 工具 | 输入 | 输出 |
|---|---|---|
| [日频实验复算](deployment/evaluate_daily_evidence.py) | 上方七份研究产物 | `liquidity_universe_check/`、`oos_rank_blend/` 和 `paired_cost_check/` 中的日度、分组与配对表 |
| [研究盘点](check_readiness.py) | 本地工作区、预设配置、面板 Parquet 和结果 CSV | outputs/readiness.json，记录配置、面板覆盖和已有结果 |
| [近期行情核验](deployment/recent_data_probe.py) | 六位证券代码、最后完成的交易日、回看窗口 | 不复权日线、来源清单、字段与单位审计 |
| [订单规划](deployment/order_planner.py) | 目标权重 CSV、原始报价 CSV、账户 JSON、交易日历 CSV、规划时间 | plan.json 和 order_proposals.csv，记录建议数量、限价、现金预留和原因 |
| [组合复算](deployment/replay_v3_risk_stage.py) | 已完成的整合实验、同配置和变更后的风险实现 | 风险输入包、重算的组合结果和清单 |
| [整合实验绘图](deployment/render_v3_report.py) | 已完成整合实验的数值产物及核验记录 | 组合和模型比较图、figure_lineage.json |

这些脚本与四个研究项目共用仓库根目录的 Python 3.12 环境。

## 2. 本地盘点具体做什么

[check_readiness.py](check_readiness.py) 读取预设的本地配置和已有结果表。它从 Parquet 只读取时间和资产列，统计行数、证券数、时间范围和重复键，再汇总目标表是否存在。主要输出字段如下。

~~~text
outputs/readiness.json
  checked_at_utc
  workspace
  projects[]
  integration_blockers[]
~~~

盘点范围由脚本里的 definitions 固定。因子读取 akshare_smoke.yaml 对应结果，风险读取 ashare.yaml，盘口与 ML 各读取本项目的 base.yaml。300 股因子研究和 ML 开盘事件整合各有自己的清单。[因子清单](../Robust_Alpha_Discovery/reports/independent_daily_incremental/manifest.json) · [ML 清单](../nonstationary_financial_ml/outputs/research_v3/historical_integration/experiment_manifest.json)

在本目录运行。首次使用下列命令前，先按本页开头同步根目录共享环境。盘点表中的简介和限制随脚本内置的旧实验配置，单股单日的备注对应 2022 年的逐笔实验；多日母单实验的覆盖请看[单独的覆盖表](../market_microstructure_execution/outputs/parent_execution/coverage.csv)。

~~~powershell
uv --directory .. sync --locked --dev
..\.venv\Scripts\python.exe check_readiness.py
~~~

## 3. 近期行情检查用了什么数据

recent_data_probe.py 对指定证券串行探测腾讯、Eastmoney 的真实不复权日线，默认回看 30 个自然日。使用独立子进程限制单来源等待时间，保留原始错误、依赖版本、来源代码身份和数据哈希。

输入日期必须通过 --expected-last-session 明确给出，不能用本机工作日推断交易所开市日；脚本只允许最近十四日内、非未来日期。它是来源探测，不是认证交易日历或新信号生成器。

标准列为 date、open、high、low、close、volume、amount。价格为元、量为股、额为元。Eastmoney 手数乘 100；腾讯在 AKShare 1.19.1 且源码仍存在特定单位分支时，对 000 开头股票追加 100 倍修正，版本和源码条件必须同时满足，避免重复转换。

### 3.1 如何检查数据

除唯一日期、请求范围、末日一致、有限值、OHLC 为正、量额非负和量额零值一致外，还检查：

$$
low_t\le\min(open_t,close_t),\qquad
high_t\ge\max(open_t,close_t).
$$

量额隐含均价为：

$$
VWAP_t^{implied}=\frac{amount_t}{volume_t}.
$$

活跃日要求该值位于 [0.98×low,1.02×high]。例如价格约 10 元，成交额 1,000 万元、成交量 100 万股，隐含均价为 10 元；若把 1 万“手”误当股数，结果会变成 1,000 元，可据此发现百倍单位错误。

此项只是单位/几何审计，不能证明完整成交带正确，也不能将复权历史价作为实时执行价。

查看参数并执行时，填写已确认的最后交易日：

~~~powershell
..\.venv\Scripts\python.exe deployment\recent_data_probe.py --help
$lastSession = Read-Host '输入已确认的最近完成交易日，格式 YYYY-MM-DD'
..\.venv\Scripts\python.exe deployment\recent_data_probe.py --expected-last-session $lastSession --symbols 600000 000001
~~~

默认写入新的 `outputs/recent_data_<UTC时间戳>/`。产物包含来源原始与标准化 Parquet、manifest.json、report.md 和 audit_code.py。逐来源记录请求结果、字段检查、数据哈希和失败原因。

## 4. 订单规划需要四类输入

[order_planner.py](deployment/order_planner.py) 按普通沪深主板现金股票及连续交易时段的配置规则规划。证券代码为六位字符串，保留前导零。

| 输入 | 必需内容与单位 |
|---|---|
| [target_weights.csv](deployment/templates/target_weights.csv) | asset、target_weight（净值比例）、signal_asof（带时区） |
| [execution_quotes.csv](deployment/templates/execution_quotes.csv) | asset、quote_at、reference_price、bid、ask、upper_limit、lower_limit、suspended、price_adjustment |
| [account_snapshot.json](deployment/templates/account_snapshot.json) | 来源、快照时间、账户权益、可用现金、持仓股数、可卖股数、未结订单和用户/券商费用政策 |
| [calendar.csv](deployment/templates/calendar.csv) | date、is_open，明确包含执行日期，日期唯一 |

账户 source 只能为 broker_export 或 paper_ledger；open_orders 必须明确为 []。账户里每只持仓必须在目标表中出现，缺席不代表要求卖出；要退出需显式 target_weight=0。目标权重非负、逐股不超上限、总和不超 1。

报价必须同日、不复权（price_adjustment=none），价格符合 0.01 元最小单位，买卖价在输入涨跌停范围内。报价和状态必须覆盖全部目标资产；未知 suspended 不会变成 false。

模板提供字段和空值占位。account_snapshot.json 的 policy 对象需填四个参数。以下为计算示例。

~~~json
{
  "policy": {
    "fee_reserve_bps": 10,
    "minimum_commission": 5,
    "cash_buffer": 1000,
    "max_position_weight": 0.10
  }
}
~~~

以上只是解释字段的假设示例，不是默认费率或仓位建议；实际值由账户/券商和目标规则提供。

## 5. 下单数量的完整计算

### 5.1 时间与状态门槛

执行时间必须带时区，换算为 Asia/Shanghai。允许 09:30≤时间<11:30，或 13:00≤时间<14:57，且输入日历明确开市。默认报价不超过 30 秒、账户不超过 60 秒、信号不超过 96 小时；信号严格早于执行时间，未来和过期数据均报错。

### 5.2 目标股数

设权益 E、目标权重 w_i、参考价 P_i、当前持股 H_i：

$$
Q_i^{target}=100\left\lfloor\frac{w_iE}{100P_i}\right\rfloor,\qquad
\Delta Q_i=Q_i^{target}-H_i.
$$

所有目标以参考价换算，实际买单限价用 ask，卖单限价用 bid。参考价和可成交价不同会使预计执行权重偏离原目标，因此计划同时保留取整后目标及假设成交后的持仓。

### 5.3 买单与现金预留

初始剩余可用现金 C=max(0,cash_available−cash_buffer)。停牌、ask≤0 或 ask≥upper_limit 时不建议买入。该规划器未读取盘口深度，建议量并不是可成交量保证。

令最小佣金 F、预留费率 c=fee_reserve_bps/10,000，按代码的保守公式：

$$
Q^{afford}=100\left\lfloor
\frac{\max(0,C-F)}{100\,ask(1+c)}
\right\rfloor,
$$

$$
Q^{buy}=\min\{100\lfloor\Delta Q/100\rfloor,Q^{afford}\},\qquad
Reservation=Q^{buy}ask+\max(F,cQ^{buy}ask).
$$

有建议买量时立即扣减剩余预留现金，不借用尚未成交卖单的预计收入。多个资产按代码字典序分配现金，这是确定性的操作约定，不是按收益最优分配。

假设权益 10,000 元、目标 20%、参考价 10、ask=10.01、可用现金充足、最低佣金 5 元、预留 10 bp：目标和买量均为 200 股，预留 200×10.01+max(5,2.002)=2,007 元。该例与机械测试一致。

### 5.4 卖单与可卖库存

卖量不能超过券商给出的 sellable_quantity：

$$
Q^{sell,raw}=\min(-\Delta Q,Sellable).
$$

一般向下取整为 100 股。只有目标为零且全部现有持仓均可卖、此次全部退出时，允许一次性卖出不足整手的尾数。例如总持仓 250 股、可卖 100 股，退出目标只能建议卖 100；总量和可卖均为 250 时，可建议完整卖出 250。

停牌、bid≤0 或 bid≤lower_limit 时阻止卖出。T+1 在此通过真实账户可卖量体现，不由工具猜测当日哪些库存已结算。

### 5.5 输出后的复查

$$
H_i^{projected}=H_i+Q_i^{buy}-Q_i^{sell},\qquad
w_i^{projected}=H_i^{projected}P_i/E.
$$

若仍超单股上限则写入风险复核原因。该工具没有重新求解行业、风格、跟踪误差或换手约束；整手取整、现金不足或不可卖库存改变仓位后，需要使用组合模块再检查。

## 6. 怎样运行，输出表示什么

先复制模板到自己的输入目录，填写真实、同一时点的数据；输出必须是一个尚不存在的新目录。在本目录运行：

~~~powershell
$executionAt = Read-Host '输入执行规划时间，例如 YYYY-MM-DDTHH:MM:SS+08:00'
..\.venv\Scripts\python.exe deployment\order_planner.py --targets inputs\target_weights.csv --quotes inputs\execution_quotes.csv --account inputs\account_snapshot.json --calendar inputs\calendar.csv --execution-at $executionAt --output outputs\my_order_plan_001
~~~

inputs/ 是需自行准备的输入目录，非仓库已有演示数据。执行示例不会自动创建真实账户或行情。

| 输出 | 内容 |
|---|---|
| plan.json | 状态、执行时间、输入/代码 SHA256、订单行、剩余现金与限制 |
| order_proposals.csv | 当前/可卖/目标股数、请求/建议数量、限价、预留现金及原因 |
| 行状态 proposed | 已生成建议数量和限价，待人工复核 |
| 行状态 blocked / no_change | 已阻止该证券建议并记录原因，或当前持仓已等于取整目标 |
| 总状态 proposals_require_risk_review | 输入通过检查，已写建议表和带哈希的计划 |
| 总状态 blocked、退出码 2 | 输入校验失败时，将原因写入 plan.json |
| ready_for_live=false、risk_review_required=true | 输出仍需结合真实账户和风险规则复核 |

每次规划使用新输出目录，保留对应的输入和代码身份。

## 7. 实验记录与复算

[research_protocol.txt](deployment/templates/research_protocol.txt) 用于在看结果前登记数据身份、窗口、因子公式、方向、开发/验证/测试区间、成本和通过标准。它是填写模板，不是已冻结的新实验。

[replay_v3_risk_stage.py](deployment/replay_v3_risk_stage.py) 的两个位置参数为 ML 配置路径和已有实验目录。它要求完整归档、相同配置、输入、协议及产物哈希一致，并要求实现变化只涉及风险项目。通过后，复制已核验的研究面板和预测，在配置指定的新目录重建风险包并计算组合。

[render_v3_report.py](deployment/render_v3_report.py) 从 ML 的 outputs/research_v3/historical_integration/ 读取组合结果和模型比较。它要求实验已完成且有 verification.json，图形和 figure_lineage.json 写入 ML 的 outputs/v3_validation/v3_figures/。

机械例子在 deployment/test_deployment.py，覆盖整手、最低佣金、T+1、零股退出、涨跌停拒绝、过期和复权报价、现金不借用未成交卖出收入。这些是假设数据上的实现检查，不是实盘收益证据。
