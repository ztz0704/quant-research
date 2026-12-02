# A 股量化研究

本仓库实现日频因子筛选、样本外收益预测、约束组合与逐笔执行回放，并提供本地盘点、行情核验和人工订单规划工具。

## 第一次运行

建议先跑一次五分钟母单实验。它有独立的数据下载器，从下载到读出结果使用仓库统一的 Python 环境。想先看结论，可以直接打开[拆单成本图](market_microstructure_execution/outputs/parent_execution/schedule_cost.png)和[四项实证结果](#四项实证结果)。

**1. 打开 Windows PowerShell，进入本仓库根目录。** 此处应同时看到四个研究目录和 `alpha_research_playbook`。以下标有“根目录”的命令都从这里开始，进入子项目后的命令以该项目的 README 为准。

~~~powershell
Get-Location
Get-ChildItem -Directory -Name
uv --version
~~~

首次安装 uv 可运行 `winget install --id=astral-sh.uv -e`，重新打开 PowerShell 后再检查版本。根目录的 [pyproject.toml](pyproject.toml) 将四个研究包注册为 uv workspace 成员，根 [uv.lock](uv.lock) 固定同一套依赖。四个项目及操作工具共用根目录的 Python 3.12 解释器。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

**2. 从根目录建立共享环境。** 已有可用的本地环境可以从第 3 步开始。

~~~powershell
uv sync --locked --dev --python 3.12
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sys, robust_alpha, financial_ml, risk_aware_portfolio, market_microstructure; print(sys.executable)"
~~~

**3. 在同一个终端复算拆单成本。** 首次运行先下载固定版本的 108 个五档盘口文件。已有完整缓存和 `outputs/parent_execution/sources.json` 时，跳过下载行即可离线回放。

~~~powershell
Push-Location .\market_microstructure_execution
..\.venv\Scripts\python.exe scripts\fetch_execution_quotes.py
..\.venv\Scripts\python.exe scripts\run_parent_execution.py
Import-Csv .\outputs\parent_execution\comparison.csv |
    Where-Object { $_.parent -eq '1000' -and [double]$_.cap -eq 0.1 -and $_.metric -eq 'shortfall_bp' } |
    Format-Table parents, days, ten, two, ten_minus_two
Pop-Location
~~~

应读到 **9,622 对母单、18 日、10 批成本 22.11 bp、2 批成本 9.79 bp**。最后一列是前者减后者，正数表示分两批节省成本。这里的 1 bp 等于母单股数乘起始中间价所得金额的 0.01%。下载失败或需要查看单股明细时，见[执行项目上手说明](market_microstructure_execution/README.md#从哪条实验开始)。

## 接着运行哪个项目

| 想回答的问题 | 从哪里开始 | 第一次完整重建的依赖 |
|---|---|---|
| 因子在实际选股范围内还有预测力吗？ | [因子发现](Robust_Alpha_Discovery/README.md#先复算低波动因子) | 固定名单、交易日历、逐股日线和采集检查点 |
| 两个模型结合起来能提高预测力吗？ | [金融机器学习](nonstationary_financial_ml/README.md#先复算模型融合) | 风险项目的 60 股日线缓存，开盘实验使用同一解释器启动风险子进程 |
| 控制换手后，收益改善有多少来自节费？ | [风险组合](risk_aware_portfolio/README.md#先看交易成本归因) | 收盘实验先建真实收益面板，开盘实验使用 ML 产生的输入包 |
| 给定同一笔订单，怎样拆单更便宜？ | [微观结构与执行](market_microstructure_execution/README.md#从哪条实验开始) | 多日五档报价，或单日逐笔委托与成交文件 |
| 工作区里已有的数据能复算哪些结果？ | [操作工具](alpha_research_playbook/README.md#从现有缓存复算三项日频结果) | 三项复算所需的七个输入文件及缺失时的生成入口 |

一次同步会把四个本地包以可编辑方式装入根环境。根目录的命令用 `.\.venv\Scripts\python.exe`，进入任一项目或操作工具目录后用 `..\.venv\Scripts\python.exe`。两者指向同一文件。要完整重建日频整合实验，先在风险项目生成日线缓存和收盘收益面板，再运行 ML 开盘实验。ML 会写出风险输入包并启动风险子进程。独立收盘组合的成本归因还需要运行风险项目的 `validate_ashare.py`。300 股因子实验可以独立运行。

### 从根目录验证共享环境

下面的 PowerShell 命令让四个项目和操作工具分别从自己的目录运行测试，全程使用同一个解释器。

~~~powershell
$researchPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
$projects = 'market_microstructure_execution', 'Robust_Alpha_Discovery', 'nonstationary_financial_ml', 'risk_aware_portfolio', 'alpha_research_playbook'
foreach ($project in $projects) {
    Push-Location $project
    try {
        & $researchPython -m pytest -q
        if ($LASTEXITCODE -ne 0) { throw "$project 测试失败" }
    } finally {
        Pop-Location
    }
}
~~~

本次共享环境验证共通过 324 项测试，其中执行 59 项、因子 101 项、机器学习 47 项、组合 96 项、操作工具 21 项。下面的四项研究另用行情和归档输入复算，可分别核对实验输出。

## 四项实证结果

| 实验 | 样本与比较 | 观察结果 |
|---|---|---|
| [执行成本](market_microstructure_execution/README.md#五分钟母单执行成本) | 6 股 18 日，在相同五分钟窗口比较 1,000 股母单分 2 批和 10 批主动成交 | 每笔最低佣金 5 元时，2 批平均节省 12.32 bp。取消最低佣金后，10 批平均节省 0.21 bp |
| [因子在实际选股范围内的表现](Robust_Alpha_Discovery/reports/liquidity_universe_check/summary.csv) | 固定原有低波动信号，逐日按过去 20 日平均成交额选取最活跃 100 股，再匹配五日收益标签 | 2023 年 236 日平均 RankIC 为 0.0742，四个季度均为正，全体合格股票为 0.0817 |
| [预测模型等权融合](nonstationary_financial_ml/outputs/oos_rank_blend/summary.csv) | 在 60 股实验的相同样本外预测上，每日将岭回归和梯度提升树的截面排名等权平均 | 294 日融合 RankIC 为 0.0109，岭回归为 0.0158。逐日配对差为 −0.0048，95% 区间为 [−0.0147, 0.0050] |
| [组合成本归因](risk_aware_portfolio/outputs/ashare/paired_cost_check/summary.csv) | 2023 年独立收盘组合的 241 个收益日，比较同风险约束下启用和关闭成本惩罚 | 每日平均直接节费 0.61 bp，95% 区间为 [0.56, 0.66] bp。净收益差为 +1.00 bp/日，区间为 [−1.07, 3.14] bp |

后三项为对既有历史实验的追加检验，区间按连续十个交易日为块进行 5,000 次循环重采样。融合权重固定为各半，模型原有预测保持样本外时序，追加比较与原研究使用同一批测试日。[低波动季度明细](Robust_Alpha_Discovery/reports/liquidity_universe_check/quarters.csv) · [融合逐折明细](nonstationary_financial_ml/outputs/oos_rank_blend/folds.csv)

开盘事件账本另有估值缺口。按策略、费用和证券列出首次无法核算的持仓事件后，等权基准的首项出现在 2022-10-13 的宝钢股份。公司披露当日每股派发税前现金红利 0.18 元。原账本缺少逐项核验的公司行动输入，全窗口基准仍只有 11/294 个有效收益区间。[持仓事件清单](risk_aware_portfolio/outputs/ashare/paired_cost_check/first_unresolved_by_asset.csv) · [公司分红公告](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=9125681&stockid=600019)

已有研究产物时，在仓库根目录运行以下命令，一次复算因子、模型和组合三项追加检验。脚本正常结束后直接读取三张结果表即可，每次运行会更新对应的派生 CSV。[输入清单和排错](alpha_research_playbook/README.md#从现有缓存复算三项日频结果)

~~~powershell
.\.venv\Scripts\python.exe .\alpha_research_playbook\deployment\evaluate_daily_evidence.py
Import-Csv .\Robust_Alpha_Discovery\reports\liquidity_universe_check\summary.csv
Import-Csv .\nonstationary_financial_ml\outputs\oos_rank_blend\summary.csv
Import-Csv .\risk_aware_portfolio\outputs\ashare\paired_cost_check\summary.csv
~~~

## 数据与产物所在目录

| 项目 | 输入 | 输出 |
|---|---|---|
| [因子发现](Robust_Alpha_Discovery/README.md) | 固定 300 股名单、交易日历、复权 OHLC、成交量额和采集清单 | 每日因子分数、IC/RankIC、配置选择、扣费组合收益和可复核的信号 |
| [金融机器学习](nonstationary_financial_ml/README.md) | 60 股新浪原始日线缓存、市场日历、行业、股本和复权因子 | Ridge/HGB 逐折模型、样本外分数、校准预期收益和风险输入包 |
| [风险组合](risk_aware_portfolio/README.md) | ML 风险输入包，或独立收盘收益研究使用的 A 股面板和信号 | 风险矩阵、约束权重、股数和现金事件账、收益归因与风险诊断 |
| [微观结构与执行](market_microstructure_execution/README.md) | 深市逐笔委托与成交/撤单，或符合字段约定的多档盘口 | 五档快照、短周期预测、订单与成交账、损益分解和执行计划 |
| [操作工具](alpha_research_playbook/README.md) | 固定配置与现有文件、指定日期与代码，或目标权重、报价、账户和日历 | 本地盘点、行情来源审计、订单建议与现金预留 |

## 项目如何连接

ML 会把同一收益期限的日期、证券、分数、校准收益和可用时间写入风险输入包。风险项目用匹配期限的已成熟收益估计风险，在收盘形成目标权重并换算为股数，在下一开盘按输入状态和成交情景回放。订单规划器可接收整理成模板格式的目标权重，还需要同一决策的原始报价、账户和日历。盘口项目在独立的逐笔样本上研究成交与执行。

| 研究入口 | 决策和收益时间 | 样本 |
|---|---|---|
| 因子发现 | $t$ 日收盘形成分数，考察 $O_{t+6}/O_{t+1}-1$，五个开盘到开盘区间 | 2015–2023；固定 300 股队列，288 股取得行情 |
| ML 与开盘事件组合 | $t$ 日 18:00 决策，ML 标签为 $O_{t+2}/O_{t+1}-1$，组合在开盘以原始价格记账 | 固定 60 股新浪缓存，历史整合 |
| 独立日频风险组合 | 由日频面板估计风险，使用下一交易日收盘收益推进账本 | 固定 60 股新浪缓存 |
| 微观结构 | 默认预测同一会话内后续第 10 个可用快照的中间价变动，另按订单延迟回放成交 | 000400.SZ，2022-06-01，14,179 个一秒五档快照 |
| 母单执行成本 | 五分钟内等量释放 2 批或 10 批，以起始中间价衡量实现差额，剩余股数按截止中间价计入机会成本 | 2026 年 5 月，沪深 6 股、18 日、4,811 个合格窗口 |

$t+k$ 指交易日序号。因子和 ML 的排序分数都是无量纲的。例如分数 0.8 表示排名或模型输出，校准后的预期收益 0.001 才表示对应期限的预期简单收益为 0.1%。连接输入时须对齐证券、交易日、可用时间、复权方式和收益期限。

## 核心计算

1. **清洗与时间对齐。** 按日历定位入场和退出，保留缺失观测。拟合时检查标签可用时间，确保训练只使用截止时点之前已成熟的收益。
2. **评价信号。** 每天按证券算分数与未来收益的 Pearson IC、秩相关 RankIC。再按日期做 HAC 或日期块重采样，并在预先定义的检验族内修正 p 值。
3. **校准与优化。** ML 用独立验证切片学习分数到收益的映射。风险组合结合预期收益、因子协方差、特异风险和交易成本，求受单股、行业、风格、换手和跟踪误差约束的权重。
4. **记账与核验。** 日频组合按成交额或权重差扣费，整段 L1 换手为 $\sum_i|\Delta w_i|$。盘口回放逐笔更新现金和库存，再以中间价计价。数据清单、合约与核验文件记录具体运行的身份和覆盖。

## 常见运行问题

在 VS Code 或 PyCharm 选择解释器时，选仓库根目录的 `.venv\Scripts\python.exe`。从原来有多个环境的工作区迁移时，在新终端执行一次根目录的同步命令。子项目中历史锁文件用于回查旧实验；当前安装和新运行的依赖身份由根 `uv.lock` 决定。旧模型归档保留其原始环境记录，需要重新校验模型、代码和原始数据身份时按各项目的完整重建步骤生成新归档。

| 现象 | 先检查什么 | 怎么继续 |
|---|---|---|
| 找不到 `.venv\Scripts\python.exe` | 用 `Get-Location` 确认当前是根目录还是项目目录 | 回到根目录执行 `uv sync --locked --dev`。使用 README 中的解释器完整路径，可以直接运行脚本 |
| 提示找不到 `market_microstructure`、`financial_ml` 等包 | 检查 `sys.executable` 和导入包的 `__file__` 是否指向当前仓库 | 在根目录重新执行共享环境同步，使用根 `.venv` 中的解释器运行入口 |
| 可以打开汇总 CSV，但复算报 `FileNotFoundError` | 读取异常中的文件名。Git 副本和已采集的本地工作区可能含有不同的原始缓存 | 按项目指南补生成缺少的上游文件。例如缺少开盘样本外预测，应运行 ML 开盘实验 |
| 换目录后开盘回放指向旧路径，或归档校验提示 `Stale` | 查看 ML 输入包 `contract.json` 中的 `output_directory` 及对应实验清单 | 按 [ML 的本地重建步骤](nonstationary_financial_ml/README.md#输入文件产物与复现) 生成本机合约和清单 |
