# 第六章的安装、运行与复核

[第六章](../report/chapter6_analysis.md) · [分批汇总](../results/tables/summary.csv) · [图表](../results/figures) · [消融实验](../results/tables/ablation.csv) · [数值核对](../results/tables/crosscheck.csv)

## 一、安装与自检

本模块按组内接口 v1 分析第五章的调度记录。仅浏览结果、运行单元测试不需要原始训练数据。建议使用 Python 3.12 或 3.13，最低 3.10。

macOS 或 Linux 下依次执行

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-evaluation.txt
    python -m unittest -v test_evaluation
    python run_evaluation.py

Windows PowerShell 下依次执行

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
    .\.venv\Scripts\python.exe -m unittest -v test_evaluation
    .\.venv\Scripts\python.exe run_evaluation.py

上面的最后一条命令用于完整复算，需要本地项目已包含第五章的调度模块与正式输入。只有仓库代码时执行到单元测试即可。绘制中文图需要中文字体，可将环境变量 LTR_FONT 指向本机的中文 ttf 或 ttc 字体文件。

## 二、完整复算

如果第五章尚未合并，可直接用 --scheduler-root 指定组员二的项目目录，或指向组内交付包的“复算输入”目录。该目录应包含下表列出的文件。脚本在子进程中调用第五章调度器，无须重新训练模型。

    python run_evaluation.py --scheduler-root "/路径/第五章项目" --out runs/ch6_check

默认从调度项目的 results 读取主记录，可用 --input 另行指定。复算结果将保存在 --out 指定的目录。省略 --out 时刷新本项目 results/tables、results/figures 和 report 的同名文件。请另存手工修订稿。未指定 --template 时按统一版式新建 Word，合稿可传入教师模板。--word-python 可指定安装 python-docx 的另一个解释器。

要额外复核第五章表 5-2、表 5-3，请指定 --chapter5 或使用包含这两张表的核对快照的组内复算输入。仅运行第六章核对为 117 项，连同第五章表格共 172 项。

    python run_evaluation.py --scheduler-root "/路径/第五章项目" --template "/路径/写作格式模板.docx" --chapter5 "/路径/第五章.docx" --out runs/ch6_check

报告对应 2026 年 12 月 20 日的正式数据。为避免旧文字配新数值，模型分数或主结果变更后，使用 python run_evaluation.py --tables-only 生成新表和图，输出到 runs/evaluation_official/tables_only。此模式仍要求相同实验矩阵且与上游调度器回放一致。800 行简测文件缺少完整场景，无法用于正式复算。请勿通过表格软件重新保存输入 CSV。

## 三、输入来源及实验范围

| 项目内相对路径 | 来源和用途 |
|---|---|
| data/processed/test.csv | 组长测试集。正文生成使用完整测试集，交付包只保留 5,000 行编号和输入、输出长度。未改变行序和长度。 |
| results/predictions.csv | 组员一微调模型 B6 的六位小数预测分数，第五章四策略共用。 |
| results/tables/predictor_test_diagnostics.csv | 组员一监督模型 B5 的测试诊断表。用均值加 0.25 倍预测标准差复核分数，再统一到六位小数。 |
| results/tables/rl_finetune_comparison.csv | 组员一的模型阶段比较，仅取测试集 Kendall τ-b 作背景，不用代理延迟代替调度结果。 |
| config.py、src/scheduler | 组员二的第五章调度代码，独立包保留仿真所需模块，未改动规则。 |
| results/simulation_results.csv | 组员二的正式仿真记录，105,600 行。原件 SHA-256 为 267df8efceb7d8aab4bc5f0b1c7ed84a44a52a15bb112885c60b5b56ba7e78e8。 |

完整测试集和逐请求仿真数据通过组内交接提供，均不随本分支发布。独立包中的测试集已裁去原文，文件哈希与完整测试集不同，复算结果相同。

四种策略共用请求、到达时刻和并列顺序。抽样种子为 42、43、44，持续到达时用种子加 1,000 生成指数间隔，累积取整，到达率为每步 0.15 条。突发请求同时在第 0 步入队。每批 N 取 100、200、300、500，B 取 4、8、16、32。默认连续未获服务 16 步后提权，额度为 4 个实际执行步。防饥饿消融以 LTR 为基准，评分消融只在关闭提权的 LTR 下比较 B5 与 B6，沿用已训练分数。其余参数扫描限定 N=300、B=8。

## 四、代码分工和计算方法

- run_evaluation.py 负责确定输入版本、调度各阶段、二次复算并输出结果。逐请求副本仅保存在 runs/evaluation_official/records 下。
- src/evaluation/paired_replay.py 在独立进程调用第五章调度器，重建原始 CSV，再补算 26,400 行 B5 记录及五个参数点的 9,000 行记录。默认点重复验证 1,800 行，额外参数组合净增 7,200 行。主表仍只有 105,600 行。
- experiment.py 检查字段、完整性、每批行数、到达和完成时刻、四策略配对及指标公式，按组计算均值和线性插值 P90。replay.py 用合并连续执行步的方法复核全部 141,000 条记录的首 token 时刻、完成时刻和最大等待间隔。
- team.py 分别处理泊松与突发，按种子与合并口径比较策略，分解长度组贡献，做参数与单请求敏感性分析。FCFS 在队请求按到达时刻含、完成时刻不含统计，逐步核对执行量与总输出长度。
- visualize.py 从分组表生成五幅图。chapter.py 是第六章文本、表格及文献来源。word.py 负责原生公式、可编辑表格、引用域和段落格式。audit.py 读取两章 Word 表格，并对照逐请求结果和正文关键值。test_evaluation.py 提供 15 项单元测试。

总延迟 D 为完成减到达。每 token 延迟 d 为每条请求的 D 除以自身输出长度。首 token 延迟 TTFT 为首次生成减到达。最大等待间隔 W 为 TTFT 与任意两个相邻 token 生成间隔的最大值。每一项均先按请求计算，再对组内观测取均值与 P90。P90 使用排序后零起点位置 0.9 × (n−1) 的线性插值。三个种子合并后重新计算分位数，种子之间不取 P90 的平均值。

before 为基准，after 为对照。delta 等于 after 减 before，change_pct 等于差值除以 before 再乘 100，负号表示下降。图 6-2 报告降幅，因此与变化率的正负号相反。lower、equal、higher 按差值与零比较，绝对差不超过 10⁻⁹ 视为持平。负载和容量不同的观测不合并。批次重复使用请求，变化方向仅作描述。

## 五、文件索引与验收

| results/tables 下的文件 | 对应内容 |
|---|---|
| summary.csv | 按 run_id、algorithm、num_requests、batch_size 得到 384 行。每行还带 scenario、seed、记录数及四项指标的均值和 P90。 |
| pooled_summary.csv | 同负载、规模、并发、算法合并三次抽样，共 128 行。图 6-1、补充 P90 图和表 5-2 取数处。 |
| comparison.csv、comparison_runs.csv | FCFS 到 LTR、FCFS 到 LTR_FAIR、ORACLE_SJF 到 LTR 的合并及逐批成对变化。图 6-2 取 ranking。 |
| directions_seed.csv、directions_pooled.csv | 同一对照按负载和指标统计下降、持平、上升。表 6-1 使用前者。 |
| paired_fcfs.csv、by_length.csv | 相对 FCFS 提前、持平、延后条数及各长度组的统计。表 6-2 用后者。 |
| workload.csv、fcfs_queue.csv | 请求覆盖、平均长度、在队数峰值和超过容量的步数。 |
| ablation.csv、ablation_runs.csv | starvation_prevention 比较 LTR 和 LTR_FAIR，reinforce 比较 LTR_B5 和 LTR。图 6-4 和表 5-3 可追溯至此。 |
| length_contributions.csv | 图 6-3 和式（6-1）。组内配对差之和除以该配置全部观测数。按未舍入值合计，汇总后应等于全体差值。 |
| parameter_sweep.csv、parameter_runs.csv | 表 6-3 的五个参数点，每种负载分别合并和按种子列出。 |
| b5_summary.csv、rl_sensitivity.csv、rl_case.csv | 微调前逐批结果、同一 ID 跨种子累计净影响最大时的统计敏感性，以及正文个案。剔除仅用于事后重算均值。 |
| crosscheck.csv、evaluation_manifest.json | 表格和关键陈述核对、输入文件指纹、回放和环境信息。正文核对项包含数值及组合计数。 |

正式版应出现 96 个配对批次、384 行批次汇总、128 行合并统计、64 行合并消融、10 行参数扫描。使用原第五章或附带表格快照时共 172 项核对。PNG 为 360 dpi，SVG 用于放大。图 6-1 与补充图纵轴均为对数坐标。不同字体或软件版本可能改变图形边距与 Word 分页，数值以 CSV 为准。
