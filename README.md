# LLM-LTR-Reproduction

六人课程项目 · [Efficient LLM Scheduling by Learning to Rank](https://github.com/hao-ai-lab/vllm-ltr) · NeurIPS 2024

## 从这里开始

组长已完成数据处理。正式实验使用 Stanford Alpaca 的 50,000 条样本，按 40,000 / 5,000 / 5,000 划分训练、验证与测试集。以已有回答长度作为代理标签，调度仿真按时间步计量。模型训练、调度算法和对比实验仍需各负责人实现。

| 你拿到的内容 | 操作 |
|---|---|
| 组内完整压缩包 | 在本目录执行 python check_data.py。通过后可直接使用本地数据 |
| 仅克隆的 GitHub 仓库 | 从组长获取同版 data/processed 和 data/features，放入同名目录，再执行校验 |
| 需要重新运行 | 参考[正式流程](docs/usage.md)，输出到单独目录 |

## 交接给各模块

- 排序预测使用 data/processed 和 data/features。通过 scipy.sparse.load_npz 读取矩阵，按原行序与 CSV 配对，分批送入模型。仅加载可信来源的转换器。
- 调度仿真取 data/processed/test.csv，按 request_id 关联模型预测。测试集包含 5,000 条，可从中固定抽取相同的请求子集做不同负载的对照。
- 实验分析与报告使用 [分布统计](results/tables/length_stats.csv)、[三张统计图](results/figures) 和 [版本清单](results/tables/data_manifest.json)。输入和输出长度的相关性不能代替模型预测得分。

[安装](docs/installation.md) · [接口约定](docs/interface.md) · [分工](docs/division.md) · [数据处理代码说明](DATA.md)

运行 python main.py 只会检查合成数据。请勿把旧版特征、预测文件或权重混入本次实验。
