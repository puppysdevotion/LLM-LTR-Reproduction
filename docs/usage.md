# 正式数据处理与复核

使用组长已处理的数据时，只需在项目根目录运行 python check_data.py。校验程序只读文件，无需额外安装库。缺少数据时请从组内交接包中复制 data/processed、data/features 两个目录。保留原始文件编码和行序，不要用 Excel 重新保存 CSV。

## 重新生成一份独立结果

在已激活的 Python 环境中执行以下命令。首次运行需联网获取数据与分词词表。

    python -m pip install -r requirements-data.txt
    python run_data.py --alpaca --size 50000 --seed 42 --out runs/alpaca50k
    python check_data.py runs/alpaca50k

生成的数据放在 runs/alpaca50k 下。只在整组切换版本时统一替换结果。正式运行环境为 Python 3.12.16，详细依赖版本见 results/tables/data_manifest.json。读取转换器时请对齐 scikit-learn 1.8.0。

原始数据与条件见 [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)。本项目仅供组内课程研究。每条指令拼接非空上下文后作为输入。使用 cl100k_base 统计输入和回答长度，输出长度整除 10 得到桶号。固定种子抽样后划分，使用训练集拟合 TF-IDF。详见 [DATA.md](../DATA.md)。
