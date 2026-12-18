# 组长使用说明 · 从原始 JSON 到组内接口

在项目根目录打开 PowerShell。推荐使用 Python 3.10 至 3.12。预处理无需显卡或 PyTorch。

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
    .\.venv\Scripts\python.exe -m unittest -v test_data

## 选择一种输入

- 已有 ShareGPT 文件时，将其放到 data/raw 后执行第一条命令。支持顶层数组 JSON、逐行 JSONL，支持 conversations/from/value 与 messages/role/content。每个对话只取第一组用户和助手消息。含 system 消息时跳过开头的 system。数据有分段时须先将原对话标识统一写入 conversation_id，避免不同片段跨集合。
- 备选方案执行第二条命令，自动下载 [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) 并核对 SHA-256。拼接 instruction 和非空 input，output 只用于计算标签。无法直连时可下载 alpaca_data.json，再用第一条命令替换文件名。请遵循原数据集使用条件。

      .\.venv\Scripts\python.exe run_data.py --input data/raw/sharegpt.json
      .\.venv\Scripts\python.exe run_data.py --alpaca

首次运行 tiktoken 需联网取得 cl100k_base 词表。以上命令二选一。已有输出时用 --out runs/trial2 另存，确认替换同名文件时才加 --overwrite。先试跑可用 --size 100 --out runs/small。保持 runs 在本地，勿添加到版本控制。

## 算法与复核

流式解析输入，剔除缺失、空答、空问、包含空字符的记录。按对话标识及提问去重，比较提问时合并空白并忽略大小写。用蓄水池抽样固定选取 50000 条，种子 42，按 8/1/1 划分。request_id 为源文件记录序号，从 1 开始，可不连续。默认长度不截断，分词采用 encode_ordinary，不额外加起止符。输出标签以 10 个 token 为一桶。现成回答长度是代理标签，并非目标 Llama 模型的实测生成长度。

与旧的 CSV 演示入口分开运行。正式流程不依赖预先统计的 requests.csv。训练集拟合字符级 TF-IDF，2 至 4 元，最多 2000 维。保存后逐行重新转换比对，检查重复请求、分桶、非有限值和行序。绘图由 run_data.py 中的 plot_lengths 完成。

| 交给谁 | 文件 | 用途 |
|---|---|---|
| 组员 1 | data/processed 下三个 CSV 和 data/features 下三个 NPZ 及 vectorizer.pkl | 模型训练、预测，保持行序一致。仅加载可信的本地转换器 |
| 组员 2 | data/processed/test.csv | 用 request_id 关联预测，不得将真实长度用作 LTR 决策输入 |
| 组员 3 | results/tables/length_stats.csv 和 results/figures 下三张 PNG | 输入、输出分布及关联散点图 |
| 组长 | results/tables/data_manifest.json | 记录版本、源文件哈希、清洗计数、划分、输入输出 Kendall τ-b 与输出校验值 |

原始数据和向量不入仓库。样本规模不足时程序会提示有效条数，调低 --size 后同步修改组内实验规模。
