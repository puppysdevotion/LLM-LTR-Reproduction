# 安装与协作

Windows 下从项目根目录打开 PowerShell，建议 Python 3.10 或 3.11。

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install scipy scikit-learn joblib
    .\.venv\Scripts\python.exe main.py --features

以上足够检查预处理。开发其余模块时再执行以下命令。

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

各组员克隆主仓库，各自从 main 新建分支，例如 git switch -c feature/data。提交自己的目录后发起合并请求，由组长整合。
