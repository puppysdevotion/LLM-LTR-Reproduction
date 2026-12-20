"""从第五章调度器所在项目根目录启动。按原始抽样顺序回放，保留同刻并列顺序。"""
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

# 只在独立 Python 进程内导入第五章项目，避免与调用方的 config 同名。
sys.path.insert(0, str(Path.cwd()))
from config import (REQUEST_COUNTS, CONCURRENCY_LIST, STARVATION_THRESHOLD,
                    PRIORITY_QUANTUM, POISSON_RATE)
from src.scheduler.run import (load_requests, experiment_rows, write_results,
                               arrival_times, SCENARIOS, simulate)

SEEDS = (42, 43, 44)


def run(dest, test, predictions, diagnostics, original):
    if (STARVATION_THRESHOLD, PRIORITY_QUANTUM, POISSON_RATE) != (16,4,.15):
        raise ValueError("第五章设定应为 H=16，Q=4，泊松到达率 0.15")
    if list(REQUEST_COUNTS) != [100,200,300,500] or list(CONCURRENCY_LIST) != [4,8,16,32]:
        raise ValueError("请求规模或并发设置与第五章不符")
    dest.mkdir(parents=True,exist_ok=True)
    requests = load_requests(test,predictions)
    out = dest/"replayed.csv"
    write_results(out,experiment_rows(requests, SEEDS, REQUEST_COUNTS, CONCURRENCY_LIST))
    if out.read_bytes().replace(b"\r\n",b"\n") != original.read_bytes().replace(b"\r\n",b"\n"):
        raise ValueError("重新仿真未复现原始 CSV，请先核对代码、分数、种子和文件版本")
    print("四策略完整回放与交接文件一致",sha256(out.read_bytes()).hexdigest(),flush=True)

    # B5、B6 同为单模型。取监督阶段诊断表中原始得分，统一到交付的六位小数。
    with diagnostics.open(encoding="utf-8-sig",newline="") as f:
        before = {int(r["request_id"]):round(float(r["predicted_score"]),6)
                  for r in csv.DictReader(f)}
    b5 = [replace(x,predicted_score=before[x.request_id]) for x in requests]
    def score_rows():
        for seed in SEEDS:
            sample = b5.copy()
            Random(seed).shuffle(sample)
            for kind in SCENARIOS:
                jobs = [replace(item,arrival_time=t) for item,t in
                        zip(sample,arrival_times(kind,max(REQUEST_COUNTS),seed))]
                for n in REQUEST_COUNTS:
                    for b in CONCURRENCY_LIST:
                        for r in simulate(jobs[:n],"LTR",b):
                            yield dict(run_id=f"{kind}-s{seed}-n{n}-b{b}",algorithm="LTR",
                                       num_requests=n,batch_size=b,**r)
    print("仅替换分数 B5",write_results(dest/"supervised.csv",score_rows()),flush=True)

    # 控制变量法。固定 N=300、B=8；基准 H16 Q4 在两条参数扫描中只保留一份。
    n, b = 300, 8
    for h,q in [(8,4),(16,4),(32,4),(16,2),(16,8)]:
        rows = []
        for seed in SEEDS:
            sample = requests.copy()
            Random(seed).shuffle(sample)
            for kind in SCENARIOS:
                jobs = [replace(item,arrival_time=t) for item,t in zip(sample,arrival_times(kind,n,seed))]
                for r in simulate(jobs, "LTR_FAIR", b, starvation_threshold=h, priority_quantum=q):
                    rows.append(dict(run_id=f"{kind}-s{seed}-n{n}-b{b}",algorithm="LTR_FAIR",
                                     num_requests=n,batch_size=b,**r))
        print(f"H={h} Q={q}",write_results(dest/f"h{h}_q{q}.csv",rows),flush=True)


if __name__=="__main__":
    run(*(Path(p) for p in sys.argv[1:]))
