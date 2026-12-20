"""用事件合并算法独立复核时刻和间隔。正式分析只取第五章调度器的记录。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .experiment import ALGORITHMS

THRESHOLD = 16
QUANTUM = 4


def read_inputs(test: Path, predictions: Path, diagnostics: Path):
    """按 ID 配对，B5、B6 使用相同小数位数。仅返回时长和分数。"""
    base = pd.read_csv(test, usecols=["request_id", "output_length"])
    b6 = pd.read_csv(predictions)
    b5 = pd.read_csv(diagnostics)
    for table in (base, b5, b6):
        if (len(table) != 5000 or table.request_id.isna().any() or
                not table.request_id.is_unique or set(table.request_id) != set(base.request_id)):
            raise ValueError("测试集、B5 和 B6 必须按 5000 个唯一 ID 一一对应")
    b5 = b5.set_index("request_id").loc[base.request_id]
    b6 = b6.set_index("request_id").loc[base.request_id]
    if not np.array_equal(b5.output_length, base.output_length):
        raise ValueError("B5 诊断表长度与测试集不一致")
    if not np.allclose(b5.pred_mu + 0.25 * b5.aleatoric_sigma, b5.predicted_score, atol=1e-6):
        raise ValueError("B5 得分不符合训练脚本给出的定义")
    base["B5"] = b5.predicted_score.to_numpy().round(6)
    base["B6"] = b6.predicted_score.to_numpy().round(6)
    if (not np.isfinite(base.to_numpy()).all() or (base.output_length < 1).any()
            or (base.output_length % 1 != 0).any()):
        raise ValueError("无效的长度或非有限分数")
    return base


@dataclass
class Request:
    rid: int
    arrival: int
    length: int
    score: float
    left: int
    first: int = -1
    last: int = -1
    gap: int = 0
    skipped: int = 0
    bonus: int = 0


def replay(trace, algorithm, batch_size, run_id, threshold=THRESHOLD, quantum=QUANTUM):
    """trace 为 (ID, arrival, length, score) 序列。状态不变的连续步合并执行。

    在步 t 开始时入队，步末 t+1 产生一个 token。等待阈值、量子耗尽、
    新请求到达或任务结束时重新选队。Oracle 仅使用原始总长，不按剩余长度。
    """
    if algorithm not in ALGORITHMS or min(batch_size, threshold, quantum) <= 0:
        raise ValueError("策略或参数错误")
    order = {row[0]:i for i,row in enumerate(trace)}
    jobs = sorted([Request(i, a, n, s, n) for i, a, n, s in trace],
                  key=lambda j: (j.arrival, order[j.rid]))
    if not jobs or any(j.left < 1 or j.arrival < 0 for j in jobs):
        raise ValueError("空请求或无效长度、到达时刻")
    fair = algorithm == "LTR_FAIR"
    if algorithm == "FCFS":
        key = lambda j: (j.arrival, order[j.rid])
    elif algorithm == "ORACLE_SJF":
        key = lambda j: (j.length, j.arrival, order[j.rid])
    else:
        key = lambda j: (j.bonus == 0, j.score, j.arrival, order[j.rid])
    active, t, pos = [], 0, 0
    while pos < len(jobs) or active:
        if not active:
            t = jobs[pos].arrival
        while pos < len(jobs) and jobs[pos].arrival <= t:
            active.append(jobs[pos])
            pos += 1
        active.sort(key=key)
        running, waiting = active[:batch_size], active[batch_size:]
        step = min(j.left for j in running)
        if pos < len(jobs):
            step = min(step, jobs[pos].arrival - t)
        if fair:
            for j in running:
                if j.bonus:
                    step = min(step, j.bonus)
            ordinary = [j for j in waiting if not j.bonus]
            if ordinary:
                step = min(step, threshold - max(j.skipped for j in ordinary))
            for j in ordinary:
                j.skipped += step
                if j.skipped == threshold:
                    j.skipped, j.bonus = 0, quantum
        for j in running:
            if j.first < 0:
                j.first, j.last = t + 1, j.arrival
            j.gap = max(j.gap, t + 1 - j.last)
            j.last = t + step
            j.left -= step
            j.skipped = 0
            if j.bonus:
                j.bonus -= step
        active = [j for j in running if j.left] + waiting
        t += step
    return [dict(run_id=run_id, algorithm=algorithm, request_id=j.rid,
                 num_requests=len(jobs), batch_size=batch_size, arrival_time=j.arrival,
                 first_token_time=j.first, finish_time=j.last, output_length=j.length,
                 latency=j.last-j.arrival, latency_per_token=(j.last-j.arrival)/j.length,
                 max_waiting_time=j.gap) for j in jobs]




def check_times(frame, scores, params=None):
    """由逐请求输入独立重建所有首步、末步和最大间隔。同刻保留原抽样顺序。"""
    group = ["run_id","algorithm","batch_size"]
    if params:
        group += ["H","Q"]
    for key,batch in frame.groupby(group,sort=False):
        run,policy,b = key[:3]
        h,q = key[3:] if params else (THRESHOLD,QUANTUM)
        trace = list(zip(batch.request_id,batch.arrival_time,batch.output_length,
                         batch.request_id.map(scores)))
        predicted = replay(trace,"LTR" if policy=="LTR_B5" else policy,b,run,h,q)
        cols = ["request_id","first_token_time","finish_time","max_waiting_time"]
        expected = np.asarray([[r[k] for k in cols] for r in predicted])
        if not np.array_equal(expected,batch[cols].values):
            raise ValueError(f"事件复核与逐步仿真不符 {key}")
