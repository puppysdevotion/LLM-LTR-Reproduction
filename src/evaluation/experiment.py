"""逐请求接口 v1 的验证、批次汇总和成对比较。时间单位均为仿真步。"""
from itertools import product

import numpy as np
import pandas as pd

# 组内接口 v1。按协议校验调度器的配置，也可在调度项目之外分析。
ALGORITHMS = ["FCFS","ORACLE_SJF","LTR","LTR_FAIR"]
REQUEST_COUNTS = [100,200,300,500]
CONCURRENCY_LIST = [4,8,16,32]

SCENE = ["num_requests", "batch_size"]
RUN = ["run_id", *SCENE]
GROUP = ["run_id", "algorithm", *SCENE]
PAIR = [*RUN, "request_id"]
FIELDS = ["run_id", "algorithm", "request_id", *SCENE, "arrival_time", "first_token_time",
          "finish_time", "output_length", "latency", "latency_per_token", "max_waiting_time"]
METRICS = ["latency", "latency_per_token", "max_waiting_time", "ttft"]
STATS = [x + "_" + s for x in METRICS for s in ("mean", "p90")]


def read_records(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"run_id": str}, keep_default_na=False)


def _check(df, bad, reason):
    if np.any(bad):
        row = df.loc[bad, GROUP + ["request_id"]].iloc[0].to_dict()
        raise ValueError(f"{reason}。示例 {row}")


def validate(records, test=None, policies=ALGORITHMS):
    """先检查时刻、公式和成对条件。缺失逐 token 轨迹时只能核查最长间隔上下界。"""
    missing = set(FIELDS) - set(records.columns)
    if missing or records.empty:
        raise ValueError(f"无记录或缺少列 {sorted(missing)}")
    df = records[FIELDS].copy().reset_index(drop=True)
    for name in ["run_id", "algorithm"]:
        _check(df, df[name].isna() | df[name].astype(str).str.strip().eq(""), name+" 为空")
        df[name] = df[name].astype(str).str.strip()
    if set(df.algorithm) != set(policies):
        raise ValueError(f"需要策略 {list(policies)}，实际 {df.algorithm.unique().tolist()}")
    for name in FIELDS[2:]:
        values = pd.to_numeric(df[name], errors="coerce")
        _check(df, ~np.isfinite(values), name+" 缺失或非有限")
        if name in ["request_id", *SCENE, "output_length"]:
            _check(df, (values % 1 != 0) | (values < (0 if name == "request_id" else 1)),
                   name+" 不是有效整数")
            values = values.astype("int64")
        df[name] = values
    _check(df, df.duplicated(GROUP + ["request_id"]), "同一组请求 ID 重复")
    a, f, t, n = df.arrival_time, df.first_token_time, df.finish_time, df.output_length
    _check(df, (a < 0) | (a > f) | (f > t) | (t <= a), "到达、首 token 或完成时刻不合法")
    _check(df, (n == 1) & ~np.isclose(f, t, rtol=0, atol=1e-6), "单 token 完成时刻与首 token 不一致")
    _check(df, ~np.isclose(df.latency, t-a, atol=1e-6, rtol=1e-7), "latency 与完成时刻减到达时刻不符")
    _check(df, ~np.isclose(df.latency_per_token, (t-a)/n, atol=1e-6, rtol=1e-7),
           "latency_per_token 与逐请求延迟除以输出长度不符")
    df["ttft"] = f-a
    # 任意相邻间隔不可能超过首末跨度，最大间隔至少为所有相邻间隔均值。
    lower = np.maximum(f-a, (t-f)/(n-1).clip(lower=1))
    upper = np.maximum(f-a, t-f)
    _check(df, (df.max_waiting_time < lower-1e-6) | (df.max_waiting_time > upper+1e-6),
           "最长等待间隔超出可行范围")
    counts = df.groupby(GROUP).size().reset_index(name="observed")
    wrong = counts[counts.observed != counts.num_requests]
    if not wrong.empty:
        raise ValueError(f"分组请求数不符 {wrong.iloc[0].to_dict()}")
    # 已禁止组内重复。每个 ID 出现四次且输入相同即可保证逐请求配对。
    grouped = df.groupby(PAIR, sort=False)
    matched = grouped.size().eq(len(policies))
    for name in ["arrival_time", "output_length"]:
        matched &= grouped[name].nunique().eq(1)
    if not matched.all():
        raise ValueError(f"策略间请求、到达时刻或长度未对齐。检查 run_id 和场景 {matched[~matched].index[0]}")
    if test is not None:
        if not test.request_id.is_unique:
            raise ValueError("测试集 ID 重复")
        expected = df.request_id.map(test.set_index("request_id").output_length)
        _check(df, (expected != n), "请求 ID 或输出长度与测试集不符")
    # 允许交接文件将每 token 延迟保留六位。统计使用时刻还原的全精度值。
    df["latency"], df["latency_per_token"] = t-a, (t-a)/n
    return df


def check_grid(df, allow_partial=False):
    found = set(map(tuple, df[SCENE].drop_duplicates().to_numpy()))
    expected = set(product(REQUEST_COUNTS, CONCURRENCY_LIST))
    if found != expected and not allow_partial:
        raise ValueError(f"与 config.py 场景不符，缺少 {sorted(expected-found)}，额外 {sorted(found-expected)}。"
                         "请检查输入场景。")
    return sorted(found)


def summarize(df, keys=GROUP):
    """批次 P90 和合并 P90 分别从请求级数据计算，均使用线性分位数。"""
    g = df.groupby(keys, sort=True, observed=True)
    stats = g[METRICS].mean().add_suffix("_mean")
    stats = stats.join(g[METRICS].quantile(.90, interpolation="linear").add_suffix("_p90"))
    stats["n_records"] = g.size()
    stats["n_runs"] = g.run_id.nunique()
    return stats[["n_records", "n_runs", *STATS]].reset_index()


def effects(summary, contrasts, by_run=False):
    """一行对应同场景下两种方案的比较。正数为代价增加，基准为零时百分比留空。"""
    keys = RUN if by_run else SCENE
    parts = []
    for label, before, after in contrasts:
        x = summary.loc[summary.algorithm == before].set_index(keys)[STATS]
        y = summary.loc[summary.algorithm == after].set_index(keys)[STATS]
        if x.empty or not x.index.equals(y.index):
            raise ValueError(f"{label} 的配对条件不完整")
        change = y-x
        result = pd.concat([x.add_suffix("_before"), y.add_suffix("_after"),
                            change.add_suffix("_delta"),
                            (100*change/x.where(x != 0)).add_suffix("_change_pct")], axis=1)
        result.insert(0, "after", after)
        result.insert(0, "before", before)
        result.insert(0, "contrast", label)
        parts.append(result.reset_index())
    return pd.concat(parts, ignore_index=True)


def paired_scores(main, b5, test=None):
    """在相同的调度器下核对 B5 和主表中 B6 的 LTR 请求与到达时刻。"""
    other = validate(b5, test, ["LTR"])
    x = main[main.algorithm == "LTR"]
    a = x.set_index(PAIR)[["arrival_time", "output_length"]].sort_index()
    b = other.set_index(PAIR)[["arrival_time", "output_length"]].sort_index()
    if not a.equals(b):
        raise ValueError("B5 与 B6 回放使用了不同的请求或到达时刻")
    return other.assign(algorithm="LTR_B5")


def evaluate(main, b5=None):
    pooled_keys = [*SCENE, "algorithm"]
    s = summarize(main)
    p = summarize(main, pooled_keys)
    bands = np.select([main.output_length <= 10, main.output_length >= 120],
                      ["1-10", "120+"], default="11-119")
    strata = summarize(main.assign(length_group=bands), [*pooled_keys, "length_group"])
    contrasts = [("ranking", "FCFS", "LTR"), ("fair_vs_fcfs", "FCFS", "LTR_FAIR"),
                 ("score_gap", "ORACLE_SJF", "LTR")]
    outputs = {"summary": s, "pooled_summary": p, "by_length": strata,
               "comparison": effects(p, contrasts), "comparison_runs": effects(s, contrasts, True)}
    paired = main.pivot(index=PAIR, columns="algorithm", values="latency")
    shares = []
    for policy in ("LTR", "LTR_FAIR", "ORACLE_SJF"):
        delta = paired[policy] - paired.FCFS
        labels = pd.DataFrame({"faster": delta < -1e-9, "equal": delta.abs() <= 1e-9,
                               "slower": delta > 1e-9})
        shares.append(labels.groupby(level=SCENE).sum().reset_index().assign(algorithm=policy))
    outputs["paired_fcfs"] = pd.concat(shares, ignore_index=True)
    abl = [("starvation_prevention", "LTR", "LTR_FAIR")]
    if b5 is not None:
        extra = summarize(b5)
        outputs["b5_summary"] = extra
        s = pd.concat([s, extra], ignore_index=True)
        p = pd.concat([p, summarize(b5, pooled_keys)], ignore_index=True)
        abl.append(("reinforce", "LTR_B5", "LTR"))
    outputs.update(ablation=effects(p, abl), ablation_runs=effects(s, abl, True))
    return outputs
