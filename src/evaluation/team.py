"""正式实验。分负载配对与汇总，不跨到达模型计算分位数。"""
from itertools import product
import numpy as np
import pandas as pd
from .experiment import (validate, read_records, summarize, evaluate, paired_scores,
                         SCENE, PAIR, STATS, FIELDS)

LOADS = ("poisson","burst")
SEEDS = (42,43,44)
PARAMS = ((8,4),(16,4),(32,4),(16,2),(16,8))
KEY = ["scenario",*SCENE]
M = "latency_per_token_mean"
W = "max_waiting_time_p90"


def identify(df, complete=True):
    tags = df.run_id.str.extract(r"^(poisson|burst)-s(\d+)-n(\d+)-b(\d+)$")
    if tags.isna().any().any():
        raise ValueError("run_id 应为第五章的 scenario-s种子-n请求数-b并发量")
    if not (tags[2].astype(int).eq(df.num_requests) & tags[3].astype(int).eq(df.batch_size)).all():
        raise ValueError("run_id 与规模/容量不一致")
    a = df.assign(scenario=tags[0], seed=tags[1].astype(int))
    if complete:
        grid = set(product(LOADS,SEEDS,[100,200,300,500],[4,8,16,32]))
        if set(a[["scenario","seed",*SCENE]].itertuples(index=False,name=None)) != grid:
            raise ValueError("正式分析需要 2 种负载、3 个种子、4 个请求规模和 4 个并发容量")
        if not a.loc[a.scenario=="burst","arrival_time"].eq(0).all():
            raise ValueError("突发负载不能有非零到达时刻")
        # 同一抽样序列跨 B、N 和负载复用。强校验由调度器重新生成原文件完成。
        for seed, batch in a[a.algorithm=="FCFS"].groupby("seed"):
            base = batch.query("num_requests==500 and batch_size==4 and scenario=='poisson'")
            for (kind,n,b),chunk in batch.groupby(KEY):
                initial = base.iloc[:n]
                if not chunk.request_id.reset_index(drop=True).equals(initial.request_id.reset_index(drop=True)):
                    raise ValueError(f"种子 {seed} 请求前缀不同")
                if kind=="poisson" and not np.array_equal(initial.arrival_time,chunk.arrival_time):
                    raise ValueError("泊松时刻未按序列前缀复用")
    return a


def directions(tab):
    rows = []
    for (scenario,contrast),g in tab.groupby(["scenario","contrast"]):
        for stat in STATS:
            diff = g[stat+"_delta"]
            eps=1e-9
            rows.append([scenario,contrast,stat,len(g),int((diff < -eps).sum()),
                         int((abs(diff)<=eps).sum()),int((diff > eps).sum())])
    return pd.DataFrame(rows,columns=["scenario","contrast","metric","n","lower","equal","higher"])


def by_length_delta(main):
    """同一请求两种策略的差值。分组求和后除以全体记录数，分量可以直接相加。"""
    p=main.pivot(index=[*KEY,"run_id","request_id","output_length"],columns="algorithm",
                 values="latency").reset_index()
    p["length_group"]=np.select([p.output_length<=10,p.output_length>=120],
                                ["1-10","120+"],default="11-119")
    rows=[]
    for before,after in [("FCFS","LTR"),("LTR","LTR_FAIR")]:
        delta=p[after]-p[before]
        x=p.assign(delay=delta,per_token=delta/p.output_length,
                   faster=(delta<0).astype(int),slower=(delta>0).astype(int))
        x["all_n"]=x.groupby(KEY).request_id.transform("size")
        z=x.groupby([*KEY,"length_group"]).agg(n=("request_id","size"),total=("all_n","first"),
                       delay=("delay","sum"),per_token=("per_token","sum"),faster=("faster","sum"),
                       slower=("slower","sum")).reset_index()
        for col in ["delay","per_token"]:
            z[col+"_contribution"]=z[col]/z.total
        rows.append(z.assign(before=before,after=after))
    return pd.concat(rows,ignore_index=True)


def check_sweep(raw, test, main):
    ref=main.query("num_requests==300 and batch_size==8 and algorithm=='LTR_FAIR'")
    chunks=[]
    for h,q in PARAMS:
        frame=validate(read_records(raw/f"h{h}_q{q}.csv"),test,["LTR_FAIR"])
        cols=PAIR+["arrival_time","output_length"]
        if set(map(tuple,frame[cols].values))!=set(map(tuple,ref[cols].values)):
            raise ValueError("参数消融未使用相同的请求和到达时刻")
        if (h,q)==(16,4):
            pd.testing.assert_frame_equal(ref[FIELDS].reset_index(drop=True),
                                          frame[FIELDS].reset_index(drop=True),check_exact=True)
        chunks.append(identify(frame,False).assign(H=h,Q=q))
    return pd.concat(chunks,ignore_index=True)


def model_influence(main, b5):
    cols=PAIR+["scenario","seed","output_length","latency","latency_per_token"]
    a=main[main.algorithm=="LTR"][cols].merge(b5[PAIR+["latency","latency_per_token"]],
                       on=PAIR,suffixes=("_b6","_b5"),validate="1:1")
    a["difference"]=a.latency_per_token_b6-a.latency_per_token_b5
    rows=[]
    for scene,g in a.groupby(KEY):
        # 先按 ID 合并同一请求跨种子的记录，按净变化绝对值选出影响最大的 ID。
        impact=g.groupby("request_id").difference.sum()
        rid=impact.abs().idxmax()
        for label,part in [("all",g),("omit_most_influential",g[g.request_id!=rid])]:
            old,new=part[["latency_per_token_b5","latency_per_token_b6"]].mean()
            rows.append([*scene,label,int(rid),len(part),old,new,100*(new/old-1)])
    return (pd.DataFrame(rows,columns=KEY+["sample","focus_id","n","b5_mean","b6_mean","change_pct"]),
            a[KEY+["seed","request_id","output_length","latency_b5","latency_b6","difference"]])


def congestion(main):
    """按 FCFS 的 [到达时刻, 完成时刻) 还原每步可调度数，从第 0 步开始。"""
    rows=[]
    for (kind,seed,run,n,b),batch in main[main.algorithm=="FCFS"].groupby(
            ["scenario","seed","run_id",*SCENE]):
        end=int(batch.finish_time.max())
        queue=np.cumsum(np.bincount(batch.arrival_time.astype(int),minlength=end+1)
                        - np.bincount(batch.finish_time.astype(int),minlength=end+1))[:-1]
        if np.minimum(queue,b).sum()!=batch.output_length.sum() or np.any(queue<0):
            raise ValueError("FCFS 容量或完成时间核对失败")
        rows.append([kind,seed,run,n,b,queue.max(),int((queue>b).sum()),end])
    return pd.DataFrame(rows,columns=["scenario","seed","run_id",*SCENE,
                                      "peak_pending","over_capacity_steps","total_steps"])


def build_tables(csv_path,raw,test):
    main=identify(validate(read_records(csv_path),test))
    b5=identify(paired_scores(main,read_records(raw/"supervised.csv"),test),False)
    tables={}
    for scene in LOADS:
        s=main[main.scenario==scene]
        u=b5[b5.run_id.isin(s.run_id)]
        for name,t in evaluate(s,u).items():
            t=t.copy()
            t.insert(0,"scenario",scene)
            if "run_id" in t:
                t.insert(1,"seed",t.run_id.str.extract(r"-s(\d+)-")[0].astype(int))
            tables.setdefault(name,[]).append(t)
    tables={key:pd.concat(frames,ignore_index=True) for key,frames in tables.items()}
    # 组内接口的四个主键前置，保留额外负载、种子列便于筛选。
    s=tables["summary"]
    first=["run_id","algorithm",*SCENE]
    tables["summary"]=s[first+[col for col in s if col not in first]]
    for tail,level in [("_runs","seed"),("","pooled")]:
        tab=pd.concat([tables["comparison"+tail],tables["ablation"+tail]])
        tables["directions_"+level]=directions(tab)
    tables["length_contributions"]=by_length_delta(main)
    sweep=check_sweep(raw,test,main)
    tables["parameter_sweep"]=summarize(sweep,[*KEY,"H","Q"])
    tables["parameter_runs"]=summarize(sweep,[*KEY,"H","Q","run_id","seed"])
    tables["rl_sensitivity"],influence=model_influence(main,b5)
    focus=influence.query("scenario=='poisson' and num_requests==300 and batch_size==4")
    chosen=tables["rl_sensitivity"].query("scenario=='poisson' and num_requests==300 and batch_size==4").focus_id.iloc[0]
    tables["rl_case"]=focus[focus.request_id==chosen].copy()
    profile=main[main.algorithm=="FCFS"].groupby(KEY).agg(n=("request_id","size"),
                   n_ids=("request_id","nunique"),mean_length=("output_length","mean")).reset_index()
    tables["workload"]=profile
    tables["fcfs_queue"]=congestion(main)
    # 从主表独立还原差值，检验贡献分解的可加性。
    for policy,key,kind in [("LTR","comparison","ranking"),("LTR_FAIR","ablation","starvation_prevention")]:
        x=tables["length_contributions"].query("after==@policy").groupby(KEY).sum(numeric_only=True)
        y=tables[key].query("contrast==@kind").set_index(KEY).sort_index()
        np.testing.assert_allclose(x.delay_contribution,y.latency_mean_delta,atol=1e-9)
        np.testing.assert_allclose(x.per_token_contribution,y.latency_per_token_mean_delta,atol=1e-9)
    return tables,main,b5,sweep
