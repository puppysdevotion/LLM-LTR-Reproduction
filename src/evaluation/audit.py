"""核对第五章 Word 成表、第六章成表和关键叙述。所有查询按场景、规模和容量限定。"""
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from .team import LOADS, M, W

NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def word_tables(path):
    with ZipFile(path) as z:
        root=ET.fromstring(z.read("word/document.xml"))
    return [[[ "".join(el.text or "" for el in c.iter(NS+"t")).strip() for c in r.findall(NS+"tc")]
               for r in tbl.findall(NS+"tr")] for tbl in root.iter(NS+"tbl")]


def direction(values):
    x=np.asarray(values)
    return [int((x < -1e-9).sum()),int((abs(x)<=1e-9).sum()),int((x > 1e-9).sum())]


def check_chapters(tables,main,b5,sweep,scores,rl,chapter5,chapter6):
    rows=[]
    def check(place,item,displayed,computed,precision=2):
        shown=str(displayed).replace(",","") if precision is not None else str(displayed)
        actual=f"{computed:.{precision}f}" if precision is not None else str(computed)
        if shown!=actual:
            raise ValueError(f"{place} {item} 文档 {displayed} 复算 {actual}")
        rows.append([place,str(item),str(displayed),actual,"一致"])
    def at(df,b=8):
        return df.loc[(df.num_requests==300)&(df.batch_size==b)]
    def metric(a,key):
        col,stat=key.rsplit("_",1)
        return np.mean(a[col].values) if stat=="mean" else np.percentile(a[col],90,method="linear")
    def scene(label):
        return {"泊松":"poisson","突发":"burst"}[label]
    def pick(a,kind,alg):
        return a[(a.algorithm==alg)&(a.scenario==kind)]
    def size(a,key):
        return a[{"1–10":a.output_length<=10,"11–119":a.output_length.between(11,119),
                  "≥120":a.output_length>=120}[key]]
    def change(old,new):
        return 100*(new/old-1)
    def movement(typ,alg,alt,key,batch=None):
        g=main[main.scenario==typ]
        if batch:
            g=g[g.batch_size==batch]
        col,stat=key.rsplit("_",1)
        q=g.groupby(["run_id","algorithm"])[col]
        a=(q.mean() if stat=="mean" else q.quantile(.9)).unstack()
        return direction(a[alt]-a[alg])

    if chapter5:
        five=([[]]+json.loads(chapter5.read_text(encoding="utf-8"))["tables"]
              if chapter5.suffix==".json" else word_tables(chapter5))
        if len(five[1])!=9 or len(five[2])!=6:
            raise ValueError("第五章表格结构变化")
        for kind,alg,*values in five[1][1:]:
            data=pick(at(main),scene(kind),alg)
            for key,value in zip(["latency_mean",M,"latency_per_token_p90","max_waiting_time_mean",W],values,strict=True):
                check("表 5-2",f"{kind} {alg} {key}",value,metric(data,key))
        for batch,*values in five[2][1:]:
            moves=movement("poisson","LTR","LTR_FAIR",W,None if batch=="合计" else int(batch))
            for key,value,num in zip(["下降","持平","上升"],values,moves,strict=True):
                check("表 5-3",f"{batch} {key}",value,num,0)

    six=word_tables(chapter6)
    if [len(x) for x in six]!=[5,7,6]:
        raise ValueError("第六章表格行数有误")
    for (label,*values),key in zip(six[0][1:],[M,"latency_per_token_p90","latency_mean","latency_p90"],strict=True):
        for value,kind in zip(values,LOADS,strict=True):
            moves=movement(kind,"FCFS","LTR",key)
            check("表 6-1",kind+" "+label,value," / ".join(map(str,moves)),None)
    for label,band,*values in six[1][1:]:
        for value,alg in zip(values,["FCFS","LTR","LTR_FAIR"],strict=True):
            a=size(pick(at(main),scene(label),alg),band)
            check("表 6-2",f"{label} {band} {alg}",value,metric(a,"latency_mean"))
    for h,q,*values in six[2][1:]:
        for j,kind in enumerate(LOADS):
            x=sweep[(sweep.scenario==kind)&(sweep.H==int(h))&(sweep.Q==int(q))]
            for k,stat in enumerate(["latency_mean",M,W]):
                check("表 6-3",f"{kind} H{h} Q{q} {stat}",values[j*3+k],metric(x,stat))

    # 正文版本的回归断言，防止替换上游文件后沿用旧稿。
    for k,n,expected in [("主记录",len(main),105600),("批次",main.run_id.nunique(),96),
                         ("编号",main.request_id.nunique(),1345),("代表配置编号",at(main).request_id.nunique(),849),
                         ("B5",len(b5),26400),("参数对照含默认",len(sweep),9000)]:
        check("规模",k,expected,n,0)
    z=tables["fcfs_queue"].query("scenario=='poisson'")
    for b,val in [(8,18096),(16,95),(32,0)]:
        check("图 6-2","超过容量步数 B"+str(b),val,z[z.batch_size==b].over_capacity_steps.sum(),0)
    check("图 6-2","峰值 B32",17,z[z.batch_size==32].peak_pending.max(),0)
    check("表 6-1","泊松 B4 总延迟 P90 上升",12,movement("poisson","FCFS","LTR","latency_p90",4)[2],0)
    for j,kind in enumerate(LOADS):
        x=pick(at(main),kind,"LTR")
        y=pick(at(main),kind,"LTR_FAIR")
        a=pick(at(main),kind,"FCFS")
        before=pick(at(b5),kind,"LTR_B5")
        times=at(main).query("scenario==@kind").pivot(index=["run_id","request_id"],columns="algorithm",values="latency")
        faster,equal,slower=direction(times.LTR-times.FCFS)
        for desc,shown,val in [
                ("提前",[675,610],faster),("持平",[138,2],equal),("推迟",[87,288],slower)]:
            check("逐请求",kind+" "+desc,shown[j],val,0)
        for desc,shown,val,p in [
                ("相对 FCFS 降幅",["84.71","81.88"],-change(metric(a,M),metric(x,M)),2),
                ("相对 FCFS 每 token P90 降幅",["92.49","84.41"],-change(metric(a,"latency_per_token_p90"),metric(x,"latency_per_token_p90")),2),
                ("短请求平均总延迟降幅",["95.32","90.13"],-change(size(a,"1–10").latency.mean(),size(x,"1–10").latency.mean()),2),
                ("提权 W P90 降幅",["55.38","13.81"],-change(metric(x,W),metric(y,W)),2),
                ("提权 D 增幅",["35.19","9.40"],change(x.latency.mean(),y.latency.mean()),2),
                ("提权 d 变化率",["48.84","-3.96"],change(metric(x,M),metric(y,M)),2),
                ("B5",["1.5982","15.3324"],metric(before,M),4),("B6",["1.5803","15.0623"],metric(x,M),4),
                ("微调降幅",["1.12","1.76"],-change(metric(before,M),metric(x,M)),2)]:
            check("代表配置",kind+" "+desc,shown[j],val,p)
        if not j:
            for df,alg,tt,wait in [(x,"LTR","174.58","844.90"),(y,"LTR_FAIR","15.16","26.40")]:
                sub=size(df,"≥120")
                check("长请求",alg+" TTFT",tt,metric(sub,"ttft_mean"))
                check("长请求",alg+" W",wait,metric(sub,W))
            inc=metric(y,M)-metric(x,M)
            band=tables["length_contributions"]
            v=at(band).query("scenario=='poisson' and length_group=='11-119' and after=='LTR_FAIR'")
            check("式 6-1","中等长度占比","72.7",v.per_token_contribution.iloc[0]*100/inc,1)
        else:
            check("式 6-1","突发平均总延迟增量","61.42",y.latency.mean()-x.latency.mean())
            for code,keep in [("短",True),("中长",False)]:
                delta=(times.LTR_FAIR-times.LTR).to_frame("delay").join(x.set_index(["run_id","request_id"]).output_length)
                d=delta[delta.output_length.le(10)==keep]
                check("图 6-3",code+" D","-3.30" if keep else "64.72",d.delay.sum()/900)
                check("图 6-3",code+" d","-1.198" if keep else "0.601",(d.delay/d.output_length).sum()/900,3)
    ab=tables["ablation_runs"]
    pooled=tables["ablation"].query("contrast=='reinforce'")
    for kind,expected in zip(LOADS,[[8,8,0],[16,0,0]]):
        changes=pooled[pooled.scenario==kind][M+"_delta"]
        check("微调",kind+" 分配置方向",expected,direction(changes),None)
    check("微调","逐批方向",[55,24,17],direction(ab[ab.contrast=="reinforce"][M+"_delta"]),None)
    check("微调","合并方向",[24,8,0],direction(tables["ablation"].query("contrast=='reinforce'")[M+"_delta"]),None)
    for i,(model,number,score) in enumerate([("B5","0.6111","4.962267"),("B6","0.6123","4.788108")]):
        check("微调",model+" Kendall",number,rl.test_kendall_tau_b.iloc[i],4)
        check("敏感性",model+" 43547",score,scores.loc[43547,model],6)
    case=tables["rl_case"].sort_values("seed")
    check("敏感性","个案",[[42,43547,6,3263,18],[44,43547,6,2249,1667]],
          case[["seed","request_id","output_length","latency_b5","latency_b6"]].values.tolist(),None)
    focus=at(tables["rl_sensitivity"],4).query("scenario=='poisson'")
    for row,expected in zip(focus.itertuples(),[("9.0414","8.2835","-8.38"),("8.0385","7.9892","-0.61")],strict=True):
        for key,val,n in zip(["b5_mean","b6_mean","change_pct"],expected,[4,4,2]):
            check("敏感性",row.sample+" "+key,val,getattr(row,key),n)
    # 用逐请求时刻独立核对个案对全体净降幅的贡献。
    def cases(df,alg):
        x=pick(at(df,4),"poisson",alg)
        return x.set_index(["run_id","request_id"]).latency_per_token
    saving=cases(b5,"LTR_B5")-cases(main,"LTR")
    portion=saving.xs(43547,level="request_id").sum()/saving.sum()
    check("敏感性","43547 对净降幅的贡献（%）","93.50",100*portion,2)
    return pd.DataFrame(rows,columns=["section","item","reported","recalculated","status"])
