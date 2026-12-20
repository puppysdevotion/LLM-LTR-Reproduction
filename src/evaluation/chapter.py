"""第六章。正文对应 12 月 20 日交接版本，表格和关键数字从重算结果生成。"""
from .team import LOADS, M, W
from .visualize import FILENAMES

REFERENCES = [
    ("FU Y, ZHU S, SU R, et al. Efficient LLM scheduling by learning to rank[C]//Advances in Neural Information Processing Systems. Vol. 37. Neural Information Processing Systems Foundation, 2024: 59006–59029. DOI: 10.52202/079017-1882.",
     "https://proceedings.neurips.cc/paper_files/paper/2024/hash/6c8985579293e0209bdaa4f21bb1d237-Abstract-Conference.html"),
    ("DEXTER G, TANG S, FATAHI A, et al. LLM query scheduling with prefix reuse and latency constraints[C]//Advances in Neural Information Processing Systems. Vol. 38. Neural Information Processing Systems Foundation, 2025. DOI: 10.52202/085713-3156.",
     "https://proceedings.neurips.cc/paper_files/paper/2025/hash/878bbdf6227315995c207561211ddb53-Abstract-Conference.html"),
    ("LIU Z, ZHENG Y, KONG F, et al. QUARTZ: Quantile-aware routing and queueing for TTFT SLOs in LLM serving[C]//Findings of the Association for Computational Linguistics: ACL 2026. San Diego: Association for Computational Linguistics, 2026: 37886–37896. DOI: 10.18653/v1/2026.findings-acl.1888.",
     "https://aclanthology.org/2026.findings-acl.1888/"),
    ("ZHENG H, ZHANG Y, FU F, et al. Scheduling LLM inference with uncertainty-aware output length predictions[C]//Proceedings of the 43rd International Conference on Machine Learning. Proceedings of Machine Learning Research, Vol. 306. PMLR, 2026: 163894–163918.",
     "https://proceedings.mlr.press/v306/zheng26ae.html"),
    ("SINGH A, JOACHIMS T. Policy learning for fairness in ranking[C]//Advances in Neural Information Processing Systems. Vol. 32. Curran Associates, 2019.",
     "https://proceedings.neurips.cc/paper_files/paper/2019/hash/9e82757e9a1c12cb710ad680db11f6f1-Abstract.html"),
]
LABELS = ("泊松","突发")


def chapter(t):
    blocks = []
    def add(*args):
        blocks.append(args)
    def p(s):
        add("p",s)
    def page(s,level="h2"):
        add("page")
        add(level,s)
    def fig(k,s):
        add("fig",FILENAMES[k-1]+".png",f"图 6-{k}　"+s)
    def at(name,b=8):
        data=t[name]
        return data[(data.num_requests==300)&(data.batch_size==b)]
    def two(values):
        return [f"{x:,.2f}" for x in values]

    add("h1","六、调度性能与消融实验分析")
    p("在第五章表 5-2 的同刻突发场景中，加入防饥饿机制后，请求的平均总延迟增加了 61.42 步，平均每 token 延迟却下降了 3.96%。同一批请求在两项指标下呈现相反的变化。为解释这一差异，本章先考察预测排序在何种负载下有效，再按输出长度分解延迟变化，最后单独检验强化学习微调对调度结果的影响。")
    add("h2","（一）统计口径与配对方法")
    p("以到达方式、抽样种子、请求数 N 和并发容量 B 确定一次实验批次，按批次和请求编号匹配四种策略。96 个批次共形成 384 组统计结果。由于不同规模复用了同一抽样序列的前缀，105,600 条观测仅涉及 1,345 个不同的请求编号。下文报告配对差值和变化方向，避免把重复观测当作独立样本。")
    p("沿用式（5-3）和式（5-4），记总延迟为 D，每 token 延迟为 d，最大等待间隔为 W。先将每条请求的 D 除以自身输出长度，再对 d 取算术平均。以 N=300、B=8 为代表性配置，同一负载和策略下，三个种子合计有 900 条观测，涉及 849 个不同请求。P90 由这 900 条观测排序后线性插值得到。各批次变化方向另行统计。")
    p("Fu 等[1]用最大等待间隔刻画饥饿。首 token 延迟只计入首次获得输出前的等待。已有研究分别考察首 token 与后续生成的时限[2]，或约束首 token 延迟的高分位数[3]。这里的 W 还包括生成中的停顿，因此提前得到首个 token 仍可能伴随较长的中途等待。")

    page("（二）负载与并发容量对排序收益的影响")
    add("h3","1. 固定并发容量下的请求规模效应")
    sub=t["pooled_summary"].query("batch_size==8 and algorithm=='LTR'").set_index(["scenario","num_requests"])[M]
    p(f"图 6-1 固定 B=8，两幅子图的纵轴均采用对数刻度。N 从 100 增至 500 时，预测排序（LTR）在泊松负载下的平均每 token 延迟由 {sub['poisson',100]:.2f} 增至 {sub['poisson',500]:.2f} 步/token，在突发负载下由 {sub['burst',100]:.2f} 增至 {sub['burst',500]:.2f} 步/token。")
    fig(1,"并发容量为 8 时各策略的平均每 token 延迟")
    p("泊松场景固定到达率为每步 0.15 条请求，增加 N 主要延长了观察时段。突发场景的请求在第 0 步全部入队，新增请求立即参与执行位置的竞争。即使排序把短请求移至队首，队列后部仍需等待前面的请求释放位置。因此，突发场景下延迟随 N 增加得更快。")
    x=at("comparison").query("contrast=='ranking'").set_index("scenario")
    a,b=-x.loc[list(LOADS),M+"_change_pct"]
    c,d=-x.loc[list(LOADS),"latency_per_token_p90_change_pct"]
    p(f"当 N=300 时，相对先来先服务（FCFS），LTR 在泊松和突发场景下使平均每 token 延迟分别下降 {a:.2f}% 和 {b:.2f}%，相应 P90 分别下降 {c:.2f}% 和 {d:.2f}%。下文百分比与合计值均由未舍入的观测值计算。")

    page("2. 并发容量与排队竞争","h3")
    p("图 6-2 给出合并三个种子后的降幅。泊松场景下，B=16 时四种规模的降幅均低于 0.25%，B=32 时均为零。突发场景的降幅介于 70.36% 和 82.47% 之间。")
    fig(2,"LTR 相对 FCFS 的平均每 token 延迟降幅（%）")
    q=t["fcfs_queue"].query("scenario=='poisson'").groupby("batch_size")
    v=q.over_capacity_steps.sum()
    p(f"根据 FCFS 的到达和完成时刻，逐步统计尚未完成的在队请求。泊松场景下，B 从 8 增至 16，12 批实验中请求数超过容量的步数合计由 {v[8]:,} 降至 {v[16]}。B=32 时最多有 {q.peak_pending.max()[32]} 条请求在队，均可当步执行。")
    rows=[]
    for metric,txt in [(M,"每 token 延迟均值"),("latency_per_token_p90","每 token 延迟 P90"),
                       ("latency_mean","总延迟均值"),("latency_p90","总延迟 P90")]:
        v=t["directions_seed"].query("contrast=='ranking' and metric==@metric").set_index("scenario")
        rows.append([txt,*[" / ".join(row) for row in v.loc[list(LOADS),["lower","equal","higher"]].values.astype(str)]])
    add("table","表 6-1　LTR 相对 FCFS 的变化方向（每种负载 48 批）",
        ["比较指标","泊松（下降 / 持平 / 上升）","突发（下降 / 持平 / 上升）"],rows,[4.62,5.49,5.49])
    p("表 6-1 中，泊松场景有 16 批的总延迟 P90 上升。B=4 的 12 批全部在内，其平均每 token 延迟却均下降。")

    page("（三）请求长度与完成次序")
    p("为辨别哪些请求从排序中获益，按真实输出长度做事后分组。将至多 10 个 token 的回答划为短请求，将达到测试集长度 P90 即 120 个 token 的回答划为长请求，其余为中等长度。代表性配置下，每种负载从短到长各有 177、633 和 90 条观测。")
    rows=[]
    vv=at("by_length").set_index(["scenario","length_group","algorithm"])
    for kind,name in zip(LOADS,LABELS):
        for key,txt in zip(("1-10","11-119","120+"),("1–10","11–119","≥120")):
            rows.append([name,txt,*two(vv.loc[(kind,key,alg),"latency_mean"] for alg in ["FCFS","LTR","LTR_FAIR"])])
    add("table","表 6-2　代表性配置下各长度组的平均总延迟（步）",
        ["负载","长度（token）","FCFS","LTR","LTR_FAIR"],rows,[2,3.9,3.1,3,3.5])
    p("相对 FCFS，LTR 使泊松负载下的 675 条观测提前完成，138 条不变，87 条延后。突发时分别为 610、2 和 288 条。表 6-2 显示，两种负载下短请求均明显受益，长请求平均更晚完成。Zheng 等[4]研究了长输出带来的排序风险。本实验的泊松场景中，90 条长请求有 49 条提前完成、31 条延后、10 条不变。延后的条数较少，延迟增量却超过了其余请求节省的时间。")
    p("再比较 LTR 与 LTR_FAIR。泊松场景中，长请求的平均首 token 延迟由 174.58 步降至 15.16 步，W 的 P90 由 844.90 步降至 26.40 步，平均总延迟却由 446.54 步增至 506.19 步。长请求得以更早启动，但多次短暂执行之间仍需重新排队，累积等待可能超过一次较长的等待。")

    page("（四）防饥饿机制的消融实验")
    add("h3","1. 等待改善与完成代价的分解")
    p("代表性配置下，保持预测分数和到达次序不变，启用提权（H=16、Q=4）后，泊松和突发场景的最大等待间隔 P90 分别下降 55.38% 和 13.81%，平均总延迟分别增加 35.19% 和 9.40%。")
    p("以 LTR 为基准，记提权后总延迟的变化为 ΔDᵢ，输出长度为 Lᵢ，全部观测数为 n=900。式（6-1）给出长度组 g 对两项均值变化的贡献。")
    add("eq",r"C_{g}^{D}=\frac{1}{n}\sum_{i\in g}\Delta D_i,\qquad C_{g}^{d}=\frac{1}{n}\sum_{i\in g}\frac{\Delta D_i}{L_i}.\tag{6-1}")
    fig(3,"突发负载下各长度组对延迟均值变化的贡献")
    p("图 6-3 中，短请求使平均总延迟减少 3.30 步，中、长请求合计增加 64.72 步。按输出长度归一化后，短请求的贡献为 −1.198 步/token，中、长请求合计增加 0.601 步/token，均值由 15.06 降至 14.47 步/token。")
    p("泊松场景下，平均每 token 延迟上升 48.84%。三组均有增加，中等长度组贡献了总增量的 72.7%。")

    page("2. 等待阈值与优先额度的敏感性","h3")
    p("在代表性配置上，固定 Q=4 改变 H，再固定 H=16 改变 Q。表 6-3 中，D 和 d 均取均值，单位分别为步和步/token。W 取 P90，单位为步。")
    rows=[]
    v=t["parameter_sweep"].set_index(["scenario","H","Q"])
    for h,q in [(8,4),(16,4),(32,4),(16,2),(16,8)]:
        rows.append([str(h),str(q),*two(v.loc[(scene,h,q),col] for scene in LOADS for col in ["latency_mean",M,W])])
    add("table","表 6-3　不同提权参数下的完成延迟与等待间隔",
        ["H","Q","泊松 D","泊松 d","泊松 W","突发 D","突发 d","突发 W"],rows,
        [1.02,1.02,2.36,2.09,2.24,2.36,2.07,2.56])
    p("固定 Q=4 时，将 H 从 8 增至 32，泊松场景的最大等待间隔 P90 从 11 步升至 33 步，突发场景却从 1,411.00 步降至 1,084.60 步。突发时大量请求同时满足提权条件，仍需在同一优先级内竞争。较早触发提权并不保证较早轮到每条请求。")
    p("固定 H=16，把 Q 从 4 减至 2。泊松场景的最大等待间隔 P90 均为 17 步，平均总延迟由 151.38 步降至 138.54 步。突发场景的最大等待间隔 P90 下降 230 步，平均总延迟却增加 59.52 步。就这两项指标而言，泊松场景可优先考虑 Q=2，突发场景则要权衡等待与完成时间。")
    p("上述比较只改变一个参数，适用于这批请求及给定容量。若据此选取参数，还需在独立到达序列上检验，以免把某一次抽样中的优势当作稳定规律。")

    page("（五）强化学习微调对调度结果的影响")
    add("h3","1. 固定调度规则的配对比较")
    p("第四章借鉴策略梯度排序方法[5]，在监督模型 B5 的基础上得到微调模型 B6。测试集 Kendall 秩相关系数由 0.6111 增至 0.6123。训练奖励衡量批内平均完成时间的改善，实际仿真还包含持续到达和逐步重排。为检验模型更新能否改善调度，固定 LTR 规则，关闭提权，只替换两阶段的预测分数。")
    p("B5 分数取自监督模型的测试诊断表，B6 使用第五章的预测结果，均保留六位小数。补算 B5 的 96 个批次得到 26,400 条观测。图 6-4 以 B5 为基准，负值表示延迟降低。")
    fig(4,"代表性配置下微调引起的平均每 token 延迟变化率")
    p("泊松场景的平均每 token 延迟从 1.5982 降至 1.5803 步/token，三个种子的方向一致。突发场景从 15.3324 降至 15.0623 步/token，其中种子 43 的结果反而上升 0.29%。")
    p("在全部 96 个批次中，微调使该均值下降的有 55 批，持平 24 批，上升 17 批。合并种子后，32 个配置中有 24 个下降、8 个持平。合并统计掩盖了部分批次的退化。")

    page("2. 个别短请求对微调收益的影响","h3")
    p("在 N=300、B=4 的泊松场景中，微调使平均每 token 延迟从 9.0414 降至 8.2835 步/token，降幅为 8.38%。按请求编号汇总三个种子的配对差值，再按净变化的绝对值排序，影响最大的是编号 43547 的请求。该请求只需生成 6 个 token，预测分数由 4.962267 降至 4.788108。")
    p("种子为 42 时，该请求的总延迟由 3,263 步降至 18 步。种子为 44 时，由 2,249 步降至 1,667 步。统计时暂时排除这两条配对观测，其余 898 条的均值由 8.0385 降至 7.9892 步/token，降幅缩小至 0.61%。这一事后检查保持队列轨迹不变，无法推断删除请求后重新调度的效果。主结果保留全部观测。")
    add("h2","（六）与原论文的对照及适用范围")
    p("队列拥挤时，排序降低了平均每 token 延迟，与原文[1]第 5.2 节的结论方向一致。启用提权后，最大等待间隔的均值在 72 批中下降，24 批持平，也符合原文第 5.5 节的观察。但原文所测延迟开销均小于 30%，本实验有 16 批的平均每 token 延迟增幅超过 30%，其中 12 批为泊松到达。")
    p("原文附录 E 用一次采样的长度指导另一次生成。本实验的 ORACLE_SJF 直接读取本次回答总长度。代表性配置下，LTR 的平均每 token 延迟较这一参考值高出 25.60%（泊松）和 94.80%（突发）。仿真以固定步长近似解码，未计入预填充和显存竞争。本文据此判断排序与等待改善的方向，无法由仿真步数推出真实系统的加速倍数。强化学习微调属于本组扩展，其收益还受短请求和抽样次序影响。")
    page("本章参考文献","bibtitle")
    for num,(text,url) in enumerate(REFERENCES,1):
        add("bib",num,text,url)
    return blocks


def markdown(blocks):
    lines=[]
    for typ,*content in blocks:
        s=content[0] if content else None
        if typ=="page":
            continue
        if typ=="fig":
            lines.extend([f"![{content[1]}](../results/figures/{s})",f"**{content[1]}**"])
        elif typ=="table":
            _,headers,values,_=content
            table=["| "+" | ".join(row)+" |" for row in
                   [headers,["---"]+["---:"]*(len(headers)-1),*values]]
            lines.extend([f"**{s}**","\n".join(table)])
        elif typ=="bib":
            lines.append(f"[{s}] [{content[1]}]({content[2]})")
        elif typ=="eq":
            lines.append("$$\n"+s+"\n$$")
        else:
            lines.append({"h1":"# ","h2":"## ","h3":"### ","bibtitle":"## ","p":""}[typ]+s)
    return "\n\n".join(lines)+"\n"
