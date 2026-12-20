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
    p("在第五章的 96 个配对批次中，采用预测排序（LTR）后，77 批的平均每 token 延迟低于先来先服务（FCFS），其余 19 批持平。本章沿着请求从入队到完成的过程，分析排序为哪些请求节省了时间，防饥饿机制如何改变等待分布，以及强化学习微调在相同调度规则下带来了多少额外收益。")
    add("h2","（一）统计口径与配对方法")
    p("我们按到达方式、抽样种子、请求数 N 和并发容量 B 划分实验批次，在每批内按请求编号匹配四种策略的记录。不同规模的实验依次取同一抽样序列的前 100、200、300 和 500 条请求。全部实验覆盖 1,345 个不同请求，共获得 105,600 条观测，按批次和策略汇总为 384 组。")
    p("沿用第五章式（5-3）和式（5-4），记总延迟为 D，每 token 延迟为 d，最大等待间隔为 W。对每条请求，将 D 除以其输出长度得到 d，再对所有请求的 d 取算术平均。以表 5-2 的 N=300、B=8 为代表性配置，每种负载下，每个策略在三个种子中共有 900 条观测，覆盖 849 个不同请求。将观测值排序后，用线性插值计算第 90 百分位数（P90）。")
    p("Fu 等[1]用最大等待间隔刻画请求饥饿。相关研究分别考察首 token 与后续生成的时限[2]，或以首 token 延迟的高分位数为调度目标[3]。本章用首 token 延迟衡量响应速度，用 W 记录从请求到达至生成结束的最长一次等待，包括首次响应前的等待和生成途中的停顿。")

    page("（二）负载与并发容量对排序收益的影响")
    add("h3","1. 固定并发容量下的请求规模效应")
    sub=t["pooled_summary"].query("batch_size==8 and algorithm=='LTR'").set_index(["scenario","num_requests"])[M]
    p(f"固定 B=8，随着 N 从 100 增至 500，泊松场景下 LTR 的平均每 token 延迟由 {sub['poisson',100]:.2f} 增至 {sub['poisson',500]:.2f} 步/token，突发场景下由 {sub['burst',100]:.2f} 增至 {sub['burst',500]:.2f} 步/token。图 6-1 用对数纵轴展示四种策略在各个规模下的表现。")
    fig(1,"并发容量为 8 时各策略的平均每 token 延迟")
    p("泊松场景中，到达率固定为每步 0.15 条请求，增加 N 主要延长了观察时段。突发场景中，所有请求在第 0 步集中入队，增加 N 直接加长了初始队列。当 N 从 100 增至 500 时，突发场景中 LTR 相对 FCFS 节省的平均每 token 延迟由 21.58 增至 102.91 步/token。")
    x=at("comparison").query("contrast=='ranking'").set_index("scenario")
    a,b=-x.loc[list(LOADS),M+"_change_pct"]
    c,d=-x.loc[list(LOADS),"latency_per_token_p90_change_pct"]
    p(f"在代表性配置下，与 FCFS 相比，LTR 在泊松和突发场景中的平均每 token 延迟分别下降 {a:.2f}% 和 {b:.2f}%，相应的 P90 分别下降 {c:.2f}% 和 {d:.2f}%。两种负载下，这一指标的 P90 降幅都超过了均值降幅。")

    page("2. 并发容量与排队竞争","h3")
    p("图 6-2 显示，突发场景在全部 16 个配置中均获得 70.36% 至 82.47% 的降幅。泊松场景的收益集中在 B=4 和 B=8，B=16 时降幅均低于 0.25%，B=32 时两种策略持平。")
    fig(2,"LTR 相对 FCFS 的平均每 token 延迟降幅（%）")
    q=t["fcfs_queue"].query("scenario=='poisson'").groupby("batch_size")
    v=q.over_capacity_steps.sum()
    p(f"我们按 FCFS 的到达与完成时刻逐步还原在队请求数。泊松场景下，B 从 8 增至 16，12 批实验中在队请求数超过容量的步数合计从 {v[8]:,} 降至 {v[16]}。B=32 时在队请求最多为 {q.peak_pending.max()[32]} 条，所有请求都能当步执行。")
    rows=[]
    for metric,txt in [(M,"每 token 延迟均值"),("latency_per_token_p90","每 token 延迟 P90"),
                       ("latency_mean","总延迟均值"),("latency_p90","总延迟 P90")]:
        v=t["directions_seed"].query("contrast=='ranking' and metric==@metric").set_index("scenario")
        rows.append([txt,*[" / ".join(row) for row in v.loc[list(LOADS),["lower","equal","higher"]].values.astype(str)]])
    add("table","表 6-1　LTR 相对 FCFS 的变化方向（每种负载 48 批）",
        ["比较指标","泊松（下降 / 持平 / 上升）","突发（下降 / 持平 / 上升）"],rows,[4.62,5.49,5.49])
    p("表 6-1 显示，突发场景的 48 批实验中，每 token 延迟的均值和 P90 均下降。泊松场景在 B=4 时，12 批的平均每 token 延迟均下降，总延迟 P90 均上升。")

    page("（三）请求长度与完成次序")
    p("我们按实际输出长度分组，考察排序收益在不同请求间的分布。短请求至多输出 10 个 token，长请求的输出长度达到或超过测试集的 P90，即 120 个 token。代表性配置下，两种负载各有短请求 177 条、中等长度请求 633 条、长请求 90 条。")
    rows=[]
    vv=at("by_length").set_index(["scenario","length_group","algorithm"])
    for kind,name in zip(LOADS,LABELS):
        for key,txt in zip(("1-10","11-119","120+"),("1–10","11–119","≥120")):
            rows.append([name,txt,*two(vv.loc[(kind,key,alg),"latency_mean"] for alg in ["FCFS","LTR","LTR_FAIR"])])
    add("table","表 6-2　代表性配置下各长度组的平均总延迟（步）",
        ["负载","长度（token）","FCFS","LTR","LTR_FAIR"],rows,[2,3.9,3.1,3,3.5])
    short=vv.xs("1-10",level="length_group").latency_mean.unstack()
    gain=100*(1-short.LTR/short.FCFS)
    p(f"表 6-2 中，短请求获益最大。相对 FCFS，LTR 将泊松和突发场景中短请求的平均总延迟分别降低了 {gain['poisson']:.2f}% 和 {gain['burst']:.2f}%。合并三个长度组后，泊松场景有 675 条提前完成、138 条持平、87 条延后，突发场景分别为 610、2 和 288 条。")
    p("Zheng 等[4]指出，长输出的尾部风险会影响调度表现。泊松场景的 90 条长请求中，LTR 使 49 条提前完成，31 条延后，10 条持平。延后请求增加的时间超过了提前请求节省的时间，组内平均总延迟随之上升。")
    p("在 LTR 上启用防饥饿机制后，长请求更早得到响应。泊松场景下，平均首 token 延迟从 174.58 步降至 15.16 步，最大等待间隔 P90 从 844.90 步降至 26.40 步。长请求分多轮获得服务，平均总延迟由 446.54 步增至 506.19 步。")

    page("（四）防饥饿机制的消融实验")
    add("h3","1. 提权对等待间隔和完成时间的影响")
    p("在代表性配置下，将 LTR 切换为 LTR_FAIR，固定等待阈值 H=16、优先额度 Q=4。提权使泊松和突发场景的最大等待间隔 P90 分别下降 55.38% 和 13.81%，相应的平均总延迟分别增加 35.19% 和 9.40%。")
    p("以 LTR 为基准，记提权后总延迟的变化为 ΔDᵢ，输出长度为 Lᵢ，全部观测数为 n=900。式（6-1）给出长度组 g 对两项均值变化的贡献。")
    add("eq",r"C_{g}^{D}=\frac{1}{n}\sum_{i\in g}\Delta D_i,\qquad C_{g}^{d}=\frac{1}{n}\sum_{i\in g}\frac{\Delta D_i}{L_i}.\tag{6-1}")
    fig(3,"突发负载下各长度组对延迟均值变化的贡献")
    p("图 6-3 显示，突发场景中，短请求使平均总延迟减少 3.30 步，中、长请求合计增加 64.72 步，净增 61.42 步。按输出长度归一化后，短请求节省的 1.198 步/token 超过中、长请求增加的 0.601 步/token，平均每 token 延迟由 15.06 降至 14.47 步/token，降幅为 3.96%。")
    p("泊松场景下，三组的每 token 延迟均上升，总体增幅为 48.84%。其中，中等长度组贡献了总增量的 72.7%。")

    page("2. 等待阈值与优先额度的敏感性","h3")
    p("在代表性配置上，固定 Q=4 改变 H，再固定 H=16 改变 Q。表 6-3 中，D 和 d 均取均值，单位分别为步和步/token。W 取 P90，单位为步。")
    rows=[]
    v=t["parameter_sweep"].set_index(["scenario","H","Q"])
    for h,q in [(8,4),(16,4),(32,4),(16,2),(16,8)]:
        rows.append([str(h),str(q),*two(v.loc[(scene,h,q),col] for scene in LOADS for col in ["latency_mean",M,W])])
    add("table","表 6-3　不同提权参数下的完成延迟与等待间隔",
        ["H","Q","泊松 D","泊松 d","泊松 W","突发 D","突发 d","突发 W"],rows,
        [1.02,1.02,2.36,2.09,2.24,2.36,2.07,2.56])
    p("固定 Q=4 时，调高等待阈值 H 对两种负载产生了不同影响。H 从 8 增至 32 后，泊松场景的最大等待间隔 P90 从 11 步增至 33 步。突发场景中，这一指标从 1,411.00 步降至 1,084.60 步。此时大量请求同时达到阈值，调度器按预测分数在提权队列中分配 8 个执行位置。")
    p("泊松场景下，缩短优先额度可以加快请求完成。固定 H=16，将 Q 从 4 调至 2，最大等待间隔 P90 保持在 17 步。与此同时，平均总延迟由 151.38 步降至 138.54 步，平均每 token 延迟由 2.35 降至 1.90 步/token。")
    p("在表 6-3 的五组参数中，突发场景的三项指标均在 H=16 时取得各自的最小值。若以降低等待间隔 P90 为目标，可选 Q=2。若优先降低平均每 token 延迟，Q=4 表现最好。若关注平均总延迟，Q=8 的请求完成最快。")

    page("（五）强化学习微调对调度结果的影响")
    add("h3","1. 固定调度规则的配对比较")
    p("第四章采用策略梯度排序方法[5]对监督模型 B5 进行微调，得到模型 B6，测试集 Kendall 秩相关系数从 0.6111 提升至 0.6123。本章将两阶段的预测分数分别用于同一批请求，考察排序变化给调度仿真带来的收益。")
    p("实验固定 LTR 调度规则，关闭提权，保持请求和到达顺序一致。B5 取自监督模型的测试诊断表，B6 沿用第五章预测结果，分数均保留六位小数。我们为 B5 回放了全部 96 个批次，得到 26,400 条逐请求配对观测。")
    fig(4,"代表性配置下微调引起的平均每 token 延迟变化率")
    p("图 6-4 以 B5 为基准，负值表示延迟降低。在代表性配置下，微调使泊松场景的平均每 token 延迟从 1.5982 降至 1.5803 步/token，降幅为 1.12%。突发场景从 15.3324 降至 15.0623 步/token，降幅为 1.76%。")
    p("逐批比较，55 批的平均每 token 延迟下降，24 批持平，17 批上升。按负载、请求数和并发容量合并三个种子后，32 个配置中有 24 个下降，8 个持平。")

    page("2. 排队压力与短请求对微调收益的影响","h3")
    changes=t["ablation"].query("contrast=='reinforce'")
    small=changes.query("scenario=='poisson' and batch_size==4").sort_values("num_requests")
    rates=-small[M+"_change_pct"].to_numpy()
    p(f"微调带来的改善集中在需要排队的场景。突发负载下，16 个配置的平均每 token 延迟均下降。泊松负载下，B=4 和 B=8 的 8 个配置均下降，B=16 和 B=32 的 8 个配置持平。其中，B=4 时，按请求数 100、200、300 和 500 的顺序，降幅依次为 {rates[0]:.2f}%、{rates[1]:.2f}%、{rates[2]:.2f}% 和 {rates[3]:.2f}%。")
    p("以 N=300、B=4 的泊松场景为例，微调使平均每 token 延迟从 9.0414 降至 8.2835 步/token。我们按请求编号汇总三个种子的配对差值，发现编号 43547 的请求对均值变化的贡献最大。该请求输出 6 个 token，微调后预测分数从 4.962267 降至 4.788108。")
    case=t["rl_case"]
    focus=at("rl_sensitivity",4).query("scenario=='poisson' and sample=='all'").iloc[0]
    saved=(case.latency_b5-case.latency_b6)/case.output_length
    contribution=saved.sum()/focus.n
    share=100*contribution/(focus.b5_mean-focus.b6_mean)
    p(f"该请求在两个批次中出现。种子为 42 时，总延迟从 3,263 步降至 18 步。种子为 44 时，总延迟从 2,249 步降至 1,667 步。按式（6-1）分解 B6 相对 B5 的变化，这两条观测合计使总体均值降低 {contribution:.4f} 步/token，占该配置净降幅的 {share:.2f}%。")
    p("沿用原有调度轨迹，单独统计其余 898 条观测，平均每 token 延迟由 8.0385 降至 7.9892 步/token，降幅为 0.61%。在这一配置中，微调的主要收益来自等待时间较长的短请求。节省同样的排队时间，输出越短，每个 token 分摊到的收益越大。")
    p("综合两组消融实验，提权改变了请求获得服务的时机，尤其缩短了长请求等待首个 token 的时间。强化学习微调则通过调整请求的先后次序，在监督排序基础上进一步降低了拥挤队列中的平均每 token 延迟。")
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
