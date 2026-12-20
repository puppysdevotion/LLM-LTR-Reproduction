"""图 6-1 至 6-4。PNG 适合 Word，SVG 保留矢量边线，便于制作演示文稿。"""
from pathlib import Path
import os
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
from .team import M, LOADS

INK, TEAL, RED = "#172E45", "#087975", "#BD4A2C"
LINES = {"FCFS": ("#515F71", "s", "--"), "ORACLE_SJF": ("#96650C", "^", ":"),
         "LTR": ("#195EB0", "o", "-"), "LTR_FAIR": (TEAL, "D", "-.")}


def set_fonts():
    candidates = [os.getenv("LTR_FONT"), "/System/Library/Fonts/Hiragino Sans GB.ttc",
                  "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    for path in candidates:
        if path and Path(path).is_file():
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            break
    else:
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        family = next((name for name in ["Noto Sans CJK SC", "SimHei", "PingFang SC",
                                         "Microsoft YaHei", "WenQuanYi Zen Hei"] if name in fonts), None)
        if not family:
            raise ValueError("缺少中文绘图字体，请将 LTR_FONT 指向可读的中文 ttf/ttc 文件")
    mpl.rcParams.update({"font.family": [family, "DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#A7B7C2",
        "axes.titleweight": "normal", "axes.titlesize": 12, "axes.titlepad": 9,
        "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path", "svg.hashsalt": "ltr-evaluation"})



FILENAMES = ("fig6_1_scale", "fig6_2_capacity", "fig6_3_contribution", "fig6_4_finetune")
NAMES = ("泊松到达", "同刻突发")


def save(fig, out, stem):
    for fmt in ("png", "svg"):
        fig.savefig(out/f"{stem}.{fmt}", dpi=360, facecolor="white",
                    metadata={"Date": None} if fmt == "svg" else {})
    # Matplotlib 会在多行路径的行尾添加空格，统一为单个换行分隔符。
    svg=out/f"{stem}.svg"
    lines=svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("\n".join(line.rstrip() for line in lines)+"\n",encoding="utf-8")
    plt.close(fig)


def scale(data, out, stat, stem):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.86))
    fig.subplots_adjust(left=.098, bottom=.195, right=.98, top=.755, wspace=.21)
    for i,(ax, scene) in enumerate(zip(axes,LOADS)):
        a = data.query("batch_size == 8 and scenario == @scene")
        for alg,(color,marker,ls) in LINES.items():
            part = a[a.algorithm == alg].sort_values("num_requests")
            ax.plot(part.num_requests,part[stat],ls,marker=marker,mfc="white" if alg=="LTR_FAIR" else color,
                    lw=2,ms=5.6,markeredgewidth=1.5,color=color,label=alg)
        ax.set_title(NAMES[i])
        ax.set_yscale("log")
        maxval=a[stat].max()
        ticks=([1,2,4,8,16] if not i else [2,4,8,16,32,64,128])
        while maxval>ticks[-1]:
            ticks.append(2*ticks[-1])
        ax.set_ylim(ticks[0]*.93,ticks[-1]*1.055)
        ax.set_yticks(ticks,labels=ticks)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([100,200,300,500])
        ax.set_xlim(77,525)
        ax.grid(axis="y",color="#DCE4EA",lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
        ax.set_xlabel("请求数 N",labelpad=4)
    axes[0].set_ylabel("每 token 延迟"+("均值" if stat==M else " P90")+"（步/token）")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,
               bbox_to_anchor=(.52,1.005),frameon=False,columnspacing=1.6)
    save(fig,out,stem)


def capacity(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55))
    fig.subplots_adjust(left=.09,right=.896,top=.865,bottom=.19,wspace=.18)
    cmap = LinearSegmentedColormap.from_list("gain",["#F0F6F9","#AADBD4","#409B9D","#064965"])
    for i,(ax,scene) in enumerate(zip(axes,LOADS)):
        sub=data.query("contrast=='ranking' and scenario==@scene")
        tile=-sub.pivot(index="num_requests",columns="batch_size",values=M+"_change_pct")
        tile=tile.mask(tile.abs()<1e-10,0.0)
        im=ax.imshow(tile,cmap=cmap,aspect="auto",vmin=0,vmax=100)
        for (r,c),v in np.ndenumerate(tile.to_numpy()):
            ax.text(c,r,f"{v:.2f}",ha="center",va="center",color="white" if v>64 else INK,fontsize=12)
        for z in [.5,1.5,2.5]:
            ax.axhline(z,lw=1.6,color="white")
            ax.axvline(z,lw=1.6,color="white")
        ax.set_xticks(range(4),labels=tile.columns)
        ax.set_yticks(range(4),labels=tile.index)
        ax.tick_params(length=0,pad=5)
        ax.set_title(NAMES[i])
        ax.set_xlabel("并发容量 B")
        for edge in ax.spines.values():
            edge.set_visible(False)
    axes[0].set_ylabel("请求数 N")
    legend=fig.colorbar(im,cax=fig.add_axes([.918,.19,.016,.675]),ticks=[0,25,50,75,100])
    legend.outline.set_visible(False)
    legend.ax.tick_params(length=0,pad=4,labelsize=10)
    save(fig,out,FILENAMES[1])


def bars(ax,values,labels,limits,pattern,colors=None):
    if colors is None:
        colors=[TEAL if x<0 else RED for x in values]
    ax.axvline(0,color=INK,lw=1,zorder=1)
    ax.barh(np.arange(len(values)),values,color=colors,height=.55,zorder=2)
    ax.set_yticks(np.arange(len(values)),labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(*limits)
    ax.xaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0,pad=4)
    for i,v in enumerate(values):
        ax.annotate(pattern.format(v),(v,i),xytext=(4 if v>=0 else -4,0),textcoords="offset points",
                    va="center",ha="left" if v>=0 else "right",fontsize=11,
                    color=INK)


def plot_results(tables, out):
    out.mkdir(parents=True,exist_ok=True)
    set_fonts()
    scale(tables["pooled_summary"],out,M,FILENAMES[0])
    scale(tables["pooled_summary"],out,"latency_per_token_p90","supplement_p90")
    capacity(tables["comparison"],out)
    contrib=tables["length_contributions"].query(
        "num_requests==300 and batch_size==8 and after=='LTR_FAIR' and scenario=='burst'")
    contrib=contrib.set_index("length_group").loc[["1-10","11-119","120+"]]
    fig,axes=plt.subplots(1,2,figsize=(8.6,2.6))
    fig.subplots_adjust(left=.101,bottom=.05,right=.991,top=.78,wspace=.32)
    for ax,k,title,lim,pattern in zip(axes,["delay","per_token"],
              ["对总延迟均值的贡献（步）","对每 token 延迟均值的贡献（步/token）"],
              [(-16,55),(-1.78,1.03)],["{:+.2f}","{:+.3f}"]):
        ax.set_title(title,fontsize=11.6)
        bars(ax,contrib[k+"_contribution"].values,["1–10","11–119","≥120"],lim,pattern)
    save(fig,out,FILENAMES[2])
    fig,axes=plt.subplots(1,2,figsize=(8.6,2.86))
    fig.subplots_adjust(left=.098,bottom=.065,right=.987,top=.81,wspace=.28)
    for i,(ax,scene) in enumerate(zip(axes,LOADS)):
        cond="num_requests==300 and batch_size==8 and contrast=='reinforce' and scenario==@scene"
        metric=M+"_change_pct"
        per=tables["ablation_runs"].query(cond).sort_values("seed")
        pooled=tables["ablation"].query(cond)
        values=[*per[metric].tolist(),pooled[metric].iloc[0]]
        ax.set_title(NAMES[i])
        bars(ax,values,[f"种子 {x}" for x in per.seed]+["合并"],(-5.7,1.62),"{:+.2f}%",
             [TEAL if x<0 else RED for x in values[:3]]+[INK])
        ax.axhline(2.5,color="#A1B4C2",lw=.9,ls="--")
    save(fig,out,FILENAMES[3])
