# SPDX-License-Identifier: Apache-2.0
"""Publication view of the measured TTFT ablations and per-cut results."""

def save_overview(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC")
                 if f in installed), None)

    def label(zh, en):
        return zh if font else en

    old, new, native = "#526b78", "#087462", "#7654a0"
    options = {"font.family": font or "DejaVu Sans", "axes.unicode_minus": False, "font.size": 11,
               "text.color": "#193337", "axes.labelcolor": "#40585d", "xtick.color": "#486064",
               "ytick.color": "#213b3e", "savefig.facecolor": "#ffffff"}
    names = ["baseline", "compact48", "wide24", "half64", "full128", "native64"]
    labels = [label("原配置 · 分块 24", "Original · 24"), label("原容量 · 分块 48", "Original caps · 48"),
              label("扩容 · 分块 24", "Larger caps · 24"), label("扩容 · 分块 64", "Larger caps · 64"),
              label("扩容 · 整块 128", "Larger caps · 128"), label("原生 · 64 序列", "Native · 64 seq.")]
    colors = [old, "#85989c", "#7ca79e", "#478f81", new, native]
    ttft = {n: c["metrics"]["ttft_p95_s"] for n, c in cases.items()}
    drop = (1 - ttft["full128"]["mean"] / ttft["baseline"]["mean"]) * 100
    with plt.rc_context(options):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 6.3), gridspec_kw={"width_ratios":[1.15, 1]})
        fig.subplots_adjust(left=.148, right=.973, top=.69, bottom=.235, wspace=.34)
        fig.text(.042,.885,label(f"分段版首 token 延迟下降了 {drop:.1f}%",f"Split P95 time to first token fell {drop:.1f}%"),
                 fontsize=25, weight="bold")
        fig.text(.044,.823,label("Qwen3-0.6B  ·  1 张端卡 + TP4 云卡  ·  单向 10 ms  ·  64 条 128 输入 / 128 输出请求",
                                "Qwen3-0.6B  ·  1 edge NPU + TP4 cloud  ·  10 ms each way  ·  64 requests of 128 in / 128 out"),
                 fontsize=12,color="#50666b")
        a.set_title(label("不同配置的 TTFT P95","P95 TTFT across configurations"),loc="left",fontsize=15,weight="bold",pad=14)
        for i, (name, color) in enumerate(zip(names,colors,strict=True)):
            stats=ttft[name]
            a.barh(i, stats["mean"],height=.53,color=color,zorder=2)
            a.errorbar(stats["mean"],i,xerr=[[stats["mean"]-stats["min"]],[stats["max"]-stats["mean"]]],
                       color="#233a3f",capsize=3,elinewidth=1.3,capthick=1.3,zorder=3)
            a.text(stats["max"]+.075,i,f"{stats['mean']:.3f}",va="center",fontsize=11,weight="bold" if name=="full128" else "normal")
        a.set_yticks(range(len(names)), labels);a.set_ylim(len(names)-.45,-.61)
        b.set_title(label("四个入口的优化前后对照","Before and after at each cut"),loc="left",fontsize=15,weight="bold",pad=14)
        cuts=("2","4","6","8")
        for i, cut in enumerate(cuts):
            left=cases["full128"]["by_cut"][cut]["ttft_ms_p95"]["mean"]/1000
            right=cases["baseline"]["by_cut"][cut]["ttft_ms_p95"]["mean"]/1000
            b.hlines(i,left,right,color="#c1d0cd",linewidth=3,zorder=1)
            b.scatter([left,right],[i,i],s=58,color=[new,old],zorder=2)
            for v, col, offset in ((left,new,-.24),(right,old,-.24)):
                b.text(v,i+offset,f"{v:.3f}",color=col,fontsize=11,ha="center",va="center")
        b.set_yticks(range(len(cuts)),[label("切分点 ","Cut ")+c for c in cuts]);b.set_ylim(3.47,-.55)
        handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=color,markeredgecolor=color,label=name)
                 for name,color in [(label("原配置","Original"),old),(label("整块 128","Full 128"),new)]]
        b.legend(handles=handles,ncol=2,loc="lower left",bbox_to_anchor=(-.04,-.36),frameon=False,fontsize=10)
        for ax in (a,b):
            ax.set_xlim(0,4.65);ax.set_xticks(range(5));ax.set_axisbelow(True);ax.grid(axis="x",color="#e4eae8")
            ax.set_xlabel(label("秒","Seconds"),fontsize=11)
            ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color("#b9c9c5")
            ax.tick_params(axis="y",length=0,pad=7)
        fig.text(.044,.10,label("横条为三轮 P95 均值，误差线为三轮最小至最大值。每入口每轮 16 个请求，该入口 P95 为当轮最大值。",
                                "Bars are means of three per-run P95s. Whiskers show the observed range. With 16 requests per cut, P95 equals the run maximum."),
                 color="#486064",fontsize=10)
        baseline48=ttft["native1024"]["mean"]
        fig.text(.044,.053,label(f"原生均采用 1,024 token 批上限。运行上限为 48 序列时 TTFT P95 为 {baseline48:.3f} 秒，64 序列时为 {ttft['native64']['mean']:.3f} 秒。",
                                f"Native used a 1,024-token batch limit. P95 TTFT was {baseline48:.3f} s with 48 active sequences and {ttft['native64']['mean']:.3f} s with 64."),
                 color="#486064",fontsize=10)
        output.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(output,dpi=168)
        plt.close(fig)
