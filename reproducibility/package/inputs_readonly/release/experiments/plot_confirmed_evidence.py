"""Make the three-panel confirmatory evidence figure from frozen summary tables."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


ARMS = {
    "tangent": ("Tangent", "#00675f", "-", "o"),
    "ambient": ("Ambient PCA", "#985400", "--", "s"),
    "random": ("Random", "#495e8a", "-.", "^"),
    "unstratified": ("Single stratum", "#444444", ":", "x"),
}


def title(ax, letter, heading):
    ax.set_title(f"({letter})  {heading}", loc="left", fontsize=9.0,
                 fontweight="semibold", pad=5, color="#182322")


def draw(results, out):
    with (results/"e1_e3_tables/level_diagnostics.csv").open(newline="",encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    primary = json.loads((results/"e1_e3_tables/arm_summary.json").read_text())["primary"]
    eight = json.loads((results/"e2_8d_summary.json").read_text())["arms"]
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":7.4, "axes.labelsize":8,
        "axes.linewidth":.6, "axes.spines.top":False, "axes.spines.right":False,
        "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":3,
        "ytick.major.size":3,"axes.edgecolor":"#54615e","axes.labelcolor":"#26312d",
        "xtick.color":"#34413e","ytick.color":"#34413e","pdf.fonttype":42,
        "svg.fonttype":"none","mathtext.fontset":"dejavusans",
    })
    fig=plt.figure(figsize=(7.12,3.55),facecolor="white")
    grid=fig.add_gridspec(2,2,width_ratios=(1.25,1),height_ratios=(1,.99),
                          left=.085,right=.974,top=.915,bottom=.15,wspace=.36,hspace=1.32)
    ax=fig.add_subplot(grid[:,0])
    title(ax,"a","2D commitment variance")
    for name,(label,color,style,marker) in ARMS.items():
        group=sorted((r for r in rows if r["method"]==name), key=lambda r:float(r["level"]))
        assert len(group)==13 and all(int(r["defined"])>0 for r in group)
        x,y,lo,hi=[np.array([float(r[k]) for r in group]) for k in ("level","mean_r","lower","upper")]
        if name=="tangent":
            ax.fill_between(x,lo,hi,color=color,alpha=.14,linewidth=0,zorder=1)
        ax.plot(x,y,color=color,ls=style,marker=marker,markersize=3.1,lw=1.35,
                markevery=2,label=label,zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(.000105,1); ax.set_ylim(-.035,1.)
    ax.set_xticks([.001,.01,.1,1.])
    ax.set_yticks([0,.25,.5,.75,1.])
    ax.set_xticks([],minor=True)
    ax.set_xlabel("Grid committor threshold")
    ax.set_ylabel("Variance fraction explained by strata")
    ax.grid(axis="y",lw=.45,color="#dde2e0",zorder=0)
    ax.legend(loc="lower left",bbox_to_anchor=(.015,.09),frameon=False,fontsize=7.2,
              ncol=2,handlelength=2.0,columnspacing=.9,labelspacing=.6)

    bx=fig.add_subplot(grid[0,1])
    title(bx,"b","2D positive-channel misses")
    assert primary["direction"]=="tangent minus unstratified"
    d=100*primary["risk_difference"]
    left,right=np.array(primary["newcombe95"])*100
    bx.axvline(0,color="#838e89",lw=.8,ls="--",zorder=0)
    bx.errorbar(d,0,xerr=[[d-left],[right-d]],fmt="D",color=ARMS["tangent"][1],
                ms=4,elinewidth=1.6,capsize=3)
    bx.text(d,.27,f"{d:+.1f}",ha="center",va="center",fontsize=7.2)
    bx.set_xlim(-21,5); bx.set_ylim(-.5,.55);bx.set_xticks([-20,-10,0,5])
    bx.set_yticks([]); bx.spines["left"].set_visible(False)
    bx.set_xlabel("Tangent minus single stratum (percentage points)",fontsize=7.4)

    cx=fig.add_subplot(grid[1,1])
    title(cx,"c","8D positive share among hits")
    for name,y,color in (("early",1,"#384f72"),("late",0,"#94472c")):
        record=eight[name]["w_plus_T"]
        value=100*record["point"]
        lo,hi=np.array(record["cp95"])*100
        cx.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt="o",ms=4.0,
                    color=color,elinewidth=1.5,capsize=3)
    cx.set_xlim(0,65); cx.set_ylim(-.5,1.55)
    cx.set_yticks([1,0],["Early","Late"])
    cx.set_xticks([0,20,40,60])
    cx.set_xlabel("Conditional positive-channel share (%)")
    cx.grid(axis="x",lw=.45,color="#dde2e0")

    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,format="pdf",metadata={"Title":"Confirmatory pathway-sampling controls",
        "Creator":"PROJECT EREBUS","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    draw(args.results,args.output)
