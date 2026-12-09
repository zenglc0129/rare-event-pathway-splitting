"""Fixed-weight strip, deterministic reference checks and exact six-root enumeration."""
from fractions import Fraction
from itertools import product
from math import exp, log
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from style import WIDTH, BLUE, RED, INK, GREY, FONT, panel, csv_rows as read_rows
TEAL, PURPLE, OCHRE = BLUE, INK, RED
SECTIONS = {"early": (TEAL, "o"), "late": (PURPLE, "^")}
CASES = [(section, w) for section in SECTIONS for w in (.50, .03)]
STYLES = {("early", .50): "-", ("early", .03): "--",
          ("late", .50): "-.", ("late", .03): ":"}
RATES = (1e-4, 1e-6)


def style(section, w):
    color, marker = SECTIONS[section]
    return dict(color=color, marker=marker, ls=STYLES[section, w],
                mfc=color if w == .03 else "white", mec=color, ms=4.3, mew=.9)


def title(ax, text):
    panel(ax,text[1])


def grid(ax, direction="y"):
    ax.grid(False)


def key(row):
    return float(row["p"]), row["section"], float(row["w"])


def bar(ax, x, row, val, low, high, section, w, capsize=2):
    y, lo, hi = (float(row[k]) for k in (val, low, high))
    assert lo <= y <= hi
    parts = style(section, w)
    parts["ls"] = "none"
    ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], capsize=capsize, elinewidth=.95, capthick=.8,
                **parts)


def rare_regime(data):
    profiles = read_rows(data / "reference_profiles.csv")
    results = read_rows(data / "figure_variance.csv")
    budget = read_rows(data / "figure_budget.csv")
    by_result = {(*key(r), int(r["N"]), r["quantity"]): r for r in results}
    by_budget = {(*key(r), float(r["epsilon"])): r for r in budget}
    assert len(results) == len(by_result) == 32 and len(budget) == len(by_budget) == 16

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(WIDTH,128/25.4))
    fig.subplots_adjust(left=.083, right=.984, bottom=.22, top=.938, hspace=.94, wspace=.355)
    for ax, head in zip((a,b,c,d), ("(a) Commitment at " + r"$p=10^{-4}$",
            "(b) Channel-fraction variance", "(c) Joint-mass variance", "(d) Relative-error budgets")):
        title(ax, head)
        grid(ax)
    for sec, w in CASES:
        pts = sorted((r for r in profiles if key(r) == (1e-4, sec, w)), key=lambda r: float(r["s"]))
        assert len(pts) > 500
        sx = np.array([float(r["s_over_L"]) for r in pts])
        phi = np.array([float(r["phi"]) for r in pts])
        f = float(pts[0]["f"])
        assert phi[0] == 0 and phi[-1] == 1
        steps = [.38, .8] if w == .50 else [.55, .90]
        markers = [int(np.argmin(abs(sx-target*f))) for target in steps]
        a.plot(sx, phi, markevery=markers, **style(sec,w))
    a.set(xlabel=r"Fractional log depth  $s/L$", ylabel=r"Profile  $\phi$",
          xlim=(-.01,1.015), ylim=(-.035,1.05), xticks=[0,.25,.50,.75,1], yticks=[0,.5,1])
    groups = list(product(RATES, (64,256)))
    offsets = np.array([-.25,-.095,.075,.24])
    for ax, quantity in ((b,"W"),(c,"J")):
        ax.axhline(1, color=GREY, ls="--", lw=.9)
        for i,(p,n) in enumerate(groups):
            for shift,(sec,w) in zip(offsets,CASES):
                row = by_result[p,sec,w,n,quantity]
                bar(ax, i+shift, row, "ratio","ratio_lo","ratio_hi", sec,w)
                if (p,n,sec,w) == (1e-4,256,"late",.03):
                    assert float(row["ratio_hi"]) < 1
                    ax.annotate(f'{float(row["ratio"]):.3f}', (i+shift,float(row["ratio"])),
                                xytext=(i+.50,.59), fontsize=FONT,ha="left",va="center",color=PURPLE,
                                arrowprops=dict(arrowstyle="-",color=PURPLE,lw=.65,shrinkA=1,shrinkB=3))
        label="Fraction variance ratio" if quantity=="W" else "Joint-mass variance ratio"
        ax.set(xlim=(-.42,3.44),ylim=(.51,1.87),ylabel=label,
               xlabel=r"Population $N$, launch $p$",yticks=[.6,1,1.4,1.8])
        ax.set_xticks(range(4),[r"64"+"\n"+r"$10^{-4}$",r"256"+"\n"+r"$10^{-4}$",
                                  r"64"+"\n"+r"$10^{-6}$",r"256"+"\n"+r"$10^{-6}$"])
    d.axhline(1,color=GREY,ls="--",lw=.9)
    for i,p in enumerate(RATES):
        for shift,(sec,w) in zip(offsets,CASES):
            row = by_budget[p,sec,w,.25]
            assert int(row["N_w_lower"]) <= int(row["N_w_central"]) <= int(row["N_w_upper"])
            bar(d, i+shift, row, "ratio_central", "ratio_lo", "ratio_hi",sec,w,capsize=4)
    d.set(yscale="log", xlim=(-.45,1.45),ylim=(.48,81),ylabel=r"Budget ratio  $N_w/N_p$",
          xlabel=r"Launch probability  $p$")
    d.set_xticks([0,1],[r"$10^{-4}$",r"$10^{-6}$"])
    d.set_yticks([.5,1,5,10,50],["0.5","1","5","10","50"])
    d.yaxis.set_minor_locator(NullLocator())
    handles = [Line2D([],[],label=f"{sec.capitalize()}, "+r"$w=$"+f"{w:.2f}",**style(sec,w))
               for sec,w in CASES]
    fig.legend(handles=handles, loc="lower center",bbox_to_anchor=(.51,.015),ncol=4,
               handlelength=2.1,handletextpad=.4,columnspacing=1.2,labelspacing=.30)
    return fig


def six_root_values():
    # Weights in units of half an initial root. A sign-1 hit gives a full root.
    single = [(0,False,Fraction(23,32)),(1,False,Fraction(1,16)),
              (2,False,Fraction(3,32)),(2,True,Fraction(1,8))]
    assert sum(x[2] for x in single)==1
    equal_mass = equal_miss = pool_mass = pool_miss = Fraction(0)
    for outcome in product(single,repeat=6):
        mass=Fraction(1)
        for _,_,prob in outcome:
            mass *= prob
        units = [x[0] for x in outcome]
        hit = any(x[1] for x in outcome)
        if units == [1]*6:
            equal_mass += mass
            if not hit: equal_miss += mass
        # At delta=.05, w=.5, six roots qualify by the numerical cutoff only
        # if all six are half or all six are full, as checked by enumeration.
        denom=sum(i*i for i in units)
        nominal=bool(denom) and sum(units)**2 / denom * .5 >= log(20)
        assert nominal == (len(set(units))==1 and units[0]>0)
        if nominal:
            pool_mass += mass
            if not hit: pool_miss += mass
    assert equal_mass==Fraction(1,16**6) and equal_miss==equal_mass
    assert pool_mass==Fraction(117713,1073741824) and pool_miss/pool_mass==Fraction(793,117713)
    return equal_miss/equal_mass, exp(-3), pool_miss/pool_mass


def root_resolution():
    fig = plt.figure(figsize=(WIDTH,111/25.4))
    g = fig.add_gridspec(2,2,left=.072,right=.978,top=.906,bottom=.134,
                         hspace=.83,wspace=.43,height_ratios=[1.15,.9])
    a,b = fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1])
    c = fig.add_axes([.280,.135,.696,.30])
    title(a,"(a) Neutral root weights"); title(b,"(b) Neutral certificate")
    title(c,"(c) Physical-time selection, six roots")
    a.set(xlim=(0,1),ylim=(-.36,2.69));a.axis("off")
    a.text(.015,2.37,"Root",weight="bold");a.text(.92,2.37,r"$W_i$",ha="center",weight="bold")
    for j in range(3):
        a.plot(.11,j,marker="o",mfc="white",mec=INK,ms=4)
    for xs,ys,co in [([.13,.42,.58,.72],[2,2,2.18,2.18],TEAL),
                     ([.42,.58,.72],[2,1.82,1.82],TEAL),
                     ([.13,.72],[1,1],PURPLE),([.13,.43],[0,0],GREY)]:
        a.plot(xs,ys,color=co,ls="-." if co==PURPLE else "-")
    a.plot([.72,.72],[2.18,1.82],ls="none",marker="o",color=TEAL,ms=3.6)
    a.plot(.72,1,marker="^",color=PURPLE,ms=4)
    a.plot(.43,0,marker="x",color=GREY,ms=4.1)
    for y,val in ((2,r"$1/4$"),(1,r"$3/4$"),(0,r"$0$")):
        a.text(.92,y,val,ha="center",va="center")
    a.text(.015,-.34,r"$M_s=2,\quad M_{\rm eff}=1.6$",ha="left")
    m=np.linspace(1,40,400)
    cutoff=log(20)/m
    b.fill_between(m,np.minimum(1,cutoff),1,color="#cce7f5")
    b.plot(m,cutoff,color=TEAL)
    b.text(22,.70,"Certified",color=BLUE,ha="center")
    b.text(30,.190,r"$\delta=0.05$",ha="center")
    b.set(xlim=(1,40),ylim=(0,1),ylabel=r"Channel share  $w$",xlabel=r"Effective roots  $M_{\rm eff}$",
          xticks=[1,10,20,30,40],yticks=[0,.5,1])
    grid(b)
    actual, invalid, pooled = six_root_values()
    xs=[float(actual),invalid,float(pooled)]
    c.axhline(.5,color="#d4d9dc",lw=.7)
    for x,y,mk,col in zip(xs,[2,1,0],["o","x","s"],[PURPLE,OCHRE,TEAL]):
        c.plot(x,y,marker=mk,ms=5.1,mfc="white",mec=col,mew=1.2)
    c.annotate(r"$1$", (1,2),xytext=(-6,2),textcoords="offset points",ha="right",va="bottom")
    c.annotate(r"$e^{-3}$", (invalid,1),xytext=(6,0),textcoords="offset points",va="center")
    c.annotate(r"$793/117713$", (float(pooled),0),xytext=(6,0),textcoords="offset points",va="center")
    c.set(xscale="log",xlim=(.0043,1.25),ylim=(-.45,2.68),
          xlabel="Miss probability or nominal value")
    c.set_yticks([2,1,0],["All half, conditional","Neutral formula (invalid)","Pooled, nominally eligible"])
    c.set_xticks([.01,.05,.1,1],["0.01","0.05","0.1","1"])
    c.xaxis.set_minor_locator(NullLocator());grid(c,"x")
    return fig


def reference_sensitivity(data):
    # Lambda is independent of epsilon. Use one row per physical reference.
    bounds={key(r):r for r in read_rows(data/"budget_table.csv") if float(r["epsilon"])==.25}
    check={key(r):r for r in read_rows(data/"reference_checks.csv")}
    keys=list(product(RATES,("early","late"),(.5,.03)))
    assert len(keys)==len(bounds)==len(check)==8
    fig,(a,b)=plt.subplots(1,2,figsize=(WIDTH,83/25.4),sharey=True)
    fig.subplots_adjust(left=.165,right=.980,bottom=.225,top=.793,wspace=.20)
    title(a,r"(a) Depth bracket");title(b,r"(b) Profile checks")
    labels=[]
    for i,k in enumerate(keys):
        p,sec,w=k; y=7-i
        row=bounds[k]; central=float(row["Lambda"])
        lo=float(row["Lambda_lo"])-central; hi=float(row["Lambda_hi"])-central
        assert lo<=0<=hi
        color,mark=SECTIONS[sec]
        a.plot([lo,hi],[y,y],color=color,lw=1.3)
        a.plot([lo,hi],[y,y],ls="none",marker="|",color=color,ms=5)
        a.plot(0,y,marker=mark,mfc=color if w==.03 else "white",mec=color,ms=3.4)
        stats=check[k]
        for col,co,marker,dy in [("phi_order_shift",TEAL,"o",.09),("physical_phi_shift",OCHRE,"s",-.09)]:
            assert float(stats[col])>0
            b.plot(float(stats[col]),y+dy,marker=marker,mec=co,mfc="white",ms=4)
        power=-4 if p==1e-4 else -6
        labels.append(rf"$10^{{{power}}}$, {sec[0].upper()}, {w:.2f}")
    a.set_yticks(range(7,-1,-1),labels)
    a.set_ylabel(r"$p$, section, $w$",labelpad=4)
    a.set(xlim=(-.0148,.056),xlabel=r"Depth-bound offset  ($10^{-2}$)")
    a.set_xticks([-.01,0,.02,.04],["−1","0","2","4"])
    a.axvline(0,color=GREY,lw=.75,ls="--",zorder=0)
    b.set(xscale="log",xlim=(1e-13,1.4e-7),xlabel=r"Maximum absolute $\phi$ difference")
    b.set_xticks([1e-12,1e-10,1e-8]); b.xaxis.set_minor_locator(NullLocator())
    for ax in (a,b):
        ax.set_ylim(-.65,7.65);ax.axhline(3.5,color="#bac3c7",lw=.65)
        grid(ax,"x")
    b.tick_params(axis="y",length=0)
    modes=[Line2D([],[],ls="none",marker=mk,mfc="white",mec=co,label=la,ms=4)
           for mk,co,la in [("o",TEAL,"96 vs 192 nodes"),("s",OCHRE,"Physical-coordinate integral")]]
    b.legend(handles=modes,loc="lower center",bbox_to_anchor=(.52,1.165),ncol=2,
             handletextpad=.08,columnspacing=.5,borderaxespad=0,handlelength=1.0)
    return fig
