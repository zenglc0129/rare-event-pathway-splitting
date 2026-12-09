"""Six-panel workflow using the physical profile and archived comparison outcomes."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from style import WIDTH, FONT, BLUE, RED, INK, GREY, csv_rows


def make_workflow(inputs):
    fig=plt.figure(figsize=(WIDTH,110/25.4))
    cols=[.027,.360,.693]
    top=[fig.add_axes([x,.565,.278,.333]) for x in cols]
    lower=[fig.add_axes([x,.077,.278,.34]) for x in cols]
    for i,ax in enumerate(top+lower):
        fig.text(ax.get_position().x0-.008,ax.get_position().y1+.030,
                 "("+chr(97+i)+")",fontweight="bold",fontsize=9.75)
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.axis("off")

    def arrow(ax,x,y,x2,y2,col=INK,style="-",width=1.05):
        ax.add_patch(FancyArrowPatch((x,y),(x2,y2),arrowstyle="-|>",mutation_scale=9,
                    shrinkA=0,shrinkB=0,lw=width,ls=style,color=col,clip_on=False))

    a,b,c=top
    # Two explanatory paths. The lower path crosses the section again after its first hit.
    for x,label in ((.09,"A"),(.92,"B")):
        a.plot([x,x],[.12,.85],color=INK,lw=1.4)
        a.text(x,.94,label,ha="center")
    a.plot([.50,.50],[.12,.85],color=GREY,ls=":",lw=.85)
    a.text(.50,.94,"Section",ha="center")
    a.plot([.18,.27,.36,.50,.59,.69,.78,.92],[.49,.56,.48,.69,.64,.78,.72,.73],
           color=BLUE,lw=1.1)
    a.plot([.18,.33,.44,.50,.60,.47,.66,.79,.92],[.49,.41,.37,.30,.38,.43,.38,.26,.30],
           color=RED,ls="--",lw=1.1)
    a.plot(.18,.49,"o",ms=3.5,color=INK)
    a.plot(.50,.69,"o",ms=4.0,color=BLUE)
    a.plot(.50,.30,"s",ms=4.0,color=RED)
    a.text(.66,.86,r"$I=1$",color=BLUE)
    a.text(.65,.15,r"$I=0$",color=RED)

    reference=[r for r in csv_rows(inputs/"profiles.csv") if float(r["p"])==.125
               and float(r["f"])==.25 and float(r["eta"])==0]
    reference.sort(key=lambda r:float(r["s"]))
    x=np.array([float(r["s"])/np.log(8.) for r in reference])
    y=np.array([float(r["phi"]) for r in reference])
    assert len(reference)==151 and abs(y[0])<1e-12 and abs(y[-1]-1)<1e-12
    b.set_axis_on()
    # Shift the actual axes inwards to leave room for the y-axis label.
    p=b.get_position()
    b.set_position([p.x0+.030,p.y0+.052,p.width-.045,p.height-.085])
    b.plot(x,y,color=BLUE,lw=1.2)
    b.set(xlim=(0,1),ylim=(0,1.065),xticks=[0,.5,1],yticks=[0,.5,1],
          xlabel=r"$s/L$",ylabel=r"$\phi(s)$")
    b.text(.97,.49,r"$H_s=E^*[I\mid\mathrm{prefix}]$",ha="right",transform=b.transAxes)
    b.text(.97,.25,r"$\phi=\mathrm{Var}^*(H_s)/[w(1-w)]$",ha="right",transform=b.transAxes)

    for yy in (.23,.53,.78): c.plot([.02,.985],[yy,yy],color="#b3bac0",lw=.85)
    c.plot([.02,.984],[.78,.78],color=BLUE,lw=1.35)
    c.plot([.47,.984],[.53,.53],color=BLUE,lw=1.35)
    arrow(c,.47,.765,.47,.55,BLUE,width=1.2)
    c.plot(.47,.78,marker="o",ms=3.8,color=INK)
    c.plot(.47,.53,marker="s",ms=4,mfc="white",mec=INK)
    for yy in (.53,.78): arrow(c,.91,yy,.78,yy,INK,width=.9)
    c.text(.02,.850,"Parent")
    c.text(.02,.593,"Victim")
    c.text(.53,.64,"copy",color=BLUE)
    c.text(.98,.058,r"Level $s$",ha="right")
    c.text(.02,.058,"Uniform distinct pair")

    decisions=csv_rows(inputs/"decisions.csv")
    equivalent=sum(r["test"]=="variance_ratio" and r["decision"]=="equivalent" for r in decisions)
    budgets=sorted(int(r["n"]) for r in decisions if r["test"]=="budget_relative_rmse")
    assert len(decisions)==6 and equivalent==4 and budgets==[35,70]
    cards=[
       ("Finite population",[("Profile → pair covariance",BLUE),("Fraction variance, "+r"$\mathrm{Var}(\hat{w})$",INK),
        ("Joint rate "+r"$Nr^2$,  $r=1-1/N$",INK),("Invert for the RMSE budget",INK),("Miss bound from neutral roots",INK)]),
       ("Numerical checks",[("Exact strip first passage",BLUE),("Finite-state generator moments",INK),
        ("Endpoint AMS with overshoot",INK),("Variance ratios match theory",INK),
        (f"Budget RMSE at $N$ = {budgets[0]}, {budgets[1]}",INK)]),
       ("Validity limits",[("Continuous strong Markov paths",INK),("Exact committor, no overshoot",INK),
        ("Neutral, independent futures",INK),("Beyond: physical-time selection,",RED),
        ("biased copying, discrete overshoot",RED)])]
    for ax,(head,body) in zip(lower,cards):
        ax.add_patch(FancyBboxPatch((.012,.013),.976,.974,boxstyle="round,pad=0.005,rounding_size=.018",
                                   ec=GREY,fc="white",lw=.7))
        ax.text(.048,.886,head,ha="left",va="center",weight="bold",fontsize=FONT)
        ax.plot([.047,.949],[.800,.800],color="#aeb5b9",lw=.6)
        for i,(txt,color) in enumerate(body):
            ax.text(.048,.687-.132*i,txt,color=color,va="center",fontsize=FONT)
    # Figure-coordinate arrows cross the spaces between panels, outside their text areas.
    def connect(p0,p1,dashed=False):
        fig.add_artist(FancyArrowPatch(p0,p1,transform=fig.transFigure,arrowstyle="-|>",
                       mutation_scale=9,ls="--" if dashed else "-",lw=.85,color=INK))
    connect((.301,.716),(.325,.716)); connect((.637,.716),(.676,.716))
    connect((.308,.241),(.354,.241)); connect((.639,.241),(.686,.241),True)
    fig.add_artist(plt.Line2D([.832,.832,.163],[.548,.507,.507],transform=fig.transFigure,
                               color=GREY,lw=.72))
    connect((.163,.508),(.163,.446))
    return fig

