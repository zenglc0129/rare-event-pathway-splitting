"""Draw the two registered physical-diffusion figures from saved references and run summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np


COLORS={'early':'#006d77','middle':'#a64b00','late':'#594b9c'}
MARK={'early':'o','middle':'s','late':'^'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def interval(ax,x,rr,estimate,lower,upper,**kw):
    y=np.array([float(r[estimate]) for r in rr]); lo=np.array([float(r[lower]) for r in rr]); hi=np.array([float(r[upper]) for r in rr]);
    ax.vlines(x,lo,hi,color=kw['color'],lw=1.0); ax.plot(x,y,lw=0,**kw)


def panel(ax,label):
    ax.text(-.01,1.06,label,weight='bold',transform=ax.transAxes)
    ax.grid(axis='y',lw=.45,color='#d9dddf',zorder=0); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)


def output(fig,directory,name):
    fig.savefig(directory/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(directory/(name+'.png'),dpi=360); plt.close(fig)


def make(root,table,directory):
    directory.mkdir(parents=True,exist_ok=False)
    profiles=rows(root/'theory/T05_verified_reference/profiles.csv'); est=rows(table/'estimators.csv'); tests=rows(table/'decisions.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.labelsize':8.7,'pdf.fonttype':42,
                         'axes.unicode_minus':True,'legend.fontsize':7.6,'lines.markersize':4})
    fig,ax=plt.subplots(1,3,figsize=(7.25,2.9)); fig.subplots_adjust(left=.08,bottom=.26,right=.985,top=.84,wspace=.49)
    ns=np.array([16,32,64,128,256,512]);
    for section,f in [('early',.25),('middle',.5),('late',.75)]:
        sel=sorted([r for r in profiles if float(r['p'])==.125 and float(r['f'])==f and float(r['eta'])==0],key=lambda r:float(r['s']))
        ax[0].plot([float(r['s'])/np.log(8) for r in sel],[float(r['phi']) for r in sel],color=COLORS[section],lw=1.65)
        for a,target in zip(ax[1:],('W','J')):
            rr=sorted([r for r in est if r['layer']=='level' and float(r['p'])==.125 and r['section']==section and r['quantity']==target and int(r['n']) in ns and r.get('relative_variance_lo')],key=lambda r:int(r['n']))
            if not rr: continue
            x=np.array([int(r['n']) for r in rr]); a.plot(x,[float(r['predicted_variance'])/float(r['target'])**2 for r in rr],color=COLORS[section],lw=1.2)
            shift={'early':.975,'middle':1,'late':1.025}[section]; interval(a,x*shift,rr,'relative_variance','relative_variance_lo','relative_variance_hi',color=COLORS[section],marker=MARK[section],mfc='white',mew=.9)
    for a,title in zip(ax,['(a) Commitment profile','(b) Channel fraction','(c) Joint probability']): panel(a,title)
    ax[0].set(xlabel='Fractional log depth  $s/L$',ylabel='Information fraction  $\\phi(s)$',xlim=(0,1),ylim=(-.03,1.04))
    for a in ax[1:]:
        a.set(xscale='log',yscale='log',xlabel='Particles  $N$',ylabel='Relative variance'); a.set_xticks([16,64,256,512],[16,64,256,512]); a.minorticks_off()
    keys=[Line2D([],[],color=COLORS[k],marker=MARK[k],mfc='white',label=k.capitalize()) for k in COLORS]
    fig.legend(handles=keys,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005)); output(fig,directory,'diffusion_prediction')

    fig,ax=plt.subplots(1,3,figsize=(7.25,2.9)); fig.subplots_adjust(left=.085,bottom=.27,right=.98,top=.82,wspace=.56)
    for a,s in zip(ax,['(a) Particle budget','(b) Success probability','(c) Channel variance']): panel(a,s)
    rr=sorted((r for r in tests if r['test']=='budget_relative_rmse' and r['upper']),key=lambda r:r['quantity']);
    for i,r in enumerate(rr):
        val=float(r['point']); end=float(r['upper']); ax[0].plot([i,i],[val,end],color='#273447',lw=1.4); ax[0].plot(i,val,'o',color='#273447'); ax[0].plot(i,end,'_',color='#273447',ms=9)
    ax[0].set_xticks(range(len(rr)),[f"{r['quantity']}\n$N$ = {r['n']}" for r in rr]); ax[0].set(xlim=(-.45,max(1,len(rr)-1)+.45),ylabel='Single-run relative RMSE'); ax[0].axhline(.25,color='#666',ls='--',lw=1.)
    grid=[r for r in est if r['layer']=='grid' and int(r['n'])==64 and float(r['p'])==.125]
    for s,shift in [('early',.95),('late',1.05)]:
        for a,obs,metric in [(ax[1],'P','mean'),(ax[2],'W','empirical_over_theory')]:
            rr=sorted((r for r in grid if r['section']==s and r['quantity']==obs and r.get(metric)),key=lambda r:float(r['dt']))
            if not rr: continue
            x=np.array([float(r['dt']) for r in rr]); lo,hi=('mean_lo','mean_hi') if obs=='P' else ('ratio_lo','ratio_hi')
            interval(a,x*shift,rr,metric,lo,hi,color=COLORS[s],marker=MARK[s],mfc='white')
            if s=='early' and obs=='P': a.plot(x,[float(r['grid_target']) for r in rr],color='#444',lw=1.4,ls=':')
    for a in ax[1:]:
        a.set_xscale('log'); a.set(xlabel='Time step  $\\Delta t$'); a.set_xticks([.00025,.001,.004],['.00025','.001','.004']); a.minorticks_off(); a.tick_params(axis='x',labelsize=7.5)
    ax[1].set_ylabel('Mean estimated probability'); ax[1].axhline(.125,color='#666',ls='--',lw=1.)
    ax[2].set_ylabel('Empirical / ideal variance'); ax[2].axhline(1.,color='#666',ls='--',lw=1.)
    fig.legend(handles=[keys[0],keys[2],Line2D([],[],color='#444',ls=':',label='Grid-time reference')],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005)); output(fig,directory,'diffusion_budget_grid')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--tables',type=Path,required=True);cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args(); make(a.root,a.tables,a.output)
