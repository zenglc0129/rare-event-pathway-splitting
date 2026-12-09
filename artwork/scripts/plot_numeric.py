"""Numeric panels using archived fields, ensemble summaries and work comparisons."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from style import WIDTH, INK, GREY, BLUE, RED, FONT, csv_rows, panel, SECTIONS
NPZ_KEYS=('x_801','y_801','D0p060_d0p200_801_q_star','D0p060_d0p200_801_p_plus')

def panels(titles, height=2.72, widths=(1,1,1), left=.091, right=.985, gap=.59, bottom=.32):
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,height),gridspec_kw={'width_ratios':widths})
    fig.subplots_adjust(left=left,right=right,bottom=bottom,top=.85,wspace=gap)
    for i,(ax,title) in enumerate(zip(axes,titles)):
        panel(ax,chr(97+i))
    return fig,axes


def handles(styles):
    return [Line2D([],[],label=k,color=c,marker=m,ls=ls,mfc='white',mew=.95,ms=4) for k,(c,m,ls) in styles.items()]


def legend(fig,items):
    fig.legend(handles=items,ncol=len(items),loc='lower center',bbox_to_anchor=(.515,.012),
               handlelength=2.0,handletextpad=.4,columnspacing=1.15,borderaxespad=0)


def samples(ax,x,rr,v,lo,hi,color,mark):
    y,l,h=(np.array([float(r[c]) for r in rr]) for c in (v,lo,hi))
    assert np.all(l<=y) and np.all(y<=h)
    ax.errorbar(x,y,yerr=[y-l,h-y],fmt=mark,mfc='white',mec=color,color=color,mew=.95,ms=3.9,
                elinewidth=.9,capthick=.8,capsize=1.65,ls='none',zorder=4)


def main_prediction(paths):
    profiles=csv_rows(paths['profiles.csv']); estimates=csv_rows(paths['estimators.csv'])
    fig,axes=panels(['Commitment','Channel fraction','Joint probability'],height=70/25.4,gap=.60,left=.075,bottom=.32)
    nset=[16,32,64,128,256,512]
    for section,f,shift in [('early',.25,.975),('middle',.5,1.),('late',.75,1.025)]:
        color,mark,style=SECTIONS[section]
        rr=sorted((r for r in profiles if float(r['p'])==.125 and float(r['f'])==f and float(r['eta'])==0),key=lambda r:float(r['s']))
        x=np.array([float(r['s'])/np.log(8.) for r in rr]); y=np.array([float(r['phi']) for r in rr]);
        assert len(x)>100 and abs(x[-1]-1)<1e-12
        axes[0].plot(x,y,color=color,ls=style)
        reveal=np.argmin(np.abs(x-f)); assert abs(x[reveal]-f)<1e-12
        axes[0].plot(x[reveal],y[reveal],marker=mark,ls='none',mfc='white',mec=color,mew=1.0,ms=4.1,zorder=5)
        for ax,obs in zip(axes[1:],('W','J')):
            rows=sorted((r for r in estimates if r['layer']=='level' and float(r['p'])==.125 and r['section']==section and r['quantity']==obs and int(r['n']) in nset),key=lambda r:int(r['n']))
            assert [int(r['n']) for r in rows]==nset and all(int(r['defined'])==1024 for r in rows)
            ax.plot(nset,[float(r['predicted_variance'])/float(r['target'])**2 for r in rows],color=color,ls=style)
            samples(ax,np.array(nset)*shift,rows,'relative_variance','relative_variance_lo','relative_variance_hi',color,mark)
    axes[0].set(xlabel='Log depth  $s/L$',ylabel='Profile  $\\phi(s)$',xlim=(-.025,1.025),ylim=(-.04,1.055),xticks=[0,.5,1],yticks=[0,.5,1]);
    for ax,label in zip(axes[1:],('Relative variance (fraction)','Relative variance (joint mass)')):
        ax.set(xscale='log',yscale='log',xlabel='Particles  $N$',ylabel=label); ax.set_xticks([16,64,256,512],['16','64','256','512']);ax.minorticks_off()
    ymin=min(ax.get_ylim()[0] for ax in axes[1:])
    ymax=max(ax.get_ylim()[1] for ax in axes[1:])
    for ax in axes[1:]: ax.set_ylim(ymin,ymax)
    legend(fig,handles({name.capitalize():style for name,style in SECTIONS.items()})); return fig


def budget_grid(paths):
    est=csv_rows(paths['estimators.csv']); budgets=[r for r in csv_rows(paths['decisions.csv']) if r['test']=='budget_relative_rmse']
    refs={float(r['dt']):float(r['p_grid']) for r in csv_rows(paths['discrete_reference.csv']) if float(r['p'])==.125 and int(r['nodes'])==512}
    fig,ax=panels(['Particle budget','Success probability','Share variance'],height=73/25.4,widths=(.88,1.02,1),left=.088,right=.984,gap=.73,bottom=.36)
    budgets.sort(key=lambda r:r['quantity']); assert [int(r['n']) for r in budgets]==[35,70]
    for i,r in enumerate(budgets):
        v,h=float(r['point']),float(r['upper']); ax[0].vlines(i,v,h,color=INK,lw=1.18); ax[0].plot(i,h,marker='_',ms=7,color=INK); ax[0].plot(i,v,marker=('o','s')[i],ms=4.3,color=INK)
    ax[0].axhline(.25,ls='--',color=GREY,lw=.9); ax[0].set(xlim=(-.45,1.45),ylabel='Relative RMSE')
    ax[0].set_xticks([0,1],[r'$\hat{p}$'+'\n'+r'$N=35$',r'$\hat{w}$'+'\n'+r'$N=70$'])
    steps=np.array(sorted(refs)); assert np.allclose(steps,[.00025,.001,.004]); ax[1].plot(steps,[refs[dt] for dt in steps],color=INK,ls=':',lw=1.2)
    for sec,shift in [('early',.95),('late',1.05)]:
        col,m,_=SECTIONS[sec]
        for a,obs,stat,lo,hi in ((ax[1],'P','mean','mean_lo','mean_hi'),(ax[2],'W','empirical_over_theory','ratio_lo','ratio_hi')):
            rr=sorted((r for r in est if r['layer']=='grid' and r['section']==sec and float(r['p'])==.125 and int(r['n'])==64 and r['quantity']==obs),key=lambda r:float(r['dt']))
            assert len(rr)==3 and all(int(r['defined'])==768 for r in rr)
            if obs=='P': assert all(abs(float(r['grid_target'])-refs[float(r['dt'])])<1e-12 for r in rr)
            samples(a,steps*shift,rr,stat,lo,hi,col,m)
    for a in ax[1:]:
        a.set_xscale('log'); a.set_xlim(.00019,.0053); a.set_xticks(steps,['0.25','1','4']);a.minorticks_off();a.set_xlabel(r'Time step  $\Delta t$  ($10^{-3}$)')
    ax[1].set_ylabel(r'Mean estimated $\hat{p}$',labelpad=5.0)
    ax[1].axhline(.125,ls='--',color=GREY,lw=.9)
    ax[1].set_yticks([.125,.135,.145,.155])
    ax[2].set_ylabel('Empirical / ideal variance'); ax[2].axhline(1,ls='--',color=GREY,lw=.9)
    legend(fig,handles({'Early':(*SECTIONS['early'][:2],'none'),'Late':(*SECTIONS['late'][:2],'none')})+
           [Line2D([],[],ls=':',color=INK,label='Grid-time reference'),Line2D([],[],ls='--',color=GREY,label='Continuous value / ideal')]); return fig


def field_reference(paths):
    with np.load(paths['reference_fields.npz'],allow_pickle=False) as z: x,y,q,pp=(z[k] for k in NPZ_KEYS)
    assert q.shape==(801,801) and pp.shape==(401,801)
    fig,ax=panels(['Success field','Channel share','Abrupt decision'],height=87/25.4,widths=(1.,.74,1.18),gap=.65,left=.075,bottom=.31)
    share=np.divide(pp,q[:len(pp)],out=np.full_like(pp,np.nan),where=q[:len(pp)]>1e-12)
    for a,z,xs,cm,lo,hi,label in [(ax[0],np.log10(np.maximum(q,1e-8)),x,'viridis',-8,0,r'$\log_{10}q$'),(ax[1],share,x[:len(pp)],'cividis',0,1,r'$p_+/q$')]:
        # Array samples sit on grid nodes. Half-cell margins position the pixel centers on the nodes.
        dx,dy=(xs[1]-xs[0])/2,(y[1]-y[0])/2
        a.grid(False); im=a.imshow(z.T,extent=(xs[0]-dx,xs[-1]+dx,y[0]-dy,y[-1]+dy),origin='lower',vmin=lo,vmax=hi,cmap=cm,interpolation='nearest',aspect='equal')
        a.set(xlim=(xs[0],xs[-1]),ylim=(y[0],y[-1]))
        a.plot(-.55,-.2,marker='o',mfc='white',mec='black',ms=4.6,mew=.85); a.set(xlabel='$x$',yticks=[-2,0,2]);
        a.set_xticks([-1,0,1] if hi==0 else [-1,0]); axpos=a.get_position(); cbax=fig.add_axes([axpos.x0,.155,axpos.width,.032]); cb=fig.colorbar(im,cax=cbax,orientation='horizontal',ticks=([lo,(lo+hi)/2,hi] if hi==0 else [0,.5,1]));cb.ax.set_xlabel(label,labelpad=1); cb.outline.set_linewidth(.5)
        cb.solids.set_rasterized(False)
    ax[0].set_ylabel('$y$'); ax[1].set_ylabel('$y$',labelpad=1)
    nn=np.arange(2,401)
    for depth,(col,m,style) in zip((0,2,8),SECTIONS.values()):
        spread=np.sqrt((1.-.03)/.03*(1-(1-1/nn)*np.exp(-2*depth/(nn-1))))
        ax[2].loglog(nn,spread,ls=style,color=col,marker=m,markevery=[6,30,126,398],ms=3.0,mfc='white',label=str(depth))
    ax[2].set(xlabel='Particles  $N$',ylabel='Relative standard deviation'); ax[2].set_xticks([2,20,200],['2','20','200'])
    ax[2].set_yticks([.3,.5,1,2,4],['0.3','0.5','1','2','4']); ax[2].minorticks_off()
    ax[2].legend(*ax[2].get_legend_handles_labels(),title='Depth',loc='lower left',ncol=1,
                 borderpad=.20,handletextpad=.4,handlelength=1.7,title_fontsize=FONT,fontsize=FONT)
    return fig


def controls(paths):
    rows=csv_rows(paths['levels.csv']); primary=json.loads(paths['arm_summary.json'].read_text())['primary']; high=json.loads(paths['e2_8d_summary.json'].read_text())['arms']
    fig=plt.figure(figsize=(WIDTH,94/25.4)); grid=fig.add_gridspec(2,2,width_ratios=[1.35,1],left=.088,right=.978,top=.895,bottom=.178,wspace=.39,hspace=1.26)
    ax,bx,cx=fig.add_subplot(grid[:,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,1]);
    for letter,a in zip("abc",(ax,bx,cx)): panel(a,letter)
    styles={'tangent':('Tangent',BLUE,'o','-'),'ambient':('Ambient PCA',RED,'s','--'),'random':('Random',INK,'^','-.'),'unstratified':('One stratum',GREY,'x',':')}
    for name,(label,col,m,ls) in styles.items():
        rr=sorted((r for r in rows if r['method']==name),key=lambda r:float(r['level'])); assert len(rr)==13 and all(int(r['defined'])>0 for r in rr)
        x,y,lo,hi=([float(r[k]) for r in rr] for k in ('level','mean_r','lower','upper'))
        if name=='tangent': ax.fill_between(x,lo,hi,color=col,alpha=.16,linewidth=0)
        ax.plot(x,y,color=col,marker=m,mfc='white',ls=ls,ms=3.45,markevery=2,label=label)
    ax.set(xscale='log',xlim=(.000105,1.),ylim=(-.035,1.),ylabel='Variance fraction explained',xlabel='Grid committor threshold',yticks=[0,.25,.5,.75,1]); ax.set_xticks([.001,.01,.1,1]); ax.minorticks_off()
    ax.legend(loc='lower left',bbox_to_anchor=(.02,.095),ncol=1,fontsize=FONT,
              borderaxespad=.22,handlelength=2.1,labelspacing=.24)
    assert primary['direction']=='tangent minus unstratified'; v=100*primary['risk_difference']; lo,hi=100*np.array(primary['newcombe95']);
    assert v==100*(2-7)/64
    bx.axvline(0,ls='--',lw=.8,color=GREY); bx.errorbar(v,0,xerr=[[v-lo],[hi-v]],color=SECTIONS['early'][0],fmt='D',ms=4,elinewidth=1.2,capsize=3); bx.text(v,.24,f'{v:.2f}'.replace('-','−'),ha='center',size=FONT)
    bx.set(xlim=(-21,5),ylim=(-.5,.58),yticks=[],xticks=[-20,-10,0,5],xlabel='Miss-risk difference (pp)')
    for name,i in [('early',1),('late',0)]:
        col,m,_=SECTIONS[name]; row=high[name]['w_plus_T']; val=100*row['point']; lo,hi=100*np.array(row['cp95']);
        cx.errorbar(val,i,xerr=[[val-lo],[hi-val]],color=col,fmt=m,mfc='white',ms=4.2,elinewidth=1.2,capsize=3)
    cx.set(xlim=(0,65),ylim=(-.55,1.6),yticks=[1,0],yticklabels=['Early','Late'],xticks=[0,20,40,60],xlabel='Positive-channel share (%)');return fig


def matched_work(paths):
    table=csv_rows(paths['cost_rmse.csv']); work={(r['method'],int(r['matched_n'])):r for r in csv_rows(paths['costs.csv'])};
    fig,ax=panels(['Success probability','Channel fraction','Joint probability'],height=70/25.4,gap=.61,left=.092,bottom=.31)
    styles={'Grid AMS':(RED,'o','-'),'Direct MC':(BLUE,'s','--')}
    for a,quantity in zip(ax,('P','W','J')):
        for code,label in [('AMS','Grid AMS'),('DMC','Direct MC')]:
            rr=sorted((r for r in table if r['quantity']==quantity and r['method']==code),key=lambda r:int(r['matched_n'])); assert len(rr)==3
            x=np.array([float(r['mean_steps']) for r in rr]); col,m,ls=styles[label]
            for r in rr:
                check=work[code,int(r['matched_n'])]; assert float(r['mean_steps'])==float(check['mean_steps']) and int(r['defined'])==(768 if code=='AMS' else 180)
            a.plot(x,[float(r['rmse']) for r in rr],color=col,ls=ls); samples(a,x,rr,'rmse','rmse_lo','rmse_hi',col,m)
        a.set(xscale='log',yscale='log',xlabel='Mean Euler steps'); a.set_xticks([1e4,1e5],['$10^4$','$10^5$']); a.set_xlim(6e3,1.65e5);a.xaxis.set_minor_locator(NullLocator());
    for a,ticks in zip(ax,([.01,.02,.04],[.04,.08,.16,.32],[.008,.016,.032])):
        a.set_yticks(ticks,[f'{v:g}' for v in ticks]); a.yaxis.set_minor_locator(NullLocator())
    for a,label in zip(ax,('success probability','fraction','joint mass')):
        a.set_ylabel(f'RMSE ({label})')
    legend(fig,handles(styles));return fig


