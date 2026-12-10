"""Publication-unit plots of transmon validation, frequency tracking and two-port performance."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .performance import attenuation


def col(rows,key):
    """Extract one numerical series without rounding exported values."""
    return np.array([row[key] for row in rows])


def save(fig,path,title):
    """Write an annotated grid with units, leaving room for the title and legends."""
    fig.suptitle(title)
    for ax in fig.axes:
        ax.grid(alpha=.22)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(path,dpi=150)
    plt.close(fig)


def figures(out,spec,summaries,curves,yan):
    """Show all requested observables using exactly the rows exported to CSV."""
    f,axes=plt.subplots(2,3,figsize=(13,7))
    u=col(spec,'uq')
    for key in ('e0_over_h_hz','e1_over_h_hz','e2_over_h_hz'):
        axes[0,0].plot(u,col(spec,key)/1e9,label=key[:2].upper())
    axes[0,0].set(xlabel='Qubit flux / Φ₀',ylabel='Energy / h (GHz)')
    for key,label in [('f01_hz','Diagonalized'),('approx_hz','Quartic')]:
        axes[0,1].plot(u,col(spec,key)/1e9,label=label)
    axes[0,1].set(xlabel='Qubit flux / Φ₀',ylabel='Transition frequency (GHz)')
    for ax,key,scale,name in [(axes[1,0],'alpha_hz',1e6,'Anharmonicity (MHz)'),(axes[1,1],'ej_ec',1,'Josephson / charging energy')]:
        ax.plot(u,col(spec,key)/scale)
        ax.set(xlabel='Qubit flux / Φ₀',ylabel=name)
    for ax,subset,label in [(axes[0,2],[r for r in spec if r['in_candidate_branch']],'Candidate branch'),
                            (axes[1,2],spec,'Extended branch')]:
        ax.plot(col(subset,'f01_hz')/1e9,col(subset,'approx_minus_exact_hz')/1e6,label=label)
        ax.set(xlabel='Numerical qubit frequency (GHz)',ylabel='Quartic − numerical (MHz)')
    save(f,out/'transmon/spectrum.png','Symmetric transmon · EC/h = 250 MHz · numerical 5.5 GHz peak · ng = 0')
    groups={r['case']:[v for v in curves if v['case']==r['case']] for r in summaries}
    f,ax=plt.subplots(2,2,figsize=(12,8))
    selected=['A-original','B-equal','C-r1.02','C-local5','D-b0.004']
    subset=groups['B-equal']
    ax[0,0].plot(col(subset,'uq'),col(subset,'fq_hz')/1e9,color='black',lw=3,label='Qubit')
    for label in selected:
        r=groups[label]
        ax[0,0].plot(col(r,'uq'),col(r,'fn_hz')/1e9,ls='--',label=label)
        target=ax[1,0] if label=='A-original' else ax[0,1]
        target.plot(col(r,'fq_hz')/1e9,col(r,'delta_hz')/1e6,label=label)
        if label!='A-original':
            ax[1,1].plot(col(r,'fq_hz')/1e9,col(r,'abs_error_hz')/1e6,label=label)
    ax[1,1].axhline(10,color='black',ls=':',label='10 MHz budget')
    ax[0,0].set(xlabel='Normalized current Mq I / Φ₀ (zero qubit offset)',ylabel='Frequency (GHz)')
    for a in [ax[0,1],ax[1,0],ax[1,1]]:
        a.set(xlabel='Numerical qubit frequency (GHz)',ylabel='Notch − qubit (MHz)' if a!=ax[1,1] else 'Absolute error (MHz)')
    save(f,out/'tracking/tracking.png','Paired frequencies on one current sweep · case parameters in cases.csv')
    f,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,labels in zip(axes,[[k for k in groups if k.startswith('C-r')]+['B-equal'],
                              [k for k in groups if k.startswith('D-')]+['B-equal'],
                              ['E-r1.02','E-qAsym','E-bothAsym']]):
        for label in labels:
            r=groups[label]
            ax.plot(col(r,'fq_hz')/1e9,col(r,'delta_hz')/1e6,label=label)
        ax.axhspan(-10,10,color='gray',alpha=.14)
        ax.set(xlabel='Qubit frequency (GHz)',ylabel='Notch − qubit (MHz)')
    save(f,out/'tracking/sensitivities.png','Controlled sweeps · mutual ratio, fixed offset and junction imbalance')
    f,axes=plt.subplots(1,3,figsize=(15,5))
    for label in ['A-original','B-equal','C-r1.02','E-equal','E-r1.02','E-local5','F-retuned']:
        r=groups[label]
        x=col(r,'fq_hz')/1e9
        if label!='F-retuned':
            axes[0].plot(x,np.minimum(attenuation(col(r,'actual_power')),90),label=label)
        axes[1].plot(x,col(r,'readout_min_power'),label=label)
        axes[2].plot(x,attenuation(col(r,'imposed_power')),label=label)
    for label in ['Yan modes','Yan lines']:
        r=[v for v in yan if v['model']==label]
        axes[0].plot(col(r,'fq_hz')/1e9,np.minimum(col(r,'actual_db'),90),ls='--',label=label)
    axes[1].axhline(.9,color='black',ls=':',label='Readout screen')
    for ax,y in zip(axes,['Actual rejection (dB, clipped at 90)','Minimum 6.9–7.1 GHz power','Worst imposed ±10 MHz rejection (dB)']):
        ax.set(xlabel='Qubit frequency (GHz)',ylabel=y)
    save(f,out/'performance/response.png','Ideal matched 50 Ω ports · A–D: 1 pF · E/F: 150 fF · F has an exact aligned null')
    f,ax=plt.subplots(figsize=(9,5.5))
    for row in summaries:
        color='tab:green' if row['tracking_pass'] else 'tab:orange'
        ax.scatter(row['readout_min'],row['additional_db'],color=color,marker='x' if row['case']=='F-retuned' else 'o')
    for label in ['A-original','B-equal','E-equal','E-r1.02','F-retuned']:
        r=next(v for v in summaries if v['case']==label)
        shift=6 if label=='B-equal' else -65
        ax.annotate(label,(r['readout_min'],r['additional_db']),xytext=(shift,4),textcoords='offset points',fontsize=8)
    ax.axvline(.9,ls='--',color='black',label='90% power')
    ax.set(xlabel='Worst readout-band power over current',ylabel='Worst rejection with additional ±10 MHz (dB)')
    save(f,out/'performance/tradeoff.png','All trials · green meets 10 MHz tracking · orange misses · × independent reference')
