"""Plot independent GPU and simulator measurements. Times in microseconds."""
from pathlib import Path
import csv
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d=Path(__file__).resolve().parent
def rows(name):
    with (d/name).open() as f:return list(csv.DictReader(f))
def panel(ax,title,ylabel):
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=10)
    ax.set_ylabel(ylabel);ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ctrl=rows('array_comparisons.csv'); commands=rows('command_intervals.csv')
pal={'A100':'#253d60','Previous':'#d7a16f','Calibrated':'#437f77'}
fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
ax=axes[0]
for j,n in enumerate([1,4]):
    for i,mode in enumerate(['production','all_slots']):
        row=next(r for r in ctrl if int(r['ssds'])==n and r['model']==mode)
        x=i+3*j
        reference='ring_postonly' if mode=='production' else 'capacity256_postonly'
        measures=[float(r['kernel_us']) for r in commands if int(r['ssds'])==n and r['variant']==reference and r['stage']=='measured' and r['kept']=='True']
        current_mode='active_model' if mode=='production' else 'active_all_slots'
        current=next((r for r in ctrl if int(r['ssds'])==n and r['model']==current_mode),{})
        for label,off,val in [('A100',-.23,statistics.median(measures)),('Previous',0,row['sim_us']),('Calibrated',.23,current.get('sim_us'))]:
            if val:ax.bar(x+off,float(val),.22,color=pal[label],label=label if x==0 else '')
        for value in measures:
            ax.plot(x-.23,value,'.',ms=4,color='white',markeredgecolor='#263447',markeredgewidth=.5)
ax.set_xticks([0,1,3,4],['64','256','64','256']);ax.set_xlabel('Cache slots\n1 SSD                         4 SSD')
panel(ax,'A   Array kernel duration','µs, median');ax.legend(frameon=False,fontsize=8)
ax=axes[1]; xlabels=[]
for j,n in enumerate([1,4]):
    for i,who in enumerate(['A100','GPU-init-Storage-sim']):
        var='ring_postonly' if who=='A100' else 'active_model'
        rr=[r for r in commands if int(r['ssds'])==n and r['variant']==var and r['kept']=='True']
        if not rr:continue
        bottom=0
        for key,color,name in [('any_inflight_us','#497e86','≥1 in flight'),('zero_inflight_us','#deb879','None in flight')]:
            v=statistics.mean(float(r[key]) for r in rr)
            ax.bar(j*2.8+i,v,width=.7,bottom=bottom,color=color,label=name if i+j==0 else '')
            bottom+=v
ax.set_xticks([0,1,2.8,3.8],['A100','Cal.','A100','Cal.']);ax.set_xlabel('1 SSD                         4 SSD')
panel(ax,'B   Array command window','µs, mean of retained runs');ax.legend(frameon=False,fontsize=8)
ax=axes[2];seq=rows('normal_summary.csv')
for i,app in enumerate(['reduction','scan']):
    row=next((r for r in seq if r['workload']==app and r['ssds']=='4' and r['model']=='current'),None)
    if not row:continue
    for name,pos,key in [('A100',-.24,'historical_hw_us'),('Previous',0,'previous_us'),('Calibrated',.24,'current_us')]:
        ax.bar(i+pos,float(row[key]),.22,color=pal[name],label=name if i==0 else '')
ax.set_xticks([0,1],['Reduction','Scan']);panel(ax,'C   Four-SSD copy workloads','Application kernel µs');ax.legend(frameon=False,fontsize=8)
fig.savefig(d/'calibration.png',dpi=165);plt.close(fig)
