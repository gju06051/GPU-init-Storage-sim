"""Render request-time phases in physical units from the completed matched runs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOC=Path(__file__).resolve().parent
PANEL=["prepare","discover","service","poll","dequeue","ordering","mark_valid","release"]
NAMES=["Claim to SQ doorbell","SQ doorbell to fetch","Fetch to CQ post","CQ post to poll return",
       "CQ dequeue","Ordering / auxiliary read","Publish VALID","VALID to last release"]


def plot(arms):
    rows=list(csv.DictReader((DOC/"phase_summary.csv").open()))
    means={(r["arm"],int(r["ssds"]),r["segment"]):float(r["mean_us"])
           for r in rows if r["cohort"]=="all" and r["split"] in ("model","retained")}
    palette=["#132d47","#de773f","#007e7e","#ad5983"]
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharex=True,sharey=True)
    for ax,ssd in zip(axes,(1,4)):
        height=.79/len(arms)
        for i,arm in enumerate(arms):
            y=np.arange(len(PANEL))+(i-(len(arms)-1)/2)*height
            vals=[means[arm,ssd,seg] for seg in PANEL]
            ax.barh(y,vals,height*.92,color=palette[i],label={"gpu2":"GPU 2 emulator","base":"GPU-init-Storage-sim baseline"}.get(arm,arm))
        ax.set_title(f"{ssd} SSD" + ("s" if ssd>1 else ""))
        ax.set_xlabel("Mean elapsed time per fill (µs)")
        ax.set_axisbelow(True);ax.xaxis.grid(True,alpha=.25)
    axes[0].set_yticks(np.arange(len(PANEL)),NAMES)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.suptitle("4× random array  ·  1,024 fills per run  ·  64 cache slots",fontsize=15)
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.59,.94),ncol=len(arms),frameon=False)
    fig.tight_layout(rect=(0,0,1,.87))
    fig.savefig(DOC/"slot_phases.png",dpi=165)
    plt.close(fig)
