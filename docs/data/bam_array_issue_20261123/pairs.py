"""Compare cache capacity or the second-read protocol within the same warm sweep."""
from intervals import DEST, csvout, read
import statistics

def main():
    raw=read(DEST/'command_intervals.csv')
    sim=read(DEST/'array_comparisons.csv')
    cells={(r['variant'],int(r['ssds']),int(r['rep'])):r for r in raw if r['platform']=='A100' and r['stage']=='measured'}
    result=[]
    for orig,arm,model in [('ring','capacity256','all_slots'),('ring','nosecond','no_second_read'),('ring_postonly','capacity256_postonly','all_slots')]:
        for n in (1,4):
            cand=[r for r in sim if int(r['ssds'])==n]; model_ref=next(float(r['sim_us']) for r in cand if r['model']=='production')
            model_alt=next(r for r in cand if r['model']==model);sim_delta=model_ref-float(model_alt['sim_us'])
            active_ref=next(float(r['sim_us']) for r in cand if r['model']=='active_model')
            active_alt=next((float(r['sim_us']) for r in cand if r['model']=='active_'+model),None)
            active_delta=active_ref-active_alt if active_alt is not None else None
            for a,nn,rep in sorted(cells):
                if a!=orig or nn!=n or (arm,n,rep) not in cells:continue
                ref=cells[a,n,rep];new=cells[arm,n,rep]
                delta=float(ref['kernel_us'])-float(new['kernel_us'])
                result.append(dict(ssds=n,variant=arm,pair=rep,keep_both=ref['kept']=='True' and new['kept']=='True',
                    gpu_reference_us=ref['kernel_us'],gpu_alternative_us=new['kernel_us'],gpu_delta_us=delta,
                    simulated_reference_us=model_ref,simulated_alternative_us=model_alt['sim_us'],simulated_delta_us=sim_delta,
                    excess_delta_us=delta-sim_delta,active_reference_us=active_ref,active_alternative_us=active_alt,
                    active_delta_us=active_delta,excess_vs_active_us=delta-active_delta if active_delta is not None else None,
                    gpu_any_inflight_delta_us=float(ref['any_inflight_us'])-float(new['any_inflight_us']),
                    gpu_zero_inflight_delta_us=float(ref['zero_inflight_us'])-float(new['zero_inflight_us'])))
    if result:csvout(DEST/'paired_interventions.csv',result)
if __name__=='__main__':main()
