"""Predict CQ times given observed fetches, keeping the Optane envelope and fixed posting delay."""
from collections import defaultdict
import json
import statistics
from intervals import DEST, RUN, OLD, hardware, model, csvout, read

def replay(cmds, reverse_ties=False):
    # Quantities in integer picoseconds. A command consumes the larger rate budget.
    order=sorted(cmds,key=lambda c:(c[-2],c[0],-c[1] if reverse_ties else c[1],c[2]))
    vclock=defaultdict(int);fifo=defaultdict(int);errors=[];latest=0
    for dev,q,seq,lba,nlb,fetched,posted in order:
        f=round(fetched*1000); post=round(posted*1000)
        vclock[dev]=max(vclock[dev],f)+max(196078,163*512*nlb)
        predicted=max(f+11_000_000,vclock[dev])+1_700_000
        predicted=max(predicted,fifo[dev,q])
        fifo[dev,q]=predicted
        latest=max(latest,predicted)
        errors.append((predicted-post)/1_000_000)
    start=min(c[-2] for c in cmds)/1000
    return latest/1_000_000-start,statistics.mean(abs(x) for x in errors),max(abs(x) for x in errors)

def main():
    rows=[]; native=read(DEST/'command_intervals.csv')
    for row in native:
        plat,arm,n,rep=row['platform'],row['variant'],int(row['ssds']),int(row['rep'])
        if plat=='A100':
            if row['stage']!='measured' or arm not in ['ring','ring_postonly','capacity256','capacity256_postonly']:continue
            p=RUN/f'hw/runs/{arm}/{n}/array/{rep:02d}'
            settings=[json.loads(ln)['emu'] for ln in (p/'emulator.jsonl').read_text().splitlines() if ln]
            for z in settings:
                assert (z['latency_ns'],z['ps_per_cmd'],z['ps_per_byte'],z['lat_model'],z['lba_bytes'])==(11000,196078,163,'max',512)
            cmd=list(hardware(p/'ring.csv'))
        else:
            if arm=='production':p=OLD/f'model/array_trace_emu_resident_only/{n}/nvme.tsv'
            elif arm=='active_model':p=RUN/f'sim/active_model/{n}/nvme.tsv'
            else:continue
            cmd=list(model(p))
        span,mae,mx=replay(cmd);alt,alt_mae,_=replay(cmd,True);obs=float(row['span_us'])
        rows.append(dict(platform=plat,variant=arm,ssds=n,rep=rep,retained=row['kept'],n_commands=len(cmd),
                         observed_fetch_to_last_post_us=obs,predicted_with_observed_fetches_us=span,predicted_minus_observed_us=span-obs,
                         command_post_MAE_us=mae,max_abs_command_error_us=mx,reverse_ties_span_us=alt,reverse_ties_MAE_us=alt_mae))
    csvout(DEST/'observed_fetch_replay.csv',rows)
if __name__=='__main__':main()
