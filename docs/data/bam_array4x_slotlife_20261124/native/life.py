"""Cross-check physical SQ batches and per-page representative-lane timestamps."""
import csv
from collections import defaultdict
import struct

def read(p):
    with p.open() as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]

def extend(low, near):
    return near + ((low - near + (1 << 31)) % (1 << 32)) - (1 << 31)

def join(p,n,rep):
    assign=struct.unpack('<16384Q',(p/'assignment.bin').read_bytes())
    counts=read(p/'slot_reasons.csv'); times=read(p/'slot_times.csv'); cq=read(p/'slot_cq.csv')
    pubs=read(p/'slot_publish.csv'); ring=read(p/'ring.csv')
    lane={x['tid']:x for x in times}
    assert len(times)==len(lane) and all(x['ref_add'] and x['ref_sub'] for x in times)
    all_groups={(t//32,v//512) for t,v in enumerate(assign)}
    assert {(t//32,assign[t]//512) for t in lane}==all_groups and len(lane)==len(all_groups)
    bypage=defaultdict(list)
    for x in times:bypage[assign[x['tid']]//512].append(x)
    cq_by_tid={x['tid']:x for x in cq}
    assert len(cq)==len(counts)==1024 and set(cq_by_tid)=={x['tid'] for x in counts}
    assert sum(x['attempts'] for x in counts)==read(p/'slot_ticket.csv')[0]['attempts']
    published={}; seqs=defaultdict(list)
    for pub in pubs:
        assert 0<=pub['tid']<16384 and pub['pre_ns']<=pub['post_ns'] and pub['tail_begin']<pub['tail_end']
        seqs[pub['tid']].append(pub['seq'])
        for k in range(pub['tail_begin'],pub['tail_end']):
            key=pub['sq_db'],k
            assert key not in published
            published[key]=pub
    assert all(sorted(v)==list(range(len(v))) for v in seqs.values())
    assert len(ring)==len(published) and {(x['sq_db'],x['ticket']) for x in ring}==set(published)
    primary={x['slba']//8:x for x in ring if x['nlb']==8}
    assert len(primary)==sum(x['nlb']==8 for x in ring)==1024 and set(primary)==set(bypage)
    key=lambda x:(x['dev'],x['qid'],x['cid'],x['slba'])
    aux={key(x):x for x in ring if x['nlb']==1}
    assert len(aux)+1024==len(ring)
    spans=[];slot_groups=defaultdict(list);by_page={}
    for g in counts:
        t=lane[g['tid']];c=cq_by_tid[g['tid']];page=g['address']; rs=bypage[page]
        assert assign[t['tid']]//512==page and page not in by_page
        owner=[x for x in rs if x['slot_enter'] or x['slot_exit'] or x['valid']]
        assert len(owner)==1 and owner[0]['tid']==g['tid']
        assert g['attempts']==1+g['locked']+g['free_cas_failed']+g['assigned_cas_failed']+g['has_ref']+g['has_busy']-g['has_both']+g['lost_busy_claim']+g['ref_after_claim']
        pr=primary[page];pub=published[pr['sq_db'],pr['ticket']]
        fetch=extend(pr['fetch_lo'],t['slot_exit']); post=extend(pr['post_lo'],fetch)
        assert t['ref_add']<=t['slot_enter']<=t['slot_exit']<=fetch<=post<=c['primary_poll_return']<=c['primary_dequeue_return']<=c['enqueue_second_return']<=t['valid']<=t['ref_sub']
        assert t['slot_exit']<=pub['pre_ns'] and pub['pre_ns']<=pub['post_ns'] and pub['pre_ns']<=fetch
        last=max(rs,key=lambda x:x['ref_sub']); row=dict(ssds=n,rep=rep,page=page,slot=g['slot'],owner_tid=g['tid'],
              owner_ref_add=t['ref_add'],slot_enter=t['slot_enter'],slot_exit=t['slot_exit'],pub_pre=pub['pre_ns'],pub_post=pub['post_ns'],
              primary_fetch=fetch,primary_post=post,primary_poll_return=c['primary_poll_return'],primary_dequeue_return=c['primary_dequeue_return'],
              enqueue_second_return=c['enqueue_second_return'],valid=t['valid'],owner_ref_sub=t['ref_sub'],last_ref_sub=last['ref_sub'],
              last_ref_sub_tid=last['tid'],warp_page_groups=len(rs),dev=pr['dev'],qid=pr['qid'],ticket=pr['ticket'],cid=pr['cid'],
              sq_db=pr['sq_db'],publisher_tid=pub['tid'],publisher_seq=pub['seq'],pub_tail_begin=pub['tail_begin'],pub_tail_end=pub['tail_end'],
              slot_attempts=g['attempts'],initial_free=g['free_success'],aux_fetch=None,aux_post=None)
        a=aux.get(key(pr))
        if a:
            af=extend(a['fetch_lo'],post); ap=extend(a['post_lo'],af)
            assert c['primary_dequeue_return']<=af<=ap<=c['enqueue_second_return']
            row.update(aux_fetch=af,aux_post=ap)
        by_page[page]=row;slot_groups[g['slot']].append(row);spans.append(row)
    assert set(slot_groups)==set(range(64)) and sum(x['aux_fetch'] is not None for x in spans)==len(aux)
    for slot,group in slot_groups.items():
        group.sort(key=lambda x:x['slot_exit'])
        for i,x in enumerate(group):
            assert x['initial_free']==(i==0)
            x['generation']=i
            y=group[i+1] if i+1<len(group) else None
            x.update(next_page=y['page'] if y else None,next_slot_exit=y['slot_exit'] if y else None,
                     reuse_from_last_release_ns=y['slot_exit']-x['last_ref_sub'] if y else None)
    return sorted(spans,key=lambda x:x['page'])
