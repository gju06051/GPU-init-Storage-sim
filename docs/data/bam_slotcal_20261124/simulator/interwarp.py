"""Count nearest-neighbor allocation gaps at a contended word in matched grids."""
import csv, statistics, struct
from pathlib import Path

dest=Path(__file__).resolve().parent
root=dest.parents[3]
source=root/"AccelSim2-GIDS/gids/results/bam_slotcal_20261124/sim/atomic_shape/returns.bin"
hw=dest.parents[1]/"bam_array_issue_20261123/native/atomic/pairs.csv"
rows=[]
with source.open("rb") as f:
    while h:=f.read(36):
        magic,bits,ctas,nt,mask,naddr,rep,final0,final1=struct.unpack("<9I",h)
        assert magic==0x4744494f and mask==0xffffffff and naddr==1 and rep==0
        n=ctas*nt
        val=struct.unpack("<"+"Q"*n,f.read(n*8))
        sms=struct.unpack("<"+"I"*(n//32),f.read(n//8))
        assert sorted(val)==list(range(n)) and final0==n and final1==0
        gaps=[b-a for i in range(0,n,32) for a,b in zip(val[i:i+31],val[i+1:i+32])]
        assert min(gaps)>0
        inter=sum(any(b-a!=1 for a,b in zip(val[i:i+31],val[i+1:i+32])) for i in range(0,n,32))
        rows.append(dict(source="GPU-init-Storage-sim",width=bits,ctas=ctas,threads=nt,launches=1,
                    warp_groups=n//32,interleaved=inter,neighbor_pairs=len(gaps),
                    p50=statistics.median(gaps),p90=sorted(gaps)[round(.9*(len(gaps)-1))]))
with hw.open() as f:
    for r in csv.DictReader(f):
        if r["mask"]=="0xffffffff" and r["addresses"]=="1" and (int(r["ctas"]),int(r["threads"])) in [(1,256),(16,64),(128,64)]:
            rows.append(dict(source="A100 GPU2",width=r["width"],ctas=r["ctas"],threads=r["threads"],
                launches=r["launches"],warp_groups=r["same_addr_warp_groups"],interleaved=r["interleaved_groups"],
                neighbor_pairs=r["neighbor_pairs"],p50=r["neighbor_ticket_gap_p50"],p90=r["neighbor_ticket_gap_p90"]))
assert len(rows)==12
with (dest/"interwarp.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
