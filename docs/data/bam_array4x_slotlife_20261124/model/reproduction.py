"""Snapshot the isolated candidate sources and functional gate summaries, without raw DSO files."""
import hashlib,io,json,tarfile,gzip
from pathlib import Path
d=Path(__file__).resolve().parent;repo=d.parents[3];r=repo/'AccelSim2-GIDS/gids/results/bam_array4x_slotlife_20261124';m=r/'model'
paths=['build_mmio.py','mmio_api.h','mmio_events.inc','build_release.py','release_api.h','release_events.inc','release_ledger_test.cc',
  'build_lock.py','build_lock_count.py','handoff.py','handoff_batch.py','lock_sim.py','lock/probe.cu','smoke_mmio.py','release_smoke.py','lock_smoke.py',
  'worker_smoke.py','production_build.py','production_test.py','normal_array.py','ledger_check.log']
paths += [str(p.relative_to(m)) for pat in ['*_build/build.json','*_build/change.patch','*smoke/*/*/pass.json'] for p in sorted(m.glob(pat))]
payload=d/'isolated_sources.tar.gz'
with payload.with_suffix('.tmp').open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,filename='') as out,tarfile.open(fileobj=out,mode='w|') as tar:
 for name in paths:
  data=(m/name).read_bytes();info=tarfile.TarInfo(name);info.size=len(data);info.mtime=0;info.mode=0o644
  tar.addfile(info,io.BytesIO(data))
payload.with_suffix('.tmp').replace(payload)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
gates={}
for arm in ('smoke','release_smoke','lock_smoke','worker_smoke'):
 gates[arm]=[json.loads(p.read_text()) for p in sorted((m/arm).glob('*/*/pass.json'))]
(d/'small_gates.json').write_text(json.dumps(dict(archive_sha256=sha(payload),gates=gates,
  unit=(m/'ledger_check.log').read_text().strip(),runtime_sha256={s:sha(m/s/'libcudart.so') for s in ('mmio_build','release_build','lock_build','lock_count_build')}),indent=2)+'\n')
