"""Verify the AoE deposit against the pinned logs, then join like-for-like reference runs."""
import csv
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

from analyze import DOC, R, ROOT, save_csv

sys.path.insert(0, str(ROOT/"docs/scripts"))
from render_readme_comparison import ARTIFACT_CASES, ARTIFACT_LOG_ROW, artifact_us, rows_by_name

LOG = ROOT/"AccelSim2-GIDS/gids/calibration/artifact_logs/bam_asplosaoe"
REF = DOC.parent/"bam_artifact_references_20260916.json"
EMU = ROOT/"gpu_emulator/docs/data/a100_20261009"
LEGACY = R.parent/"validation_suite108_artifact_m13ns_20261012/array_optane_full_sm108_calibrated"
ZENODO_MD5 = "4daa22208a0d9540e6c79830567f7203"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def references():
    manifest = json.loads(REF.read_text())
    pinned = {r["file"]:r for r in manifest["rows"]}
    archive = R/"artifact/zenodo-v0.2.tar.gz"
    assert hashlib.md5(archive.read_bytes()).hexdigest()==ZENODO_MD5
    hashes=[]
    with tarfile.open(archive) as tar:
        for name,entry in sorted(pinned.items()):
            local=(LOG/name).read_bytes()
            gpu_ordinal = rb"--gpu=(?:0|2)(?=\s)"
            deposit=tar.extractfile("bam_zendo/asplosaoe/"+name).read()
            assert digest(local)==entry["sha256"]
            assert re.sub(gpu_ordinal,b"--gpu=*",local)==re.sub(gpu_ordinal,b"--gpu=*",deposit),name
            downloaded=R/"artifact/github"/name
            if downloaded.exists():
                assert downloaded.read_bytes()==local,name
            hashes.append(dict(file=name,github_revision=manifest["upstream_commit"],
                               github_sha256=digest(local),zenodo_sha256=digest(deposit),
                               equal_bytes=local==deposit,numeric_output_equal=True,
                               difference="" if local==deposit else "command GPU ordinal only"))
    save_csv("artifact_provenance.csv",hashes)
    return pinned


def main():
    refs=references()
    emus=[rows_by_name((EMU/sub/"rows.jsonl").read_text()) for sub in
          ["artifact_upstream_sum_emu20261011","bam_sum_emu20261011"]]
    layers=[]
    for name,bound,filename,selector,metric in ARTIFACT_CASES:
        ref=refs[filename]
        a=artifact_us(ref,selector)
        key=ARTIFACT_LOG_ROW[filename]
        if filename.startswith("nvm_array"):
            s=ref["page_cache_stats"][0]; options=ref["options"]
        else:
            s={};options=ref["options"]
        casedata=dict(case=name,file=filename,physical_us=a,logical_lookups=s.get("accesses"),
                      main_read_ios=s.get("read_ios"),page_bytes=options.get("page_size"),
                      cache_slots=options.get("pages") if s else None,physical_ssds=options.get("n_ctrls"),
                      physical_hit_rate=s.get("hit_rate"),
                      historical_fit=(bound=="SSD latency"))
        for source,rows in zip(["artifact_bam","repo_bam"],emus):
            r=rows[key]
            assert r["runs"]==9 and r["rc"]==0 and r["artifact_log"]==filename and r["lat_model"]=="sum"
            us=r["metrics"][metric];casedata[source+"_emu_us"]=us
            casedata[source+"_vs_physical_pct"]=100*(us/a-1)
        casedata.update(legacy_compat_sim_us=None,legacy_vs_physical_pct=None,legacy_vs_repo_emu_pct=None)
        if key=="artifact_array_1_intel":
            verify=json.loads((LEGACY/"verdict.json").read_text())
            assert verify["status"]=="PASS" and not verify["errors"]
            m=json.loads((LEGACY/"mapping.json").read_text())
            settings=m["mapping"]
            assert m["raw_queue"] is False and m["accessor"]=="seq_read"
            assert settings["n_pages"]==int(options["pages"]) and settings["num_queues_per_controller"]==128
            cfg=settings["resolved_bam_settings"]
            assert all(str(cfg[k])==options[k] for k in ("threads","page_size","queue_depth","n_ctrls"))
            f=next(csv.DictReader((LEGACY/"raw/summary.csv").open()))
            st=verify["results"]["summary"]
            assert st["gids_total_storage_read_completions"]==str(s["read_ios"])
            assert f["tot_sim_cycles"]==st["tot_sim_cycles"] and float(f["accelsim_core_freq_mhz"])==1410
            us=int(f["tot_sim_cycles"])/1410
            casedata.update(legacy_compat_sim_us=us,legacy_vs_physical_pct=100*(us/a-1),
                            legacy_vs_repo_emu_pct=100*(us/casedata["repo_bam_emu_us"]-1))
        layers.append(casedata)
    mixed=refs["nvm_array_bench_two_asymetrical_ssds.log"]
    o,s=mixed["options"],mixed["page_cache_stats"][0]
    extra=dict.fromkeys(layers[0]);extra.update(case="Array, mixed SSDs", file=mixed["file"],
              physical_us=float(mixed["elapsed"][0]["elapsed_us"]),logical_lookups=s["accesses"],
              main_read_ios=s["read_ios"],page_bytes=o["page_size"],cache_slots=o["pages"],
              physical_ssds=o["n_ctrls"],physical_hit_rate=s["hit_rate"])
    layers.append(extra)
    save_csv("artifact_comparison.csv",layers)


if __name__=="__main__":
    main()
