"""Run a probe binary (sm_90 PTX, shared cudart) under a simulator build, in ./sim/<name>/ of the current directory.
The default build and config are the ones the array comparison of 2026-11-24 used (RCA_CONFIG, the lib argument override them).
usage: run_probe_sim.py <name> <cpu> <lib dir|-> <program> [program args...]   (experiment switches: environment)"""
import json, os, subprocess, sys, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
RES = ROOT / "AccelSim2-GIDS/gids/results"
sys.path.insert(0, str(ROOT / "scripts"))
from run_simulator import clean_environment
name, cpu = sys.argv[1], sys.argv[2]
lib = Path(sys.argv[3]) if sys.argv[3] != "-" else RES / "bam_array24x_20261124/sim/recovery/frozen/lib"
prog, args = Path(sys.argv[4]).resolve(), sys.argv[5:]
config = Path(os.environ.get("RCA_CONFIG", RES / "bam_array_issue_20261123/control/normal/current/1/array/profile.config"))
cell = Path.cwd() / "sim" / name
cell.mkdir(parents=True, exist_ok=False)
opts = "-gpgpu_max_cycle 100000000000;-liveness_message_freq 60" + (";" + os.environ["RCA_OPTS"] if os.environ.get("RCA_OPTS") else "")
cmd = ["taskset", "-c", cpu, "nice", "-n", "19", "stdbuf", "-oL", "-eL", "bash", str(ROOT / "AccelSim2-GIDS/gids/ubench/run_sim_probe.sh"),
       str(lib), str(config), str(cell), "-o", opts, "--", str(prog), *args]
env = clean_environment({})
env.update(CUDA_VISIBLE_DEVICES="", CUDA_INSTALL_PATH="/usr/local/cuda-12.3", PATH="/usr/local/cuda-12.3/bin:" + env["PATH"])
for k, v in os.environ.items():
    if k.startswith("GDIO_"): env[k] = v
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
json.dump(dict(cmd=cmd, switches={k: v for k, v in env.items() if k.startswith("GDIO_")}, runtime_sha256=sha(lib / "libcudart.so"),
               program_sha256=sha(prog), config_sha256=sha(config), start=time.time()), open(cell / "start.json", "w"), indent=1)
t = time.time()
with open(cell / "launcher.log", "w") as log:
    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
json.dump(dict(returncode=rc, wall_s=time.time() - t), open(cell / "exit.json", "w"))
print(name, "rc", rc, "wall", round(time.time() - t, 1))
