"""Run directories, commands and JSONL files, and the session every runner uses.

A run writes to results/<stamp>_<label> (or --out; a non-empty directory
only with --append; a dry run creates nothing):
  environment_<run_id>.json  written at the start (provenance.capture), updated at the end
  nvidia_smi_<run_id>.txt    nvidia-smi -q -d CLOCK,PERFORMANCE,ECC,COMPUTE
  manifest.jsonl             one line per command: rc, timeout, wall time, stderr tail,
                             records produced, GPU state before and after
  commands.txt               the commands with their environment changes
Every record a run produces gets run_id, rep, cmd_id, gpu_state, env and
warnings (Session.augment).
"""
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
import time

from . import BUILD, RESULTS
from . import checks
from . import gpu as gpumod
from . import provenance

BUSY_WAIT_S, BUSY_POLL_S = 120, 5


def warn(msg):
    print(f"WARNING {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ JSONL files

def load_jsonl(path, warn=warn):
    """Records of a JSONL file; a partial or corrupt line is skipped with a warning."""
    recs = []
    if not os.path.exists(path):
        return recs
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                rec = None
            if isinstance(rec, dict):
                recs.append(rec)
            elif warn:
                warn(f"{path}:{i}: skipped a partial or corrupt line")
    return recs


def append_jsonl(path, recs):
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _atomic_write(path, text):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def write_jsonl(path, recs):
    """Rewrite PATH atomically (temporary file + rename)."""
    _atomic_write(path, "".join(json.dumps(r) + "\n" for r in recs))


def write_json(path, obj):
    _atomic_write(path, json.dumps(obj, indent=2) + "\n")


def program_records(stdout):
    """The JSON records a gpu_emulator program printed (and benchmarks' bam_workloads, as BW_RECORD lines)."""
    recs = []
    for line in stdout.splitlines():
        if line.startswith("BW_RECORD "):
            line = line[len("BW_RECORD "):]
        if line.startswith('{"bench"'):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    return recs


# --------------------------------------------------------------------- commands

def _dec(b):
    return (b or b"").decode("utf-8", "replace")


def _kill_group(p, grace):
    """SIGTERM to the process group of P, SIGKILL to what is left after GRACE s."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.monotonic() + grace
    while time.monotonic() < end:
        p.poll()  # reap the leader, so that only live members keep the group
        try:
            os.killpg(p.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_cmd(cmd, env=None, timeout=None, cwd=None, grace=5.0, text=True):
    """Run CMD in its own session. On timeout (or an exception such as
    Ctrl-C) the whole process group is killed: a profiler's target and its
    persistent emulator kernel must not keep holding the GPU.
    -> {rc, timed_out, wall_s, stdout, stderr}; the output decoded as UTF-8
    with replacement, or bytes with text=False."""
    t0 = time.monotonic()
    dec = _dec if text else (lambda b: b or b"")
    try:
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
    except OSError as e:
        return {"rc": 127, "timed_out": False, "wall_s": 0.0, "stdout": dec(b""),
                "stderr": dec(f"cannot run {cmd[0]}: {e}".encode())}
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(p, grace)
        try:
            out, err = p.communicate(timeout=grace)
        except subprocess.TimeoutExpired as e:  # a descendant outside the group holds the pipes
            out, err = e.stdout, e.stderr
            p.kill()
            p.wait()
    except BaseException:
        _kill_group(p, grace)
        raise
    return {"rc": p.returncode, "timed_out": timed_out, "wall_s": round(time.monotonic() - t0, 3),
            "stdout": dec(out), "stderr": dec(err)}


def env_delta(env, base=None):
    """Variables of ENV that differ from BASE (default: this process); removed ones map to None."""
    base = os.environ if base is None else base
    d = {k: v for k, v in env.items() if base.get(k) != v}
    d.update({k: None for k in base if k not in env})
    return dict(sorted(d.items()))


def shell_line(cmd, delta=None):
    delta = delta or {}
    unset = [f"-u {k}" for k, v in delta.items() if v is None]
    sets = [f"{k}={shlex.quote(v)}" for k, v in delta.items() if v is not None]
    return " ".join((["env"] + unset if unset else []) + sets + [shlex.quote(c) for c in cmd])


# ------------------------------------------------------------ run directories

def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


class RunDir:
    """results/<stamp>_<label> or OUT. An existing non-empty directory is
    refused unless APPEND; a dry run creates nothing."""

    def __init__(self, out=None, label="run", append=False, dry_run=False):
        now = stamp()
        self.run_id = f"{now}_{os.urandom(2).hex()}"
        self.start = time.time()
        self.dry_run = dry_run
        if out:
            self.path = os.path.abspath(out)
        else:
            self.path = os.path.join(RESULTS, f"{now}_{label}")
            if os.path.exists(self.path):  # another run started this second
                self.path += "_" + self.run_id[-4:]
        if os.path.isdir(self.path) and os.listdir(self.path) and not append:
            raise SystemExit(f"{self.path} exists and is not empty: use --append to add to it, or another --out")
        if os.path.exists(self.path) and not os.path.isdir(self.path):
            raise SystemExit(f"{self.path} is not a directory")
        if not dry_run:
            os.makedirs(self.path, exist_ok=True)
        self.n_cmds = 0

    def file(self, name):
        return os.path.join(self.path, name)

    def next_cmd_id(self):
        self.n_cmds += 1
        return f"{self.n_cmds:04d}"

    def command(self, line):
        if not self.dry_run:
            with open(self.file("commands.txt"), "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def manifest(self, entry):
        if not self.dry_run:
            append_jsonl(self.file("manifest.jsonl"), [dict(run_id=self.run_id, **entry)])


# --------------------------------------------------------------------- session

def add_common_args(ap, *, label, timeout, emu_sms=None, emu_help="emulator SMs"):
    """The flags every runner shares."""
    ap.add_argument("--gpu", help="GPU: nvidia-smi index (PCI order), PCI bus id or UUID (default 0, or a single "
                                  "GPU named by CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--out", help=f"run directory (default results/<stamp>_{label})")
    ap.add_argument("--append", action="store_true", help="add to an existing non-empty --out")
    ap.add_argument("--label", help=f"suffix of the default run directory (default {label})")
    ap.add_argument("--dry-run", action="store_true", help="print the commands; create and run nothing")
    ap.add_argument("--timeout", type=float, default=timeout, help=f"seconds per command (default {timeout:g})")
    ap.add_argument("--force", action="store_true",
                    help="run despite failed pre-checks (busy GPU, env_probe); records get 'forced'")
    ap.add_argument("--repeat", type=int, default=1, help="run everything N times; records get rep 0..N-1")
    ap.add_argument("--emu-sms", type=int, default=emu_sms, help=emu_help)
    ap.add_argument("--lock-clocks", type=int, metavar="MHZ",
                    help="lock the GPU clock (nvidia-smi -lgc, needs root); success or error is recorded")
    ap.add_argument("--require-lock", action="store_true", help="stop when --lock-clocks fails")
    ap.add_argument("--inherit-env", action="store_true",
                    help="pass GPU_UBENCH_* variables of this shell to the programs (default: drop them)")


def _options(args):
    return {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool, list, type(None)))}


class Session:
    """One invocation of a runner: the GPU, the run directory, the
    environment record, clock locking, and the commands with their manifest."""

    def __init__(self, args, *, script, label, binaries=(), build=None, extra=None):
        self.args = args
        self.dry_run = bool(getattr(args, "dry_run", False))
        self.inherit = bool(getattr(args, "inherit_env", False))
        self.force = bool(getattr(args, "force", False))
        spec = getattr(args, "gpu", None)
        try:
            if spec is None:
                spec = default_gpu_spec(os.environ)
            self.gpu = gpumod.resolve_gpu(spec)
        except gpumod.GpuError as e:
            if not self.dry_run:
                raise SystemExit(f"error: {e}")
            self.gpu = gpumod.placeholder(spec)
            warn(f"dry run without a resolved GPU: {e}")
        self.rd = RunDir(getattr(args, "out", None), getattr(args, "label", None) or label,
                         getattr(args, "append", False), self.dry_run)
        self.run_id = self.rd.run_id
        self.source_rev = provenance.source_rev()
        self.forced, self.commands, self.failures = [], 0, 0
        self.info, self.lock, self.pending = None, None, None
        self.env_path = self.rd.file(f"environment_{self.run_id}.json")
        if not self.dry_run:
            self.info, smi_q = provenance.capture(self.gpu, run_id=self.run_id, script=script, argv=sys.argv,
                                                  options=_options(args), binaries=binaries, inherit=self.inherit,
                                                  build=build or BUILD, extra=extra)
            with open(self.rd.file(self.info["nvidia_smi_q"]), "w", encoding="utf-8") as f:
                f.write(smi_q)
            write_json(self.env_path, self.info)
            for w in self.info["warnings"]:
                warn(w)
            if getattr(args, "lock_clocks", None):
                self.lock = gpumod.lock_clocks(self.gpu, args.lock_clocks)
                self.info["clock_lock"] = self.lock
                write_json(self.env_path, self.info)
                if not self.lock["ok"]:
                    warn(f"--lock-clocks {args.lock_clocks} failed: {self.lock['error']}")
                    if getattr(args, "require_lock", False):
                        self.finish()
                        raise SystemExit("stopping: --require-lock")
        else:
            ub = [k for k in os.environ if k.startswith("GPU_UBENCH_")]
            if ub and not self.inherit:
                warn("inherited " + ", ".join(sorted(ub)) + " would be dropped (--inherit-env keeps them)")
        print(f"results -> {self.rd.path}" + ("  (dry run: nothing is created or run)" if self.dry_run else "")
              + f"\nGPU {self.gpu.index}: {self.gpu.name} {self.gpu.bus_id} {self.gpu.uuid}", flush=True)

    @property
    def ctx(self):
        return {"source_rev": self.source_rev, "bus_id": self.gpu.bus_id if self.gpu.resolved else None}

    def child_env(self, extra=None):
        return gpumod.child_env(self.gpu, extra, inherit=self.inherit)

    def _ensure_free(self, entry):
        """None when the GPU is free; the reason when --force overrides a busy GPU.
        Waits up to BUSY_WAIT_S for it to become free, then stops the run."""
        deadline = time.monotonic() + BUSY_WAIT_S
        while True:
            try:
                why = gpumod.busy(self.gpu)
            except gpumod.GpuError as e:
                why = [f"cannot check: {e}"]
            if not why:
                return None
            msg = "GPU busy: " + "; ".join(why)
            if self.force:
                warn(f"{msg} (--force)")
                return msg
            if time.monotonic() > deadline:
                self.rd.manifest(dict(entry, ok=False, aborted=msg))
                self.failures += 1
                raise SystemExit(f"{msg}: stopping (--force runs anyway)")
            print(f"  {msg}; waiting", flush=True)
            time.sleep(BUSY_POLL_S)

    def run(self, name, cmd, *, env=None, timeout=None, cwd=None):
        """Run one command (None in a dry run): busy check, GPU state before
        and after, process-group timeout. Call done() with the outcome."""
        cmd = [str(c) for c in cmd]
        cmd_id = self.rd.next_cmd_id()
        child = self.child_env(env)
        delta = env_delta(child)
        line = shell_line(cmd, delta)
        self.rd.command(line)
        print("+", line, flush=True)
        if self.dry_run:
            return None
        forced = self._ensure_free({"cmd_id": cmd_id, "name": name, "cmd": cmd, "env": delta})
        before = gpumod.state(self.gpu)
        r = run_cmd(cmd, env=child, timeout=timeout, cwd=cwd)
        after = gpumod.state(self.gpu)
        r.update(cmd_id=cmd_id, name=name, cmd=cmd, env_delta=delta, env=provenance.ub_env(child),
                 gpu_state={"before": before, "after": after}, forced=[forced] if forced else [])
        self.pending = r
        return r

    def done(self, r, *, ok, n_records=None, note=None):
        """The manifest line of a command run by run()."""
        self.pending = None
        self.commands += 1
        self.failures += 0 if ok else 1
        self.rd.manifest({"cmd_id": r["cmd_id"], "name": r["name"], "cmd": r["cmd"], "env": r["env_delta"],
                          "rc": r["rc"], "timed_out": r["timed_out"], "wall_s": r["wall_s"],
                          "stderr_tail": r["stderr"][-2000:], "n_records": n_records, "ok": ok, "note": note,
                          "gpu_state_before": r["gpu_state"]["before"], "gpu_state_after": r["gpu_state"]["after"]})

    def augment(self, rec, r, rep):
        """run_id, rep, cmd_id, gpu_state, env and warnings on a record of command R."""
        rec.update(run_id=self.run_id, rep=rep, cmd_id=r["cmd_id"], gpu_state=r["gpu_state"])
        rec.setdefault("env", r["env"])
        forced = self.forced + r.get("forced", [])
        if forced:
            rec["forced"] = forced
        ws = checks.warnings(rec, self.ctx)
        if ws:
            rec["warnings"] = ws
        return rec

    def finish(self):
        """Reset locked clocks, close the environment record; the exit code."""
        if self.pending:  # the runner failed while processing the command's output
            self.done(self.pending, ok=False, note="the runner failed while processing the output")
        if self.lock and self.lock.get("ok"):
            self.info["clock_reset"] = gpumod.reset_clocks(self.gpu)
        if self.info is not None:
            self.info.update(end=datetime.datetime.now().isoformat(timespec="seconds"), commands=self.commands,
                             failures=self.failures, forced=self.forced)
            write_json(self.env_path, self.info)
        if not self.dry_run:
            print(f"{self.commands} commands, {self.failures} failed -> {self.rd.path}", flush=True)
        return 1 if self.failures else 0


def default_gpu_spec(environ):
    """--gpu when not given: a single GPU named by CUDA_VISIBLE_DEVICES, else 0."""
    cvd = environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not cvd:
        return "0"
    if "," in cvd:
        raise gpumod.GpuError(f"CUDA_VISIBLE_DEVICES={cvd} names several GPUs: choose one with --gpu")
    if cvd.isdigit() and environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise gpumod.GpuError(f"CUDA_VISIBLE_DEVICES={cvd} is an index in CUDA's fastest-first order, not "
                              "nvidia-smi's: name the GPU with --gpu (index, bus id or UUID)")
    return cvd
