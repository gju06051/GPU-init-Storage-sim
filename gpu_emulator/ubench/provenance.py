"""Provenance: the environment record of a run and the revision the binaries
should carry.

capture() gathers one schema for every runner (written as
environment_<run_id>.json at the start of the run, with the nvidia-smi -q text
next to it). source_rev() computes what the Makefile stamps into the binaries
as GPU_UBENCH_GIT_REV, so records built from other sources can be flagged.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
from pathlib import Path

from . import BUILD, ROOT
from . import gpu as gpumod

# Paths (relative to gpu_emulator) whose state the binaries are built from; the
# Makefile uses the same list for GPU_UBENCH_GIT_REV.
SOURCE_PATHS = ("src", "include", "bam_emu", "Makefile", "../third_party/bam/include", "../third_party/bam/benchmarks",
                "../AccelSim2-GIDS/gids/bam_compat/patches")
ENV_PREFIXES = ("GPU_UBENCH_", "CUDA_")
SCHEMA = 2  # 1: the per-script environment.json files before run ids


def _out(cmd, cwd=ROOT, timeout=30):
    """stdout (bytes) of CMD, None when it cannot run, fails or hangs."""
    from .runio import run_cmd  # runio imports this module
    r = run_cmd(cmd, cwd=cwd, timeout=timeout, grace=2, text=False)
    return r["stdout"] if r["rc"] == 0 and not r["timed_out"] else None


def git(*args, cwd=ROOT):
    out = _out(["git", *args], cwd=cwd)
    return out.decode("utf-8", "replace").strip() if out is not None else None


def _content_sha256(path):
    """sha256 of PATH's bytes, None if it cannot be read (sha256sum then prints
    no line either)."""
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                hasher.update(block)
    except OSError:
        return None
    return hasher.hexdigest()


def untracked_sources(root=ROOT):
    """[(path, sha256)] of the untracked, not ignored files under PATHS, sorted
    by path bytes (`git ls-files -o --exclude-standard`; paths relative to ROOT)."""
    out = _out(["git", "ls-files", "-o", "--exclude-standard", "-z", "--", *SOURCE_PATHS], cwd=root) or b""
    names = sorted(name for name in out.split(b"\0") if name)
    return [(name, _content_sha256(os.path.join(os.fsencode(root), name))) for name in names]


def archive_source_rev(root=ROOT):
    """Content identity for a source archive without Git metadata."""
    digest = hashlib.sha256()
    for source in SOURCE_PATHS:
        base = Path(root) / source
        candidates = [base] if base.is_file() else sorted(base.rglob("*"))
        for path in candidates:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            name = os.path.relpath(path, root)
            digest.update(name.encode() + b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return "archive-" + digest.hexdigest()[:16]


def source_rev(root=ROOT):
    """`git log -1 --format=%h --abbrev=12 -- PATHS`, plus -dirty-<first 8 hex
    of sha256(git diff HEAD -- PATHS; git status --porcelain -- PATHS;
    sha256sum of each untracked file)> when PATHS have changes (git status lists
    something). The untracked contents make an edit to an already-untracked
    source change the revision; the Makefile calls this same function."""
    paths = ["--", *SOURCE_PATHS]
    rev = git("log", "-1", "--format=%h", "--abbrev=12", *paths, cwd=root)
    if not rev:
        return archive_source_rev(root)
    status = _out(["git", "status", "--porcelain", *paths], cwd=root)
    if status:
        diff = _out(["git", "diff", "HEAD", *paths], cwd=root) or b""
        untracked = b"".join(digest.encode() + b"  " + name + b"\n"
                             for name, digest in untracked_sources(root) if digest)
        rev += "-dirty-" + hashlib.sha256(diff + status + untracked).hexdigest()[:8]
    return rev


def git_state(root=ROOT):
    """HEAD, branch, dirtiness, source_rev, and the content hashes behind a dirty
    source_rev: modified tracked files and untracked files under PATHS."""
    modified = git("diff", "--name-only", "HEAD", "--", *SOURCE_PATHS, cwd=root)  # top-level relative
    top = git("rev-parse", "--show-toplevel", cwd=root) or root
    return {"head": git("rev-parse", "HEAD", cwd=root), "branch": git("rev-parse", "--abbrev-ref", "HEAD", cwd=root),
            "dirty": bool(git("status", "--porcelain", "--", ".", cwd=root)), "source_rev": source_rev(root),
            "modified_sources": [{"path": name, "sha256": _content_sha256(os.path.join(top, name))}
                                 for name in (modified.splitlines() if modified else [])],
            "untracked_sources": [{"path": os.fsdecode(name), "sha256": digest}
                                  for name, digest in untracked_sources(root)]}


def ub_env(env=None):
    """The GPU_UBENCH_* and CUDA_* variables of ENV (default: this process)."""
    env = os.environ if env is None else env
    return {k: env[k] for k in sorted(env) if k.startswith(ENV_PREFIXES)}


_HASHES = {}


def sha256_file(path, limit=1 << 30):
    """sha256 of a file, None if missing or larger than LIMIT bytes (cached
    per path, size and mtime)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if limit is not None and st.st_size > limit:
        return None
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def file_info(path, limit=1 << 30):
    """{bytes, sha256} of an input file (sha256 None above LIMIT)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return {"missing": True}
    return {"bytes": size, "sha256": sha256_file(path, limit)}


def binary_hashes(paths):
    return {os.path.relpath(p, ROOT): sha256_file(p, None) for p in paths}


def binary_builds(paths):
    """Configuration saved at each binary's last successful build, if available.

Read sidecars, not the build directory's current settings: a partial make
can leave other binaries built with an earlier configuration.
"""
    out = {}
    for path in paths:
        try:
            with open(str(path) + ".build.json", encoding="utf-8") as f:
                out[os.path.relpath(path, ROOT)] = json.load(f)
        except (OSError, ValueError):
            out[os.path.relpath(path, ROOT)] = None
    return out


def staged_bam(build=BUILD):
    """build/bam_include/BAM_SHA256 and BAM_PATCHES_SHA256 (the staged BaM headers and patches)."""
    out = {}
    for name in ("BAM_SHA256", "BAM_PATCHES_SHA256"):
        p = os.path.join(build, "bam_include", name)
        out[name] = open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else None
    return out


def nvcc_version():
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    out = _out([nvcc, "--version"]) if nvcc else None
    lines = out.decode("utf-8", "replace").strip().splitlines() if out else []
    return {"path": nvcc, "version": " ".join(lines[-2:]) if lines else None}


def capture(gpu, *, run_id, script, argv, options, binaries=(), inherit=False, build=BUILD, extra=None):
    """(environment record, nvidia-smi -q text) at the start of a run."""
    warnings = []
    inherited = ub_env()
    ub = {k: v for k, v in inherited.items() if k.startswith("GPU_UBENCH_")}
    if ub:
        warnings.append(("passed to every program (--inherit-env): " if inherit else
                         "dropped from the programs' environment (--inherit-env keeps them): ")
                        + ", ".join(f"{k}={v}" for k, v in ub.items()))
    try:
        smi_q = gpumod.smi(["-q", "-d", "CLOCK,PERFORMANCE,ECC,COMPUTE", "-i", gpu.bus_id])
    except gpumod.GpuError as e:
        smi_q = f"unavailable: {e}"
    try:
        topo = gpumod.smi(["topo", "-m"])
    except gpumod.GpuError as e:
        topo = f"unavailable: {e}"
    m = re.search(r"CUDA Version\s*:\s*(\S+)", smi_q)
    mig = gpumod.mig_mode(gpu)
    if mig.lower().startswith("enabled"):
        warnings.append(f"MIG mode is {mig}: the programs expect whole GPUs")
    missing = [os.path.relpath(p, ROOT) for p in binaries if not os.path.exists(p)]
    if missing:
        warnings.append("missing binaries: " + ", ".join(missing))
    info = {
        "schema": SCHEMA, "run_id": run_id, "start": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(), "script": script, "argv": list(argv), "options": options,
        "gpu": gpu.asdict(), "gpu_state": gpumod.state(gpu), "mig_mode": mig,
        "driver_version": gpu.driver_version, "cuda_driver_version": m.group(1) if m else None,
        "nvcc": nvcc_version(), "nvidia_smi_q": f"nvidia_smi_{run_id}.txt", "nvidia_smi_topo": topo,
        "git": git_state(), "binaries": binary_hashes(binaries), "build": os.path.relpath(build, ROOT),
        "binary_builds": binary_builds(binaries),
        "bam_stage": staged_bam(build),
        "inherited_env": inherited, "inherit_env": inherit, "warnings": warnings,
    }
    info.update(extra or {})
    return info, smi_q
