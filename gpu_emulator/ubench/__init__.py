"""Shared tooling of the gpu_emulator runners (scripts/, profiling/).

    gpu         GPU selection and state (nvidia-smi)
    provenance  the environment record of a run, source revision, hashes
    build       change detection for Make settings and per-binary snapshots
    runio       run directories, commands (process groups), JSONL, sessions
    records     record accessors, configuration keys, derived metrics
    checks      the README's "checks before trusting a number", per record
    report      tables as text, Markdown or CSV
    bam         BaM's own benchmark programs: inputs, rows, plans, output, verdicts

The scripts put this directory (gpu_emulator) on sys.path once and import from
here; only the Python standard library is used.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gpu_emulator
REPO = os.path.dirname(ROOT)
BUILD = os.path.join(ROOT, "build")
RESULTS = os.path.join(ROOT, "results")
