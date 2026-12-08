"""BaM's own benchmark programs against the emulated SSD (run_bam_suite.py).

    inputs  generated and public inputs, located or created atomically
    rows    the simulator suite's rows and the BaM artifact commands; row_env
    plan    BaM argument parsing, SSD image, GPU/host memory estimate, feasibility
    output  parsing BaM's output into per-run lists; error lines; required metrics
    verify  result checks and the verdict (VERIFIED, RAN, FAIL)
"""
