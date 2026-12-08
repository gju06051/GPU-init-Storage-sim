# How a framework port is built

The 31 framework cases (47 variants) are **ports**: small CUDA
reimplementations of one library operation each, written for this
repository. A port reads the same data in the same pattern as the library
operation, through BaM or from GPU memory, and its outputs are checked bit
for bit. This page explains why the cases are ports, what a port is made of,
and walks through case 01.

![Framework ports: the original library runs once on the A100 for reference; a bundle packs the inputs, the arrays that live on storage and the CPU reference; the port's kernels run on the A100 with the GPU emulator and on the simulator; every run is checked against the CPU reference](../docs/figures/framework_port_pipeline.svg)

## Why not the libraries' own kernels

- **BaM is an API, not a memory layer.** BaM serves a read only when the
  kernel asks for it through its accessor, `array_d_t`: the page is looked up
  in BaM's page cache in GPU memory, and on a miss the GPU thread itself
  issues the NVMe read. A load through a plain device pointer never reaches
  BaM.
- **The libraries read through pointers and primitives.** cuDF, cuGraph, cuML,
  cuVS, cuSpatial, DALI, dask-cuda and spark-rapids are open source
  (Apache 2.0), as are Faiss and Polars (MIT). Their device code takes raw
  pointers to GPU memory and does much of its work in Thrust and CUB calls.
  In the pinned sources (`cpp/src` and `cpp/include`), libcudf has about
  176,000 lines of `.cu`/`.cuh`, about 165 kernels of its own and about 1,160
  Thrust and 290 CUB references; cuGraph about 100,000 lines and 2,700 Thrust
  references. Moving one library onto BaM would mean rewriting every storage
  access in it: a fork.
- **Some code is closed.** nvCOMP ships as a binary (its samples are public),
  and parts of cuVS and cuML run in cuBLAS and cuSOLVER.
- **The simulator runs the benchmark binary's PTX.** Library kernels loaded
  from Python are not executed there.

What matters for GPU-initiated storage is which data a kernel reads, in what
order and at what granularity. A port reproduces that pattern in kernels that
BaM can serve and that the simulator can run. BaM's own benchmark programs
(`third_party/bam/benchmarks`) are standalone kernels in the same way.

## The pieces

| Piece | Files |
| --- | --- |
| Original library run | `NN_<case>/native/run.py` (environment in its `README.md`); exports to `data/derived/<case>/` |
| Inputs | Fixtures in `data/generated/` ([inputs](data/README.md)); larger tiers from [`scripts/scaled_inputs.py`](scripts/scaled_inputs.py) |
| Bundle | Builders in [`bam/cases_wave1.py`](bam/cases_wave1.py), `cases_wave2.py`, `cases_wave3.py`; format and checks in [`bam/bundle.py`](bam/bundle.py) |
| CPU reference | [`scripts/bam_reference.py`](scripts/bam_reference.py), `ref_wave2.py`, `ref_wave3.py`: the kernels' arithmetic in their order |
| Kernels | [`bam/bam_workloads.cuh`](bam/bam_workloads.cuh) (01–10), `k_table.cuh`, `k_graph.cuh`, `k_ml.cuh`, `k_media.cuh` (11–31) |
| Host side | [`bam/workloads.cu`](bam/workloads.cu) and `host_*.inc`: one `Workload` per case |
| Builds and runs | [`bam/build.sh`](bam/build.sh) (`ubench` for the A100, `simdev` for the simulator), `bam/run_ubench.py`, `bam/run_gids.py` |

A bundle is a directory: `params.txt` (sizes, the storage arrays' offsets),
`image.bin` (the arrays that live on storage, each at a 64 KiB aligned offset),
`in_<name>.bin` (inputs kept in GPU memory) and `expected.npz` (the CPU
reference's outputs, plus the library's own outputs on the fixtures).

## Worked example: 01 cuVS refine

The operation reranks candidate neighbors: for each query, the exact squared
L2 distance to each of its candidate rows, then the k nearest.

**1. Original library.** [`01_cuvs_refine/native/run.py`](01_cuvs_refine/native/run.py)
calls `cuvs.neighbors.refine` on the A100 and exports its `native_ids` and
`native_distances`.

**2. Bundle.** The builder in `bam/cases_wave1.py` decides what lives where:

```python
b = Bundle("refine")
b.store("vectors", vectors)                              # image.bin: on storage
b.inputs = {"queries": queries, "candidates": cands}     # in_*.bin: GPU memory
b.params.update(n_rows=len(vectors), dim=vectors.shape[1], n_queries=len(queries),
                n_cand=cands.shape[1], k=cfg["k"])
ids, dist = ref.refine(vectors, queries, cands, cfg["k"])  # the CPU reference
b.expected = {"ids": ids, "distances": dist,
              "native_ids": der(case, "native_ids")[:nq], "native_distances": der(case, "native_distances")[:nq]}
```

**3. Kernels.** `bam/bam_workloads.cuh` takes the storage array as a template
argument `A`, `Bam<float>` or `Direct<float>`:

```cpp
template <class A>
__global__ void refine_distances(A vectors, const float* queries, const int64_t* candidates,
                                 uint32_t n_queries, uint32_t n_cand, uint32_t dim, float* dist) {
    // one warp per (query, candidate): the candidate's row, read through vectors[i]
    ...
        const float d = warp_l2(q, vectors, (uint64_t)candidates[w] * dim, dim);
    ...
}
// refine_select: the k smallest per query, from the distances in GPU memory
```

**4. Host side.** `bam/workloads.cu` declares which arrays are storage-backed
and launches the kernels with the mode's accessor:

```cpp
struct Refine : Workload {
    void declare(...) override { s.add<float>(p, b, "vectors", dev); }          // a storage array
    void setup(...) override {
        queries = upload_input<float>(b, "queries", nq * dim);                  // GPU memory
        cands = upload_input<int64_t>(b, "candidates", nq * nc);
    }
    template <bool kBam>
    void pass(Storage& s, const Launch& L) {
        bw::refine_distances<<<...>>>(accessor<kBam, float>(s, "vectors"), queries, cands, nq, nc, dim, dist);
        bw::refine_select<<<...>>>(dist, cands, nq, nc, k, out_d, out_ids);
    }
    void save(Outputs& o) override { o.save_dev("ids", out_ids, nq * k); o.save_dev("distances", out_d, nq * k); }
};
```

`Storage::add` gives each storage array a BaM `range_t` and `array_t` at its
offset in `image.bin`, which the SSD (the GPU emulator, or the simulator's
NVMe device) holds, in `bam` mode; in `direct` mode it copies the same bytes
into device memory.

**5. Checks.** `verify()` in `bam/bundle.py` requires each saved pass's `ids`
and `distances` to equal the CPU reference exactly. On the fixture it also
records how many queries have the same ids as cuVS and the largest distance
difference from cuVS.

## One kernel, two modes

![Framework ports: one kernel source; in bam mode x[i] goes through BaM's array_d_t and page cache, with an NVMe read on a miss; in direct mode x[i] is one global load from an array preloaded in GPU memory](../docs/figures/bam_direct_modes.svg)

- `bam` (`Bam<T>`): the array is on the SSD. Lanes reading the same 4 KiB
  page make one request; the page is looked up in BaM's page cache, and on a
  miss the GPU thread writes an NVMe read into a submission queue, rings the
  doorbell and polls the completion queue.
- `direct` (`Direct<T>`): the host copies the whole array into GPU memory
  before the run; each read is an ordinary global load.

Both modes run the same kernels on the same data, so `bam` time over `direct`
time is what BaM's cache and storage reads add to the computation.

## What a port keeps and what it changes

| Aspect | In the ports |
| --- | --- |
| Kept | The operation's inputs and outputs, and which storage data it reads in what order |
| Changed | Internal algorithms where the library's own is not the subject: 08 kNN scans rows instead of cuVS's GEMM tiles; 09 groupby aggregates with integer atomics instead of libcudf's hash table |
| A stage or a proxy | Best-first search on a CAGRA graph (03), Floyd sampling (06), public LZ4/Snappy codecs instead of nvCOMP (07, 23), Louvain level 0 (17), PCA covariance (19), UMAP's kNN graph (20), a grid index (21), an integer Q1-style query (22) |
| From the library | Trained or fitted values for 25, 26 and 29 |

Each case's `README.md` lists the API, the upstream source files read and the
port's scope under "Porting scope".

## Inputs

- **Fixtures** (at most 3.5 MiB of storage): the library runs on them, and
  they serve the correctness checks, the simulator calibration and the time
  breakdown, with a 64 MiB BaM cache.
- **Larger tiers**: deterministic generators scale 43 variants to 2, 8 and
  32 GiB of storage against a 4 GiB cache
  ([sizes](bam/scaled_tiers_20261014.md)). The libraries do not run at those
  sizes; the references come from the CPU, in the kernels' order of
  operations.

To add a case, follow [Adding a workload](bam/README.md#adding-a-workload).
