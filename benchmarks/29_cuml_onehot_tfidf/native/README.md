# Native GPU baseline

**2026-10-09, A100 80GB PCIe: all 3 runs PASS** — A100 records [r1](../../../gpu_emulator/docs/data/a100_20261009/native/r1/29_cuml_onehot_tfidf.json) · [r2](../../../gpu_emulator/docs/data/a100_20261009/native/r2/29_cuml_onehot_tfidf.json) · [r3](../../../gpu_emulator/docs/data/a100_20261009/native/r3/29_cuml_onehot_tfidf.json), runner [run.py](run.py)

API: `cuml.preprocessing.OneHotEncoder() fit_transform`, `cuml.feature_extraction.text.TfidfVectorizer(norm='l2', smooth_idf=True, sublinear_tf=False) fit_transform` (RAPIDS 26.08 wheel, `benchmarks/.venvs/rapids`).

- One-hot input: fixed-seed int64 65,536×3. Select 7/50/1,000 sorted unique categories per column from [0, 10^9), then sample values uniformly (all categories appear, 0 rows adjusted)
- One-hot output: `cupyx.scipy.sparse.coo_matrix` float32 (default `sparse_output=True`, int32 indices), 65,536×1,057, nnz 196,608. All output columns match the searchsorted reproduction, with 3 entries equal to 1 per row and matching `categories_` (int64)
- TF-IDF input: 4,096 documents from 13 (163,307 B, ASCII). Check chars/offsets sha256 against 13's export.lock.json (abort on mismatch)
- Token rules (cuML default word analyzer): A-Z → a-z; tokens are maximal runs of `[a-z0-9_]` bytes; other bytes are delimiters; discard tokens shorter than 2 bytes. The Python tokenizer exactly reproduces the 1,657-entry vocabulary and per-document counts (nnz 17,802; CountVectorizer also matches), including an ASCII 1–127 byte probe. The 1,170 tokenless documents produce empty rows
- idf: cuML `idf_` is (1, 1657) float32 (computed in float32 on the GPU). Maximum abs difference from ln((1+n)/(1+df))+1 in float64: 5.1e-07 (rel 7.8e-08). Recomputing in NumPy float32 differs in 1 element
- Values: float32 CSR (ascending column order within each row), maximum rel error 2.7e-07 against the float64 reference (threshold ≤ 1e-6); 2.1e-07 against a reference using cuML idf
- one-hot fit_transform 26 ms, TF-IDF fit_transform 37 ms
- BaM-stage inputs (`data/derived/29_cuml_onehot_tfidf/`): one-hot values/categories/offsets/output columns (int64), document chars/offsets, vocabulary chars/offsets (output-column order = ascending bytes), idf float32, CSR indptr/indices int64, data float32, count int64

Times are medians across 3 A100 runs. Each run reports the median of 20 measurements after 3 warmups (host wall time, including device synchronization). Launch overhead is substantial at fixture scale.

On the A100, [native.sh](../../../gpu_emulator/a100/native.sh) executed this command for each runner inside the container.

```bash
benchmarks/.venvs/rapids/bin/python benchmarks/29_cuml_onehot_tfidf/native/run.py --gpu 0
```
