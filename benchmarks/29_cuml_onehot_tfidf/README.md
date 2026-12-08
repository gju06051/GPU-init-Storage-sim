# cuML OneHotEncoder + TF-IDF

Status: native and emulator fixture checks PASS. Simulator timing evidence is reported separately in the [device-code calibration](../../docs/readme_calibration.md).

- Upstream source: `../upstream/cuml/` (commit recorded in ../sources.lock.json)
- API: `cuml.preprocessing.OneHotEncoder() fit_transform`, `cuml.feature_extraction.text.TfidfVectorizer(norm='l2', smooth_idf=True, sublinear_tf=False) fit_transform`
- Official documentation: https://docs.nvidia.com/cuml/latest/api/generated/cuml.preprocessing.OneHotEncoder/, https://docs.nvidia.com/cuml/latest/api/generated/cuml.feature_extraction.text.TfidfVectorizer/
- Input configuration: [config.json](config.json); one-hot inputs are seeded by `native/run.py` (int64 65,536×3, 7/50/1,000 categories); TF-IDF uses the 4,096 documents exported by 13 (`../data/derived/13_cudf_strings/`)

## Upstream source files

- [python/cuml/cuml/preprocessing/encoders.py](../upstream/cuml/python/cuml/cuml/preprocessing/encoders.py) (`OneHotEncoder.transform`: per-column offsets + COO)
- [python/cuml/cuml/preprocessing/_label.py](../upstream/cuml/python/cuml/cuml/preprocessing/_label.py) (categories per column = sorted unique values)
- [python/cuml/cuml/feature_extraction/_vectorizers.py](../upstream/cuml/python/cuml/cuml/feature_extraction/_vectorizers.py) (`_preprocess`, tokenization, vocabulary, counts)
- [python/cuml/cuml/feature_extraction/_tfidf.py](../upstream/cuml/python/cuml/cuml/feature_extraction/_tfidf.py) (idf, `transform`)
- [python/cuml/cuml/feature_extraction/_tfidf_vectorizer.py](../upstream/cuml/python/cuml/cuml/feature_extraction/_tfidf_vectorizer.py)
- [python/cuml/cuml/common/sparse.py](../upstream/cuml/python/cuml/cuml/common/sparse.py) (`csr_diag_mul`, `csr_row_normalize_l2` kernel)
- [python/cuml/tests/test_one_hot_encoder.py](../upstream/cuml/python/cuml/tests/test_one_hot_encoder.py), [python/cuml/tests/test_text_feature_extraction.py](../upstream/cuml/python/cuml/tests/test_text_feature_extraction.py)
- Tokenization primitives (cuDF): [char_types.cu](../upstream/cudf/cpp/src/strings/char_types/char_types.cu) (`filter_alphanum`), [text/replace.cu](../upstream/cudf/cpp/src/text/replace.cu) (`filter_tokens`), [tokenize_ops.cuh](../upstream/cudf/cpp/src/text/utilities/tokenize_ops.cuh) (delimiters)

## Stages

1. [Native GPU](native/README.md)
2. [BaM API / ubench](ubench/README.md)
3. [Device-code simulator](../bam/README.md)

## Correctness and measurement

One-hot: exactly match a NumPy `searchsorted` reproduction (output column = total categories in preceding columns + index within sorted categories), with exactly 3 entries equal to 1 per row and matching `categories_`.
TF-IDF: a pure-Python byte tokenizer must reproduce the vocabulary and per-document term counts exactly (also compare against cuML CountVectorizer). Compare idf against ln((1+n)/(1+df))+1 (float64); compare values against float64 tf·idf → per-row l2 normalization → float32, with relative error ≤ 1e-6.

Metrics: rows/documents, bytes, vocabulary size, nnz, errors, fit_transform latency.

## Porting scope

The one-hot port scans value columns and binary-searches sorted categories per column to produce output-column indices. The TF-IDF port scans document bytes, tokenizes, looks up sorted vocabulary entries, counts per row, multiplies by idf, and performs l2 normalization. Vocabulary construction (global token sorting/deduplication) and idf computation use exported fit-stage values. The environment is the rapids profile (`.venvs/rapids`).
