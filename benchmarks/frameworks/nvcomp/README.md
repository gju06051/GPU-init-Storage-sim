## 8a. nvCOMP — Compressed data

Status: all 2 operations in cases 07·23·31 PASS in native/ubench/GIDS (ports are not nvCOMP kernels). Stages: [native](native/README.md) · [ubench](ubench/README.md) · [gids](gids/README.md)

| Workload | Steps | Use case | Potential GIDS access pattern |
| --- | --- | --- | --- |
| Compression / decompression | Compress/decompress chunks with codecs such as LZ4, Snappy, Zstd, Deflate | GPU decompression of stored data | Compressed-byte reads → GPU decode; verify codec support per version |
| CRC32 | Compute data checksums | Integrity checking | Byte scans; compare against CPU checksums |

Reuse existing BOY2-108 and workload 07. Public samples and the binary SDK are available; public samples do not include complete codec implementation sources. Loads inside external kernels cannot be directly replaced with BaM, so first measure the compressed-chunk staging boundary.

[Official documentation](https://docs.nvidia.com/cuda/nvcomp/). Pinned source: `upstream/nvcomp_samples/`; Source locations: `nvCOMP`. Environment profile: `baseline`.

