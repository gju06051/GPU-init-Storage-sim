# A100 measurement evidence

The public measurement set covers the A100 benchmark, memory-resident, and SSD scaling campaigns. The checkout contains 302 files used by figures, summaries and regression tests. The remaining 4,644 files are compressed in `a100-measurements.tar.gz`. They can be restored offline using the same manifest as the bundled files.

```bash
# Verify the measurement files included in the checkout.
python3 scripts/fetch_artifacts.py --check --bundled

# Restore one campaign, then verify it.
python3 scripts/fetch_artifacts.py --group a100_20261009
python3 scripts/fetch_artifacts.py --check --group a100_20261009

# Restore and verify every campaign.
python3 scripts/fetch_artifacts.py
python3 scripts/fetch_artifacts.py --check
```

`data_manifest.json` records each public file's path, size and SHA-256, plus the size and SHA-256 of the optional archive. Restoration verifies files before writing, preserves existing files with different contents and requires no Git credentials.

The release uses aliases for host names, GPU UUIDs and local filesystem locations. Archived command lines show example paths under `/workspace/`. The measurement values retain their recorded units. File hashes for released copies describe the public bytes. Hashes in measurement records for external binaries, input sets or remote logs document the original runs. One ancillary compiled utility was omitted from the November BaM accuracy snapshot.
