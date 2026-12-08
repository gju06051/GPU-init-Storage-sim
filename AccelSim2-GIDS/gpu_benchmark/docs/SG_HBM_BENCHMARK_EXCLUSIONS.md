# Native GIDS Benchmark Exclusions

This file records benchmark rows that are currently unsuitable for native GIDS
validation.

Common reasons:

- unsupported PTX instruction path
- resource model failure before useful memory behavior
- no storage-backed allocation
- GIDS path does not activate in bounded smoke

Excluded rows can be revisited after a smaller input, rebuilt binary, or
storage-backed proxy is available.
