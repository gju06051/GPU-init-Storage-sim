# Optional upstream benchmark collections

The BaM suite and framework ports used by GPU-init-Storage-sim have their own documented
builds. This upstream GPU-app harness is optional. Dangling links to absent
suite checkouts were removed from the distribution; no suite source was deleted.

Use the suite-specific fetch/build scripts under `gpu_benchmark/scripts` when
working with those upstream collections, and supply their inputs separately.
This harness is not part of the default bootstrap or release smoke test.
