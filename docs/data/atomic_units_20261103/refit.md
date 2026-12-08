Hit cost (unit-bound cells, A100 launch >= 100 us):

| Hit cost | Mean error of the rate | Median absolute error |
| --- | ---: | ---: |
| 1.25 | +4.2 % | 4.6 % |
| 1.30 | +0.3 % | 4.0 % |
| 1.35 | -3.5 % | 3.3 % |

The 4,096-line target, 32 lanes, refitted costs (simulator / A100 per operation):

| Warps | Reductions | Returning adds | Compare-and-swap |
| ---: | ---: | ---: | ---: |
| 1,024 | 1.062 | 1.336 | 1.224 |
| 4,096 | 0.994 | 1.056 | 1.041 |
| 6,912 | 0.994 | 1.017 | 1.025 |

The README's checks, simulator / A100 time an operation (median of eight cells):

| Check | 2026-10-11 model | 66d8a40 | Refitted |
| --- | ---: | ---: | ---: |
| one word or line | 0.766 | 0.957 | 0.996 |
| 8-32 adjacent lines | 0.376 | 0.918 | 0.953 |

The 40 conditions, median absolute error of the rate an operation (A100 floor 5.12 us):

| Model | Conditions | Median absolute error |
| --- | ---: | ---: |
| base | 40 | 40.7 % |
| load1 | 40 | 20.8 % |
| load1.5 | 40 | 13.7 % |
| whole launches, 2026-10-14: m13 | 40 | 38.0 % |
| whole launches, 2026-10-14: load1 | 40 | 16.5 % |
| whole launches, 2026-10-14: load1.5 | 40 | 12.1 % |
