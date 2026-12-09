# M1 synthetic benchmark report

These are modeled cache-service costs for independent synthetic units, not GPU measurements or LLM latency.

- Split: `heldout`; suite: `all`; smoke: `False`.
- Runs: 5700 / 5700; failed/unreleased-pin runs: 0.
- Protocol SHA-256: `86a16c8859cef397233d296fc654bd494414d467b032998b37dd23baecb8c15e`.
- Package source SHA-256: `93bd75c31ef36c23c062326c8207342deb38e9c45aa4bddb6032a3a8d5c14077`.
- Full protocol, seeds and synthetic hardware parameters were written to manifest.json before replay.

## Predeclared primary criterion

Core hotcold + burst, mixed metadata, requested GPU ratios 0.25 + 0.5; all hardware, recomputation scales and split seeds.
Reduction = 1 - sum(AlloyKV blocking) / sum(LRU blocking), using complete paired runs. Target: >= 10%, no failures.
**Verdict: MET.** Primary reduction: 56.135%; seed-to-seed sample SD: 14.631 percentage points.

## Primary comparisons

| Policy | Total modeled ms | Reduction vs LRU (%) | Better / tied / worse pairs | Failed pairs |
| --- | ---: | ---: | --- | ---: |
| fifo | 9423.866288 | -4.296 | 17 / 1 / 102 | 0 |
| lru | 9035.652624 | 0.000 | 0 / 120 / 0 | 0 |
| reuse | 6692.445368 | 25.933 | 101 / 0 / 19 | 0 |
| cost | 3744.917452 | 58.554 | 111 / 0 / 9 | 0 |
| alloykv | 3963.532132 | 56.135 | 117 / 0 / 3 | 0 |

AlloyKV must also be compared with cost-only and reuse-only; passing the LRU target alone establishes no novelty.

## Workload results (all core memory-pressure cases)

| Workload | Policy | Reduction vs LRU (%) | Across-seed SD (pp) | Better / tied / worse pairs |
| --- | --- | ---: | ---: | --- |
| scan | fifo | 0.000 | 0.000 | 0 / 120 / 0 |
| scan | lru | 0.000 | 0.000 | 0 / 120 / 0 |
| scan | reuse | 29.055 | 3.753 | 58 / 62 / 0 |
| scan | cost | 39.159 | 5.725 | 60 / 60 / 0 |
| scan | alloykv | 37.961 | 5.637 | 60 / 60 / 0 |
| uniform | fifo | -0.504 | 0.382 | 51 / 1 / 68 |
| uniform | lru | 0.000 | 0.000 | 0 / 120 / 0 |
| uniform | reuse | 20.691 | 5.291 | 96 / 0 / 24 |
| uniform | cost | 31.814 | 5.399 | 70 / 50 / 0 |
| uniform | alloykv | 31.857 | 6.931 | 96 / 0 / 24 |
| hotcold | fifo | -9.980 | 3.800 | 10 / 11 / 99 |
| hotcold | lru | 0.000 | 0.000 | 0 / 120 / 0 |
| hotcold | reuse | 20.848 | 5.333 | 103 / 6 / 11 |
| hotcold | cost | 27.830 | 14.385 | 57 / 54 / 9 |
| hotcold | alloykv | 33.518 | 12.524 | 107 / 6 / 7 |
| burst | fifo | -4.989 | 1.843 | 8 / 10 / 102 |
| burst | lru | 0.000 | 0.000 | 0 / 120 / 0 |
| burst | reuse | 6.126 | 11.369 | 59 / 0 / 61 |
| burst | cost | 30.946 | 10.115 | 67 / 50 / 3 |
| burst | alloykv | 21.857 | 13.443 | 71 / 0 / 49 |
| phase | fifo | -8.097 | 2.531 | 13 / 0 / 107 |
| phase | lru | 0.000 | 0.000 | 0 / 120 / 0 |
| phase | reuse | 4.337 | 6.363 | 52 / 5 / 63 |
| phase | cost | 27.471 | 13.993 | 63 / 50 / 7 |
| phase | alloykv | 20.625 | 14.584 | 63 / 5 / 52 |

Full-fit negative control: 1500 runs; nonzero-blocking/failed runs: 0.

Zero-baseline ratios are n/a, never silently replaced by zero or infinity. SD describes variation across seeds, not a confidence interval.

## Ablations

| Half-life (demands) | Migration penalty | Demotion | AlloyKV reduction vs matched LRU (%) | Better / tied / worse |
| ---: | ---: | --- | ---: | --- |
| 16 | 0 | always | 25.085 | 18 / 0 / 2 |
| 16 | 0 | net-benefit | 66.216 | 20 / 0 / 0 |
| 16 | 1 | always | 26.311 | 18 / 0 / 2 |
| 16 | 1 | net-benefit | 57.359 | 19 / 0 / 1 |
| 64 | 0 | always | 21.295 | 17 / 0 / 3 |
| 64 | 0 | net-benefit | 69.523 | 19 / 0 / 1 |
| 64 | 1 | always | 20.570 | 17 / 0 / 3 |
| 64 | 1 | net-benefit | 72.603 | 18 / 0 / 2 |
| 256 | 0 | always | 18.550 | 17 / 0 / 3 |
| 256 | 0 | net-benefit | 70.533 | 19 / 0 / 1 |
| 256 | 1 | always | 18.220 | 17 / 0 / 3 |
| 256 | 1 | net-benefit | 71.369 | 18 / 0 / 2 |

Ablations are sensitivity analyses, not a search for a new held-out winner. Fixed primary settings remain half-life=64, penalty=1.

## Limitations

All policies share restore strategy and offload admission, so even the FIFO/LRU benchmark baselines have the same cost-aware miss handling. Replacement scores are the varied mechanism. The cost-only baseline is not GreedyDual-Size; the AlloyKV heuristic is not an AsymCache reproduction.

Reuse mass is an uncalibrated decayed historical count, not a proven future probability. Admission ignores the retention value of CPU victims; replacement is greedy, not a joint optimal placement. The workload generator emits independent units and serial requests. No prefix dependencies, real tensors, concurrent execution, prefetch, scheduler overlap or policy CPU overhead is measured.

Every planned case, including regressions, is in runs.csv. Raw traces are in traces/; CLI run can reproduce detailed action logs. No parameters were selected using these held-out outcomes.
