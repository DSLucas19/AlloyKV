# M2 CPU evidence; CUDA hardware gate remains OPEN

## Executed environment

Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 4.53.3; CPU, two model threads. `environment.json` records the host. No CUDA build/device is available on this development host.

## Actual pretrained run

```sh
python -m alloykv.prefix --model HuggingFaceTB/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --local-files-only --device cpu --threads 2 --prefix-lengths 8 32 128 --repeats 3 --new-tokens 4 --output benchmarks/results/m2-cpu/prefix-smollm.json
```

Exit code: **0**. Nine trials completed: three prefix lengths × three repeats. All same-dtype KV roundtrips were bitwise equal; all suffix/continuation logits matched (maximum absolute/relative error 0); all four-token greedy continuations matched. Each trial compares five logit positions: two supplied suffix tokens and three following greedy inputs. The model uses real pretrained weights with deterministic synthetic token IDs, not natural-language QA prompts.

Model checkpoint `model.safetensors` SHA-256: `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.

| Prefix tokens | KV payload bytes | Median prefill recompute ms | Median restore/unpack/setup ms |
| ---: | ---: | ---: | ---: |
| 8 | 368640 | 63.473506 | 0.689466 |
| 32 | 1474560 | 100.984339 | 0.990558 |
| 128 | 5898240 | 263.139007 | 2.042227 |

Medians aggregate raw CPU wall-clock trials, without warmup exclusion. The final run followed the noncontiguous packing/accounting fix; it overlapped the regression-suite process on a shared CPU host. CPU timings are noisy descriptive records, not isolated performance evidence. Restore is a CPU tensor copy here, **not H2D/PCIe**. These columns are not a GPU speedup, throughput or TTFT/TPOT comparison. Exact KV/logit equality on this small workload does not establish all-model/device correctness.

## Actual blocked CUDA invocations

```sh
python -m alloykv calibrate --sizes 1024 16384 262144 1048576 8388608 --repeats 5 --warmup 2 --output benchmarks/results/m2-cpu/cuda-calibration-blocked.json --profile-output benchmarks/results/m2-cpu/cuda-profile-blocked.json
# exit 2: CUDA unavailable; no measurements collected

python -m alloykv.prefix --device cuda --random-model --output benchmarks/results/m2-cpu/cuda-prefix-blocked.json
# exit 1: CUDA unavailable; no GPU measurements performed
```

All blocked artifacts contain empty sample/trial arrays. The blocked profile is intentionally unusable. **There is no measured CUDA cost profile or hardware-calibrated policy result in this bundle.** Unit-test cost tables are test fixtures only.

## Boundaries

- CPU evidence validates tensor/identity/model mechanics only.
- Packing, host snapshot, unpack staging and reference/validation copies are accounted separately in raw trial records, not as a process peak estimate.
- All-layer KV is one complete prefix. Dependency-aware multi-block placement remains future work.
- Copy-only calibration, prefix restore wall time and simulated cache-service costs are distinct quantities.
- M1's complete 5,700-replay suite was not re-run for M2. Regression tests include its deterministic ten-replay smoke bundles.
- See `docs/M2.md`, `docs/m2-visual.html` and `notebooks/M2_Colab.ipynb` for reproduction and remaining CUDA work.
