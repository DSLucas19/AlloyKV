# AlloyKV

**Hardware-aware KV cache allocation for local LLM inference.**

> Research prototype — M0/M1 simulation plus M2 calibration/profile and exact-prefix tools implemented. A pinned pretrained model passes CPU roundtrip checks; **CUDA hardware validation remains blocked on the development host**. No measured GPU performance or novelty is claimed.

## Motivation

Local inference is constrained by accelerator memory. A long context or multiple sessions can exhaust VRAM even when the host has substantial RAM and SSD capacity. Offloading helps capacity, but moving KV data across a slow interconnect can introduce stalls that erase the benefit.

AlloyKV investigates whether a block allocator that models *both* reuse and hardware transfer cost can make better placement decisions than hardware-agnostic eviction policies, while preserving exact model semantics.

## Research question

How should an inference engine allocate, retain and migrate KV cache blocks across heterogeneous memory tiers to minimize user-visible inference latency under fixed memory budgets?

**Hypothesis:** under memory pressure and nonuniform reuse, retaining blocks according to their estimated marginal avoided stall per byte, net of migration costs, can outperform recency-only policies. This is a hypothesis, not an established result.

## Architecture

```mermaid
flowchart TD
    E[Inference engine / trace replay] --> A[Block allocator and policy]
    H[Modeled or calibrated hardware costs] --> A
    R[Online reuse statistics] --> A
    A --> G[GPU VRAM]
    A --> C[CPU RAM]
    A -. optional .-> S[NVMe SSD]
    G <--> C
    C <-.-> S
    A --> M[Latency and migration metrics]
```

AlloyKV separates logical KV ownership, physical storage, placement policy and transfer scheduling. The first version focuses on exact reusable prefix blocks from multiple sessions; active dense attention cannot simply ignore offloaded tokens. Active-context offload is a later, separately evaluated extension.

## Scope and roadmap

| Milestone | Deliverable | Hardware |
| --- | --- | --- |
| M0 | Deterministic CPU-only trace simulator; FIFO and LRU baselines (implemented) | Laptop |
| M1 | Online reuse/cost policies, capacity/transfer/recompute sweeps, ablations and paired reports (implemented) | Laptop |
| M2 | CUDA calibration/profile and exact-prefix harness implemented; pretrained CPU checks pass; CUDA hardware gate open | Single CUDA GPU to close gate |
| M3 | Integrate with a minimal inference engine or a serving-engine adapter; measure end-to-end latency | Single CUDA GPU |
| M4 (optional) | NVMe tier, asynchronous prefetch and more complex representation choices | As needed |

## Evaluation

- Simulator: modeled blocking fetch time, byte hit rate, transfers, recomputation cost and capacity utilization.
- Runtime: time to first token (TTFT), time per output token (TPOT), p50/p95 request latency, throughput, peak memory and transfer overhead.
- Correctness: equivalent logits within declared numerical tolerance against a no-offload reference; exact token-prefix identity and isolation between sessions.
- Simulator comparisons: FIFO, LRU, reuse-only, cost-only and the AlloyKV heuristic; full-fit negative control. These are not reproductions of state-of-the-art KV engines.

A fair evaluation holds memory budgets, traces, model, batch settings, and transfer/recompute capabilities constant. Negative results and workloads where AlloyKV loses are part of the research outcome.

## Getting started

For M2 GPU verification, open [the automatic CUDA notebook](notebooks/M2_Colab.ipynb) and select a GPU runtime. It runs calibration, pretrained prefix checks and measured-input modeled replay, then displays a report and exports an evidence ZIP. Local verification is explicitly CUDA-blocked and does not close the hardware gate.

Python 3.11+; no third-party runtime or test dependencies. From the repository root:

```bash
python -m unittest discover -s tests -v
python -m alloykv generate --seed 19 --blocks 32 --requests 200 --output results/trace.jsonl
python -m alloykv run results/trace.jsonl --policy all --gpu-bytes 2097152 --cpu-bytes 4194304 --output results/demo
```

This writes per-policy JSON metrics and JSONL event/action logs plus `summary.csv`.
Every result includes the input trace SHA-256 and synthetic directional cost parameters.
`--policy all` runs FIFO, LRU, reuse-only, cost-only and AlloyKV. Legacy `run` defaults preserve M0's copy/always-demote service rules; M1 benchmarks explicitly use shared cheapest restoration and net-benefit CPU admission.
The `gpu` and `cpu` tiers are byte budgets in a simulation; no device memory or tensors are allocated.

For a nine-event trace with hand-calculated costs:

```bash
python -m alloykv run benchmarks/traces/tiny.jsonl --gpu-bytes 8 --cpu-bytes 4 --gpu-to-cpu-startup-ms 0.1 --gpu-to-cpu-bandwidth 4 --cpu-to-gpu-startup-ms 0.2 --cpu-to-gpu-bandwidth 2 --output results/tiny
```

Expected **modeled** total blocking: FIFO `8.4 ms`, LRU `3.3 ms`. This checks accounting on a toy trace; it is not performance evidence.

For the M1 policies and fixed experiment suite:

```bash
python -m alloykv generate --seed 19 --pattern phase --profile mixed --output results/phase.jsonl
python -m alloykv run results/phase.jsonl --policy all --half-life 64 --restore-strategy cheapest --demotion net-benefit --output results/m1-run
python -m alloykv benchmark --smoke --output results/m1-smoke
python -m alloykv benchmark --split heldout --suite all --output results/m1-heldout
```

The development smoke check runs 10 replays. The full held-out suite runs 5,700 replays, preserving paired inputs across all five policies, five seeds, workload/capacity/hardware/recompute sweeps and ablations. It writes `runs.csv`, `aggregate.csv`, `manifest.json`, Markdown results, standalone SVG charts and raw traces. Use an empty output directory for each benchmark.

Read [M1 scoring and frozen protocol](docs/M1.md) for the heuristic assumptions, exact cost definitions, success criterion and limitations. See the [published synthetic results](benchmarks/results/m1-heldout/report.md) for the executed suite, including regressions. These results do not validate LLM correctness or GPU speedups.
See [M0 behavior and limitations](docs/M0.md) for the original event semantics and hand-calculated check.
Read [SPEC.md](SPEC.md) for the research objective, planned policy and experiment protocol.

## M2: calibration and exact prefix roundtrip

The base simulator remains standard-library-only. M2 needs optional PyTorch and Transformers (`pip install '.[m2]'`; choose the appropriate CPU/CUDA PyTorch build separately). Run `python -m alloykv calibrate --help` and `python -m alloykv.prefix --help`.

```sh
python -m alloykv calibrate --sizes 4096 65536 262144 1048576 8388608 --output results/transfer.json --profile-output results/profile.json
python -m alloykv.prefix --device cpu --random-model --output results/prefix-smoke.json
python -m alloykv run results/trace.jsonl --policy all --measured-profile results/profile.json --output results/measured-replay
```

No CUDA means calibration returns exit 2 with a `blocked` artifact and no samples; a CUDA prefix request returns nonzero too. Do not use a blocked profile. A replay with calibrated inputs remains modeled and is labeled `modeled_from_measured`, not measured inference latency.

Read [M2 scope and protocol](docs/M2.md), [actual pretrained CPU evidence and blocked CUDA attempts](benchmarks/results/m2-cpu/README.md), the [Vietnamese visual explainer](docs/m2-visual.html) (download/open HTML), or the [Colab notebook](notebooks/M2_Colab.ipynb). No paid compute or automatic Colab launch is required.

## Related work

- [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180): block-based KV memory management.
- [FlexGen](https://arxiv.org/abs/2303.06865): heterogeneous memory offloading for inference.
- [Mooncake](https://arxiv.org/abs/2407.00079): KV-cache-centric serving architecture.
- [SGLang](https://arxiv.org/abs/2312.07104): structured generation and prefix reuse.
- [TinyLFU](https://arxiv.org/abs/1512.00727): recent frequency estimation and admission.
- [GreedyDual-Size](https://www.usenix.org/conference/usits-97/cost-aware-www-proxy-caching-algorithms): classical cost/size-aware replacement.
- [AsymCache](https://arxiv.org/abs/2606.02964): frequency and recomputation-cost-aware KV management.

These are starting points for a literature review, not a claim that the proposed policy is novel. Novelty must be established against existing tiered KV systems and cost-aware cache policies.

## License

Not yet selected. No open-source license is implied until the repository owner chooses one.
