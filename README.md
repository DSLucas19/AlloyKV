# AlloyKV

**Hardware-aware KV cache allocation for local LLM inference.**

> Research prototype — design stage. No performance results or implemented runtime are claimed yet.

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
    H[Measured hardware cost model] --> A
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
| M0 | Deterministic CPU-only trace simulator; FIFO, LRU and cost-aware baselines | Laptop |
| M1 | Capacity, latency and burst-reuse sweeps; ablation and correctness tests | Laptop |
| M2 | Real GPU/CPU transfer calibration and exact KV reuse microbenchmark | Single CUDA GPU |
| M3 | Integrate with a minimal inference engine or a serving-engine adapter; measure end-to-end latency | Single CUDA GPU |
| M4 (optional) | NVMe tier, asynchronous prefetch and more complex representation choices | As needed |

## Evaluation

- Simulator: modeled blocking fetch time, byte hit rate, transfers, recomputation cost and capacity utilization.
- Runtime: time to first token (TTFT), time per output token (TPOT), p50/p95 request latency, throughput, peak memory and transfer overhead.
- Correctness: equivalent logits within declared numerical tolerance against a no-offload reference; exact token-prefix identity and isolation between sessions.
- Baselines: FIFO, LRU, cost-agnostic reuse, and the proposed hardware-aware policy; GPU-resident reference where feasible.

A fair evaluation holds memory budgets, traces, model, batch settings, and transfer/recompute capabilities constant. Negative results and workloads where AlloyKV loses are part of the research outcome.

## Getting started

Implementation has not started. Read [SPEC.md](SPEC.md) for the interfaces, objective, invariants, experiment protocol and first implementation tasks. The initial simulator is intended to be runnable on a CPU-only machine; CUDA is not required for M0/M1.

## Related work

- [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180): block-based KV memory management.
- [FlexGen](https://arxiv.org/abs/2303.06865): heterogeneous memory offloading for inference.
- [Mooncake](https://arxiv.org/abs/2407.00079): KV-cache-centric serving architecture.
- [SGLang](https://arxiv.org/abs/2312.07104): structured generation and prefix reuse.

These are starting points for a literature review, not a claim that the proposed policy is novel. Novelty must be established against existing tiered KV systems and cost-aware cache policies.

## License

Not yet selected. No open-source license is implied until the repository owner chooses one.