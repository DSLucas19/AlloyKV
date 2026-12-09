# AlloyKV — Technical Specification

**Version:** 0.2 (research prototype)

**Status:** M0/M1 CPU simulation implemented; M2 tools implemented and CPU-tested, CUDA hardware gate open; M3–M4 proposed
**Primary target:** Single-user or small multi-session local LLM inference on heterogeneous memory.

Implementation status: the current code provides serialized GPU/CPU byte-budget simulation, FIFO/LRU, reuse-only/cost-only/AlloyKV heuristics, online decayed demand counts, shared copy-versus-recompute and net-benefit CPU admission, fixed-seed trace generation, JSON/CSV metrics and a declared benchmark suite with reports/plots. The M0/M1 simulator uses independent synthetic units identified by `(namespace, block)`; it does not validate actual token-prefix identity, model dependencies, tensors or engine behavior. The separate M2 harness now validates complete-prefix identity, KV tensors, logits and greedy continuation on a small pretrained CPU model; CUDA transfer calibration, profile ingestion and CUDA prefix paths are implemented but hardware-unverified on the development host. See [docs/M2.md](docs/M2.md). The APIs and directory layout below remain a target design. [docs/M0.md](docs/M0.md) describes the original baseline; [docs/M1.md](docs/M1.md) specifies the actual eviction-loss score, service modes, fixed evaluation and known approximations. A heuristic implementation is not a novelty claim.

## 1. Problem and non-goals

A transformer stores keys and values from earlier tokens to avoid recomputing them. For a uniform GQA model with `L` layers, `H_kv` KV heads, head dimension `D`, and `s` bytes per element, the approximate KV footprint per token is `2 × L × H_kv × D × s` bytes, excluding padding, metadata and allocator overhead.

With a finite accelerator capacity, a system must decide which blocks stay in VRAM, which move to host RAM, and which can be discarded and recomputed. An SSD tier can be considered later. Placement is valuable only if it avoids more cost than it creates.

**Important distinction:** dense causal attention consumes all prior K/V for a sequence at every decode step. An inactive prefix block can be evicted without immediately affecting a running request; a block in an active dense context cannot simply be skipped. M0–M2 study reusable, inactive prefix-cache blocks with exact on-demand restoration. Active-context streaming/offload requires a dedicated attention or scheduling mechanism and is not assumed solved here.

Non-goals for v0.1: sparse attention, lossy compression, neural memory, online training, distributed serving, custom CUDA kernels, model-specific quantization, production guarantees, and claims of novelty before literature review.

## 2. Research hypothesis

For workloads with heterogeneous reuse and memory pressure, hardware-aware retention and migration can reduce blocking retrieval/recompute time compared with FIFO and LRU at identical tier capacities. The effect may disappear for uniform reuse, sufficient VRAM, or very cheap transfers.

### 2.1 Objective

Minimize total user-visible blocking time induced by cache misses and migrations, subject to:

- Resident and reserved bytes in each tier never exceed its capacity.
- Requested blocks are available in the required tier before consumption.
- Exact KV contents and prefix identity remain valid.
- The same recomputation and transfer capabilities are available to all policies.

For a block `b` of size `S_b` currently in a slower tier `j`, a candidate promotion to faster tier `i` has estimated net value:

```
V(b, j -> i) = E[N_b(H)] * (C_j(b) - C_i(b)) - M(j, i, b)
score = V(b, j -> i) / S_b
```

`E[N_b(H)]` estimates reuse count over a finite horizon `H` from past events only. `C_t(b)` estimates the blocking cost of accessing a block stored in tier `t`, including restoration to GPU where required. `M` is the incremental blocking migration cost. Costs must use a consistent unit (milliseconds); score is ms saved per byte. The score is an approximate heuristic, not an exact optimization theorem.

Compare promotion gain with the lost retention value and eviction/migration cost of victim blocks; admit only when net benefit is positive, except when a demand fetch requires room. A migration initiated before demand may overlap compute, but M0 assumes serialized transfers and does not claim overlap. Count actual modeled stalls only once; record bytes and service time separately.

Cold-start policy: use a recency/frequency prior; never access future trace events in an online policy. An optional offline oracle is clearly labeled and restricted to tiny workloads with the same constraints.

### 2.2 Hardware cost model

For a calibrated transfer edge `i -> j`:

```
T(i, j, bytes) = startup_latency_ms + bytes / effective_bandwidth_bytes_per_ms
```

Use directional measurements and block-size-dependent curves when available. Multi-hop SSD restoration uses staged SSD→RAM→GPU transfers and accounts for staging capacity. M0 uses configurable synthetic values labeled as modeled, never measured. Recompute time is an explicit trace input or calibrated separately; do not assume all blocks have equal recompute cost.

## 3. Architecture and interfaces

Suggested initial language: Python 3.11+, standard library for the simulator and pytest for tests. No GPU dependency until M2. Suggested package layout (not implemented):

```
alloykv/
  types.py            # identifiers, tiers, block metadata, events
  allocator.py        # ownership, capacity, pinning, reservations
  cost.py             # transfer and recomputation models
  simulator.py        # deterministic event loop and accounting
  policies/
    fifo.py
    lru.py
    reuse.py
    hardware_aware.py
  metrics.py
benchmarks/
  traces/
  run.py
  configs/
tests/
README.md
SPEC.md
```

### 3.1 Metadata

A block records: ID, cache namespace (model/weights, adapter, tokenizer and relevant positional configuration), parent-prefix identity and token IDs or collision-checked digest, byte size, current tier, lifecycle state, reference/pin count, creation/access time, reuse estimate and generation/version. For v0.1 use one immutable logical block across all layers, with fixed token block length and an optional partial tail. Mutable tails are private until sealed. Shared prefixes require exact identity including position and parent chain; never share merely because a token substring matches.

Tier metadata includes capacity, committed bytes, reserved bytes, supported transfer edges, and calibrated cost parameters. Capacity refers to KV budget, not total device capacity; exclude model weights and other runtime allocations from the budget first.

### 3.2 Proposed API

```python
class Allocator:
    def allocate(self, block, tier): ...
    def acquire(self, block_id, target_tier): ...  # pin until release
    def release(self, block_id): ...
    def migrate(self, block_id, target_tier): ...
    def evict(self, block_id): ...
    def snapshot(self): ...

class Policy:
    def on_access(self, event, view): ...
    def select_victims(self, tier, required_bytes, view): ...
    def plan(self, event, view): ...
```

These are proposed interfaces, not runnable code. Policies consume a read-only allocator snapshot and return decisions; the allocator validates them. `acquire` handles a miss through restoration or recomputation; the simulator models service completion before use. If capacity cannot accommodate pinned data, return a deterministic capacity failure or queue according to configuration rather than silently dropping data.

### 3.3 Lifecycle and safety invariants

```
ABSENT -> RESIDENT(tier) -> MIGRATING(src, dst) -> RESIDENT(dst)
RESIDENT(tier) -> ABSENT   # only if unpinned and safely recomputable
```

- A block has one authoritative valid location; source stays valid until destination transfer completes and metadata is committed.
- Reserve destination space before copying; release source after success. On failure, retain source and release reservation.
- Pinned blocks cannot be evicted. Concurrent requests for the same missing block should coalesce in later asynchronous implementation.
- Prefix eviction/recompute must respect dependencies. Never reuse a block across incompatible model or positional configurations.
- Accounting uses committed plus reserved bytes and does not exceed per-tier limits, including temporary copies.
- Every allocation, transfer, hit, miss, recompute and failure is logged. Deterministic replay produces the same output for a fixed seed/config.

M0 runs operations serially. In M2/M3, use explicit completion events and synchronization before reading restored GPU tensors; test failed transfers and duplicate fetches before enabling asynchronous behavior.

## 4. Trace and experimental design

### 4.1 Trace schema

JSONL events with monotonic logical timestamps and stable ordering for ties:

```json
{"t_ms":0,"op":"insert","session":"s1","block":"p0","bytes":262144,"recompute_ms":3.0}
{"t_ms":1,"op":"acquire","session":"s1","block":"p0"}
{"t_ms":2,"op":"release","session":"s1","block":"p0"}
```

Values above are illustrative only. Trace events refer to logical block identities; simulator tracks physical residency. Generate traces with fixed seeds and explicit prefix dependency metadata for nontrivial chains. A request consists of ordered prefix block acquisitions and releases. Missing block recomputation cost must account for required ancestors and avoid double-counting shared recomputation. Initially, use independently restorable synthetic units or explicitly model dependencies.

### 4.2 Baselines

| Policy | Description |
| --- | --- |
| FIFO | Evict the oldest eligible inserted block |
| LRU | Evict the least recently accessed eligible block |
| Reuse-only | Same reuse estimator as AlloyKV; no per-block transfer-cost weighting |
| Cost-only | Per-byte recovery/migration cost without the reuse multiplier; LRU ties |
| AlloyKV | Reuse and hardware cost with migration penalty |
| GPU-resident | Reference only when the working set fits; not a capacity-matched competitor otherwise |

All policies share the allocator, tier capacities, miss handling, admissible transfers and accounting. Report an additional no-prefetch variant if prefetch is introduced. Random seed, tie-breaking and failure behavior must be documented.

### 4.3 Workloads and sweeps

- Sequential scan and uniform random reuse (negative controls).
- Zipf-like hot/cold reuse, bursts, session switching and abrupt phase shifts.
- Repeated shared prefixes mixed with unique prefixes; multiple sessions interleaved.
- KV capacity / working-set ratios of 25%, 50%, 75%, 100% and beyond where appropriate.
- Block lengths of 16, 32 and 64 tokens, with actual bytes reported.
- Transfer startup latency and bandwidth sensitivity; recomputation sensitivity; estimator horizon and migration penalty ablation.

Use at least five fixed seeds for randomized traces, separate tuning and held-out evaluation traces, and report variability. These are proposed experiment settings, not observed results.

### 4.4 Metrics and interpretation

Simulator: cumulative modeled blocking time, p50/p95 modeled retrieval latency, block and byte hit rate by tier, bytes moved by edge, migration count, recompute count/time, peak committed/reserved bytes, and capacity failures. Do not label simulator service time as measured TTFT or TPOT.

Real runtime: TTFT, TPOT, end-to-end p50/p95, tokens/s, transfer service/stall time, peak VRAM/RAM, correctness, and workload completion rate. Fix prompts, generation settings, model revision, GPU and software versions. Warm up separately, synchronize device timings where needed, repeat runs, and retain raw data.

**Exploratory success criterion:** at least 10% reduction in modeled total blocking time over LRU on the fixed held-out memory-pressure family declared in `alloykv/m1_config.json` (hotcold+burst, mixed metadata, 25%+50% GPU, all declared hardware/recompute settings and five seeds). Compare ratios of summed costs, require all replays to finish without capacity/invariant failures or outstanding pins, and report every workload regression and the reuse-only/cost-only comparisons. This is a synthetic target, not a promise or real-world claim. Real-world claims require M2/M3 measurements.

## 5. Implementation milestones and exit gates

| ID | Tasks | Exit condition |
| --- | --- | --- |
| M0 | Types, allocator, serialized two-tier simulator, FIFO/LRU, trace generator, tests | Deterministic CPU replay; capacity/pinning invariants pass |
| M1 | Cost model, reuse estimator, net-benefit admission, ablations, benchmark CLI | Reproducible CSV/JSON and plots; report negative results |
| M2 | Measure CPU↔GPU transfers at several sizes, evaluate exact prefix restoration on one small model | Calibrated model; measured restore/recompute costs; logits match reference within documented tolerance |
| M3 | Integration with minimal inference engine or adapter; full request benchmark | Real TTFT/TPOT and p95, matched-budget comparison, no silent correctness failures |
| M4 | Optional SSD, asynchronous scheduling, representation alternatives | Separate hypothesis, baselines, correctness and cost measurements |

### 5.1 First implementation tasks

1. Define immutable block and tier dataclasses, integer byte accounting and deterministic event ordering.
2. Implement a two-tier allocator with explicit pin/unpin, reservation and eviction failure paths.
3. Write invariant tests before implementing policies: capacity, pinning, shared identity, invalid release, migration rollback and oversize block.
4. Build FIFO/LRU on top of the same interface; replay a hand-calculated 6–10-event trace to verify metrics.
5. Add synthetic transfer/recompute costs and a demand-only miss path.
6. Add online reuse estimation and a net-benefit placement policy; test cases where identical recency but different recovery costs produce different decisions.
7. Generate fixed-seed workloads and publish a reproducible benchmark command with configuration and raw output.

## 6. Literature review and risks

Read PagedAttention (arXiv:2309.06180), FlexGen (2303.06865), Mooncake (2407.00079), SGLang (2312.07104), and investigate existing KV offload, prefix caching and cost-aware cache replacement systems before asserting novelty. In particular, compare where each existing policy uses reuse, hardware characteristics, recomputation, admission, and migration overhead.

Main risks: inaccurate reuse estimates, thrashing, expensive PCIe copies, dependency-aware recomputation, transient capacity overhead, and workload mismatch between a simulator and real inference. Use hysteresis/cooldowns only as separately measured mechanisms. If the proposed policy fails to beat LRU, characterize the workload regimes where it fails rather than changing the benchmark after seeing results.

## 7. Open decisions

- Exact engine integration target and model for M2/M3.
- Whether active-context offload is valuable enough for a separate project.
- License and public release timing.
- Whether SSD should be included after the GPU/CPU result is established.

The allocator is the research object. Neural memory and lossy KV representations are deliberately deferred to keep the first experiment falsifiable.
