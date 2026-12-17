# Weka prefix-accounting pilot (CPU)

This is a work sample toward ModelScope AI Open topic 3.2, **not** a track
submission or real-SGLang calibration. AlloyKV M0's existing allocator remains
untouched. This dev fixture isolates a prerequisite: reusable **contiguous**
prompt prefixes, not the number of independently resident hash blocks.

Input: complete public Hugging Face Dataset Server JSON responses, train split,
configuration `default`. Fetch the same rows and run from the repo root:

```bash
curl -fsS 'https://datasets-server.huggingface.co/rows?dataset=semianalysisai%2Fcc-traces-weka-no-subagents-051826&config=default&split=train&offset=0&length=2' -o /tmp/weka-main.raw.json
curl -fsS 'https://datasets-server.huggingface.co/rows?dataset=semianalysisai%2Fcc-traces-weka-062126&config=default&split=train&offset=0&length=4' -o /tmp/weka-canonical.raw.json
python -m alloykv.weka /tmp/weka-main.raw.json --output /tmp/weka-main.summary.json
python -m alloykv.weka /tmp/weka-canonical.raw.json --top-level-only --output /tmp/weka-canonical.summary.json
python -m unittest discover -s tests -v
```

The canonical source revision inspected for this run was
`23f152f6f0f9399a85901b89a6458def0ef16729`. The rows endpoint is moving;
the committed summaries contain the exact response-byte SHA-256 so independent
replayers can detect if their input differs. No raw trace is included. See
[AgentX's trace format](https://github.com/project-cb-lab/agentx-harness/blob/master/docs/tutorials/weka-trace.md)
for model mapping, partial-page semantics and subagent DAG reconstruction.

| CPU pilot input | Top-level turns | Requested full blocks | Contiguous LRU hit rate at 4,096 blocks | Independent resident LRU block fraction |
| --- | ---: | ---: | ---: | ---: |
| Main-only rows 0–1 | 116 | 148,756 | 94.91% | 95.63% |
| Canonical rows 0–3, explicit top-level ablation | 392 | 1,995,483 | 12.98% | 60.06% |

The last two columns are different metrics, not real-engine comparisons.
Canonical example: at a 4,096-block budget, the independent count would overstate
contiguous reuse by approximately **47.08 percentage points** in this simulator.
The datasets differ in input length and reuse and these four rows do not
constitute a representative or organizer-held-out test.

### Model assumptions

- Parent-linked cache identities use the full path, model and local trace scope;
  do not share numeric hash IDs across traces. Incomplete final chunks do not
  count toward the full-block denominator. Mixed page sizes fail closed.
- Origins are aligned and recorded arrivals/service durations are held fixed.
  Admission happens at recorded request completion, not at its arrival.
  Equal-time completions before a later input record are deterministic.
- It is a one-tier object-cache abstraction (not HDRAM/CPU/SSD migration),
  with FIFO, LRU, resident LFU and deterministic seeded random development
  controls. Tentatively completing a prompt admits its full blocks; decode-tail
  reuse, radix node pinning/eviction and engine scheduler behavior are not modeled.
- Canonical sample has 10 nested subagent markers. By default the adapter
  rejects them. `--top-level-only` explicitly drops their whole branches,
  without inferring hidden chains or spawn/join. This is **not** closed-loop
  replay, and the cache-hit rates may diverge substantially from SGLang.

### Request-aligned comparison protocol

1. Pin the organizer's AgentX corpus and [SGLang HiSim/simulator](https://github.com/sgl-project/sglang/tree/main/tools/sglang-simulator)
   revisions and compare against the same SGLang real-server revision, model,
   tokenizer, chat rendering and capacity. Use upstream agentic trace support,
   retaining returned assistant text for next turns; preserve completion
   dependencies and replay pinned server responses for paired
   comparison where appropriate. Get LRU aligned first, then SLRU, TLRU,
   and priority policies. None of these integrations is claimed here.
2. Record one line per request on both sides with string fields
   `cell`, `session_id`, `turn_id`, `prompt_sha256` (hash the exact request's
   token-ID sequence with an agreed byte serialization), and integral fields
   `prompt_tokens`, `cached_tokens`. Define a cell by workload × cache scale ×
   policy using identical labels on both sides. Collect `sglang:cache_hit_rate`
   for monitoring, but use per-request cached-token counts for aggregate scoring.
   Weka hashes can reconstruct synthetic prompt input, not recover original
   assistant text. Closed-loop reference history must carry actual server
   responses. The pilot's hash-only input lacks token-sequence fingerprints
   and cannot be sent directly to this comparator.
3. Run `python -m alloykv.calibrate simulator.jsonl server.jsonl`. It rejects
   missing/duplicate requests, length drift and mismatched prompts before
   computing token-weighted hit fractions per cell and the mean/max absolute
   gaps across cells. Those aggregate metrics and pass rules are unchanged.
   Diagnostics count requests with exact cached-token counts and sum the
   absolute per-request cached-token differences divided by total prompt tokens,
   per cell and overall (in percentage points). The latter prevents opposite
   errors from cancelling: on two 100-token prompts, sim 80/20 versus server
   20/80 yields 0 pp aggregate gap, 60 pp paired error, and 0/2 exact matches.
   This diagnoses request parity; it does not replace the aggregate gate. The proposed
   task target is ≤2 pp mean and ≤5 pp worst cell on the organizer's held-out
   workload, not achieved or tested by this sample. Compute access, reference
   instrumentation and official grading need independent verification.
