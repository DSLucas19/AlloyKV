# Published M1 held-out experiment

This is the complete compact result bundle for 5,700 synthetic replays under the frozen M1 protocol. See [report.md](report.md) for all comparisons, regressions, limitations and the primary criterion. The cost-only baseline outperforms the combined AlloyKV heuristic on the primary aggregate, despite both beating LRU.

The replay table is losslessly compressed in [runs.csv.gz](runs.csv.gz). The report's references to `runs.csv` mean that decompressed table. Raw input traces are reproducible from the seeds and full protocol in [manifest.json](manifest.json); the benchmark command retains generated traces locally in its output directory. They are not duplicated in this compact bundle.

- Raw CSV SHA-256: `96f92706465294dbd776ff9cbaae80f725773c5de59b43f73bb8cf522ea906df`.
- Compressed CSV SHA-256: `ebcbbf95a07119032014018262a072f3d3bdfa34fadde145ca8fd14a009be505`.
- Package source SHA-256: `93bd75c31ef36c23c062326c8207342deb38e9c45aa4bddb6032a3a8d5c14077`.

Reproduce from the repository root using a new output directory:

```bash
python -m alloykv benchmark --split heldout --suite all --output results/m1-reproduced
```

To decompress the published table, this command also works in PowerShell:

```bash
python -c "import gzip,pathlib; p=pathlib.Path('benchmarks/results/m1-heldout'); (p/'runs.csv').write_bytes(gzip.decompress((p/'runs.csv.gz').read_bytes()))"
```

Positive percentages mean lower modeled blocking than LRU; negative bars are regressions. These are not measured GPU or LLM latency results.

![Workload comparison](workloads.svg)

![Synthetic hardware comparison](hardware.svg)
