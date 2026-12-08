# RoSE-HFL

RoSE-HFL (Robust aggregation of Sparsified updates at the Edge for Hierarchical Federated Learning) is the defense
from the paper *Byzantine-Robust Hierarchical Federated Learning With Compressed Updates and Compromised Edge
Servers*. This repository holds its code, the baselines and attacks of the paper, and the results of every run.

Clients send error-feedback top-k compressed updates to edge servers chosen by a cost-only planner; edge servers
aggregate their clients and send compressed updates to the cloud. RoSE-HFL has two stages: each edge server
weighs whole client uploads by their distance to the coordinate-wise median (the trust rule), and the cloud clips
each edge upload to the median distance around the coordinate-wise median before averaging. Everything runs in
[Flower](https://flower.ai)'s simulation engine on PyTorch.

## Install

Python 3.10 or newer.

```bash
pip install -e .            # or: pip install -e ".[dev]" to also run the tests
```

Fashion-MNIST and CIFAR-10 are downloaded by torchvision on first use into `./data`
(set `ROSEHFL_DATA_DIR` to use another folder).

## Run one experiment

```bash
rosehfl --method rosehfl --topology tinet --client-attack sign_flip --byzantine-fraction 0.2 --out runs/example
```

This trains LeNet-5 on Fashion-MNIST with 30 clients for 50 cycles of 10 edge rounds, prints the test accuracy of
the cloud model after every cycle, and writes `runs/example/result.json` (per-cycle accuracy, loss, bytes and
cost, the plan and the Byzantine clients). `rosehfl --help` lists every option; the defaults are the paper's.
`--cifar10` switches to MobileNetV2 on CIFAR-10 and `--dense-clients` turns off client compression.
On CPU set `--device cpu`; `--client-cpus` sets how many CPU cores each simulated client takes.

## Methods

| `--method` | Edge rule | Cloud rule |
|---|---|---|
| `rosehfl` | trust rule | median-centered clipping |
| `undefended` | data-weighted mean | data-weighted mean |
| `median` | coordinate median | data-weighted mean |
| `fedaegis` | coordinate median + loss reweighting (Zhou et al.) | data-weighted mean |
| `geomed_clip` | geometric median (RFA) | clipping |
| `norm_bound_clip` | norm bounding | clipping |
| `multi_krum_clip` | Multi-Krum, f = 2 | clipping |
| `krum_clip` | Krum, f = 2 | clipping |
| `bucketing_clip` | bucketing (s = 2) + coordinate median | clipping |
| `trimmed_mean_clip`, `trimmed_mean30_clip` | trimmed mean, 20% / 30% | clipping |
| `median_clip` | coordinate median | clipping |
| `trust_mean`, `mean_clip`, `trust_median` | ablations of the two stages | |

Client attacks (`--client-attack`, with `--byzantine-fraction`): `sign_flip`, `update_flip`, and the colluding
`alie` (`--alie-z` fixes the shift), `minmax`, `minsum` and `tailored`, which the server crafts from all uploads
of an edge before compression. Edge attacks (`--edge-attack`, on the largest edge): `flip`, `scaled_flip`,
`tailored` and `rop`.

## Reproduce the paper

`results/paper_runs.csv` lists every run behind the paper's results, one row per setting and seed, with its
accuracy (mean of the last five cycles) and total communication cost. The tables are rebuilt from it with

```bash
python analysis/tables.py
```

To rerun settings, select rows by any column; finished runs are skipped when the script is restarted:

```bash
python experiments/reproduce.py --where method=rosehfl topology=tinet edge_attack=none --seeds 42 43 44
python analysis/tables.py runs/runs.csv
```

**Repeatability.** A run is repeatable: each client shuffles its data with a seed drawn from (run seed, client,
round), and uploads are aggregated in client order. The runs in `results/paper_runs.csv` were made with the same
algorithms before this seeding was added, so their batch order differs and a rerun reproduces each setting up to
seed-to-seed noise, not digit for digit. The plan, the Byzantine clients, the initial model and the data partition
are identical.

## Code map

| Module | Contents | Paper |
|---|---|---|
| `topology.py` | Topology Zoo graphs, client placement, link costs | II-D, VII-A |
| `planner.py` | Cost First mixed-integer program, payload-aware pricing | II-B |
| `compression.py` | error-feedback top-k compression | II-C |
| `aggregation.py` | trust rule, clipping, baseline rules | IV, VII-C |
| `attacks.py` | client and edge attacks | II-E, VII |
| `server.py` | edge rounds, cycles, attacks, cost accounting | II-A |
| `client.py` | local training, FedAegis loss | VII-A |
| `data.py`, `models.py` | shard and Dirichlet partitions, LeNet-5, MobileNetV2 | VII-A |
| `config.py`, `methods.py` | experiment settings and the method table | VII |

## Tests

```bash
pytest
```

## Data sources

The network graphs in `src/rosehfl/topologies` are from the Internet Topology Zoo (Knight et al., "The Internet
Topology Zoo", IEEE JSAC 2011, <http://www.topology-zoo.org>).

## License

MIT, see `LICENSE`.
