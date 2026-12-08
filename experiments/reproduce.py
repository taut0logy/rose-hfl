"""Rerun settings of the paper and collect the results in the format of results/paper_runs.csv.

    # every run behind Table III for RoSE-HFL on Tinet (seeds 42 to 44)
    python experiments/reproduce.py --where method=rosehfl topology=tinet edge_attack=none --seeds 42 43 44
    # then compare with the paper
    python analysis/tables.py runs/runs.csv

Each row of the input file is one (setting, seed) the paper ran. Finished runs are skipped on restart.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rosehfl.config import CIFAR10, NEVER, ExperimentConfig
from rosehfl.simulation import run

ROOT = Path(__file__).parents[1]
SETTING = ("method", "dataset", "topology", "num_clients", "partition", "dirichlet_alpha", "dense_clients",
           "dense_client_uploads", "client_attack", "byzantine_fraction", "alie_z", "edge_attack", "seed")


def config_of(row: dict) -> ExperimentConfig:
    changes = dict(CIFAR10) if row["dataset"] == "cifar10" else {}
    changes.update(method=row["method"], topology=row["topology"], num_clients=int(row["num_clients"]),
                   partition=row["partition"], client_attack=row["client_attack"],
                   byzantine_fraction=float(row["byzantine_fraction"]), alie_z=float(row["alie_z"]),
                   edge_attack=row["edge_attack"], dense_client_uploads=row["dense_client_uploads"] == "1",
                   seed=int(row["seed"]))
    if row["dirichlet_alpha"]:
        changes["dirichlet_alpha"] = float(row["dirichlet_alpha"])
    if row["dense_clients"] == "1":
        changes["client_compression_from"] = NEVER
    return ExperimentConfig(**changes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--settings", type=Path, default=ROOT / "results" / "paper_runs.csv")
    p.add_argument("--where", nargs="*", default=[], metavar="COLUMN=VALUE")
    p.add_argument("--seeds", nargs="*", default=None)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--dry-run", action="store_true", help="list the runs without starting them")
    p.add_argument("--client-cpus", type=float, default=1.0)
    p.add_argument("--client-gpus", type=float, default=0.5)
    args = p.parse_args()

    where = dict(w.split("=", 1) for w in args.where)
    with open(args.settings, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if all(r[k] == v for k, v in where.items()) and (args.seeds is None or r["seed"] in args.seeds)]
    out_csv = args.out / "runs.csv"
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as fh:
            done = {tuple(r[k] for k in SETTING) for r in csv.DictReader(fh)}
    todo = [r for r in rows if tuple(r[k] for k in SETTING) not in done]
    print(f"{len(rows)} matching runs, {len(todo)} to do")
    if args.dry_run:
        for r in todo:
            print("  " + " ".join(f"{k}={r[k]}" for k in SETTING if r[k] not in ("", "0", "0.0", "none")))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(todo, 1):
        cfg = config_of(row)
        name = "_".join(str(row[k]) for k in SETTING if row[k] not in ("", "0", "0.0", "none"))
        print(f"[{i}/{len(todo)}] {name}", flush=True)
        result = run(cfg, args.out / name, client_cpus=args.client_cpus, client_gpus=args.client_gpus)
        acc = result["accuracy"]
        record = {k: row[k] for k in SETTING}
        record.update(last5_accuracy=round(sum(acc[-5:]) / len(acc[-5:]), 6), final_accuracy=round(acc[-1], 6),
                      total_cost=round(result["cumulative_cost"][-1], 6))
        new = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(record))
            if new:
                writer.writeheader()
            writer.writerow(record)


if __name__ == "__main__":
    main()
