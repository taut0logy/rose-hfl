"""Rebuild the paper's result tables from per-run results.

    python analysis/tables.py                      # the paper's runs, results/paper_runs.csv
    python analysis/tables.py my_runs.csv          # your own runs, same columns

Each cell is the mean over seeds 42 to 44 of the last-five-cycle accuracy, with the worst seed in parentheses.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

CONFIG = ("dataset", "topology", "num_clients", "partition", "dirichlet_alpha", "dense_clients",
          "dense_client_uploads", "client_attack", "byzantine_fraction", "alie_z", "edge_attack")
MAIN = dict(dataset="fmnist", num_clients="30", partition="shards", dense_clients="0", dense_client_uploads="0",
            alie_z="0.0")


def load(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


TABLE_SEEDS = ("42", "43", "44")  # table cells; paired differences use every seed both methods ran


def accuracies(rows: list[dict], method: str, **where) -> list[float]:
    return [100 * float(r["last5_accuracy"]) for r in rows
            if r["method"] == method and r["seed"] in TABLE_SEEDS and all(r[k] == str(v) for k, v in where.items())]


def cell(values: list[float], worst: bool = True) -> str:
    if not values:
        return "--"
    return f"{statistics.mean(values):.1f}" + (f" ({min(values):.1f})" if worst else "")


def print_table(title: str, header: list[str], body: list[list[str]]) -> None:
    widths = [max(len(row[i]) for row in [header] + body) for i in range(len(header))]
    print(f"\n{title}")
    for row in [header] + body:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))


def table_clients(rows: list[dict]) -> None:
    methods = ("undefended", "median", "fedaegis", "rosehfl")
    attacks = [("none", 0.0), ("sign_flip", 0.1), ("sign_flip", 0.2), ("update_flip", 0.1), ("update_flip", 0.2),
               ("update_flip", 0.3), ("alie", 0.2), ("minmax", 0.2), ("tailored", 0.2)]
    body, worst = [], defaultdict(list)
    for topology in ("geant2010", "tinet"):
        for attack, fraction in attacks:
            vals = [accuracies(rows, m, topology=topology, client_attack=attack, byzantine_fraction=fraction,
                               edge_attack="none", **MAIN) for m in methods]
            if any(vals):
                body.append([f"{topology} {attack} {fraction:.0%}"] + [cell(v) for v in vals])
                for m, v in zip(methods, vals):
                    worst[m] += v
    body.append(["worst seed, all attacks"] + [f"{min(worst[m]):.1f}" for m in methods])
    print_table("Table III: Byzantine clients", ["attack"] + list(methods), body)


def paired_difference(rows: list[dict], method: str, reference: str = "rosehfl") -> tuple[float, float, int]:
    """Mean and standard error of method - reference over every (setting, seed) both ran."""
    by_key = defaultdict(dict)
    for r in rows:
        by_key[tuple(r[k] for k in CONFIG + ("seed",))][r["method"]] = 100 * float(r["last5_accuracy"])
    diffs = [v[method] - v[reference] for v in by_key.values() if method in v and reference in v]
    se = statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else float("nan")
    return statistics.mean(diffs), se, len(diffs)


def table_baselines(rows: list[dict]) -> None:
    methods = ("rosehfl", "geomed_clip", "norm_bound_clip", "multi_krum_clip", "bucketing_clip", "trimmed_mean_clip",
               "trimmed_mean30_clip", "median_clip", "krum_clip", "median", "fedaegis", "undefended")
    body = []
    for m in methods:
        geant = dict(topology="geant2010", edge_attack="none", **MAIN)
        clean = accuracies(rows, m, client_attack="none", byzantine_fraction=0.0, **geant)
        sign = accuracies(rows, m, client_attack="sign_flip", byzantine_fraction=0.2, **geant)
        upd = accuracies(rows, m, client_attack="update_flip", byzantine_fraction=0.2, **geant)
        delta = "--" if m == "rosehfl" else "{:+.1f} ({:.1f}, {})".format(*paired_difference(rows, m))
        body.append([m, cell(clean, False), cell(sign, False), cell(upd, False), delta])
    print_table("Table IV: edge rules on Geant2010 at 20% (delta to RoSE-HFL: SE, pairs)",
                ["method", "clean", "sign-flip", "update-flip", "delta"], body)


def table_edge(rows: list[dict]) -> None:
    methods = ("undefended", "trust_mean", "trust_median", "rosehfl")
    body = []
    for topology in ("geant2010", "tinet"):
        for attack in ("flip", "scaled_flip", "tailored", "rop"):
            body.append([f"{topology} {attack}"] + [
                cell(accuracies(rows, m, topology=topology, edge_attack=attack, client_attack="none", **MAIN))
                for m in methods])
    print_table("Table V: largest edge server compromised, clients honest", ["edge attack"] + list(methods), body)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="?", type=Path, default=Path(__file__).parents[1] / "results" / "paper_runs.csv")
    rows = load(p.parse_args().runs)
    table_clients(rows)
    table_baselines(rows)
    table_edge(rows)


if __name__ == "__main__":
    main()
