"""Command line: ``rosehfl --method rosehfl --topology tinet --client-attack sign_flip --byzantine-fraction 0.2``.

Every field of :class:`ExperimentConfig` is an option. ``--cifar10`` switches to the CIFAR-10 setting
and ``--dense-clients`` makes the client tier send dense updates.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from .config import CIFAR10, NEVER, ExperimentConfig
from .simulation import run


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rosehfl", description=__doc__.splitlines()[0])
    defaults = ExperimentConfig()
    for f in dataclasses.fields(ExperimentConfig):
        value = getattr(defaults, f.name)
        if isinstance(value, bool):
            p.add_argument(_flag(f.name), action="store_true", default=None)
        else:
            p.add_argument(_flag(f.name), type=type(value), default=None, help=f"default: {value}")
    p.add_argument("--cifar10", action="store_true", help="MobileNetV2 on CIFAR-10 with the paper's settings")
    p.add_argument("--dense-clients", action="store_true", help="clients never compress")
    p.add_argument("--out", type=Path, default=None, help="directory for result.json")
    p.add_argument("--data-root", default=None, help="dataset cache (default: $ROSEHFL_DATA_DIR or ./data)")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    p.add_argument("--client-cpus", type=float, default=1.0, help="Ray CPUs per simulated client")
    p.add_argument("--client-gpus", type=float, default=0.5, help="Ray GPUs per simulated client")
    p.add_argument("--ray-object-store-mb", type=int, default=None)
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    changes = dict(CIFAR10) if args.cifar10 else {}
    if args.dense_clients:
        changes["client_compression_from"] = NEVER
    changes.update({f.name: getattr(args, f.name) for f in dataclasses.fields(ExperimentConfig)
                    if getattr(args, f.name) is not None})
    return ExperimentConfig(**changes)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = config_from_args(args)
    result = run(cfg, args.out, args.data_root, args.device, args.client_cpus, args.client_gpus,
                 args.ray_object_store_mb)
    tail = result["accuracy"][-5:]
    print(f"mean accuracy of the last {len(tail)} cycles: {sum(tail) / len(tail):.4f}; "
          f"cumulative cost {result['cumulative_cost'][-1]:.4f}")


if __name__ == "__main__":
    main()
