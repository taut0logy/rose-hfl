"""Experiment configuration. Defaults are the paper's Fashion-MNIST setting (Section VII-A)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .attacks import CLIENT_ATTACKS, EDGE_ATTACKS
from .data import DATASETS
from .methods import METHODS
from .models import MODELS
from .topology import TOPOLOGY_FILES

NEVER = 10 ** 9  # a compression start cycle that is never reached


@dataclass(frozen=True)
class ExperimentConfig:
    method: str = "rosehfl"
    seed: int = 42

    # data and model
    dataset: str = "fmnist"
    model: str = "lenet5"
    num_clients: int = 30
    partition: str = "shards"           # "shards" or "dirichlet"
    shard_size: int = 15
    shards_per_client: int = 12
    classes_per_client: int = 4
    dirichlet_alpha: float = 0.3
    augment: bool = False

    # network and schedule
    topology: str = "geant2010"
    cycles: int = 50                    # kappa: cloud aggregations
    edge_rounds: int = 10               # kappa_c: edge aggregations per cycle
    local_epochs: int = 1               # kappa_e
    batch_size: int = 32
    lr: float = 0.001
    momentum: float = 0.0

    # compression (error-feedback top-k); cycles count from 1
    keep_ratio: float = 0.15
    client_compression_from: int = 3
    edge_compression_from: int = 4
    dense_client_uploads: bool = False  # control: plan priced as compressed, clients upload dense

    # threat model
    byzantine_fraction: float = 0.0
    client_attack: str = "none"
    alie_z: float = 0.0                 # 0 uses the z_max of Baruch et al.
    edge_attack: str = "none"
    compromised_edges: int = 1          # the largest edges by data

    def __post_init__(self) -> None:
        choices = {"method": METHODS, "dataset": DATASETS, "model": MODELS, "topology": TOPOLOGY_FILES,
                   "client_attack": CLIENT_ATTACKS, "edge_attack": EDGE_ATTACKS, "partition": ("shards", "dirichlet")}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; choose from {sorted(allowed)}")

    @property
    def rounds(self) -> int:
        """Flower rounds: one per edge round."""
        return self.cycles * self.edge_rounds

    @property
    def dense_clients(self) -> bool:
        return self.client_compression_from >= NEVER

    def replace(self, **changes) -> "ExperimentConfig":
        return dataclasses.replace(self, **changes)


CIFAR10 = dict(dataset="cifar10", model="mobilenetv2", shards_per_client=48, lr=0.01, momentum=0.9, augment=True)
