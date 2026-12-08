"""Datasets and non-IID client partitions (Section VII-A)."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetInfo:
    num_classes: int
    in_channels: int


DATASETS = {"fmnist": DatasetInfo(10, 1), "cifar10": DatasetInfo(10, 3)}

_CIFAR_MEAN, _CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def default_root() -> str:
    return os.environ.get("ROSEHFL_DATA_DIR", os.path.join(os.getcwd(), "data"))


def _load(name: str, root: str, train: bool, augment: bool) -> Dataset:
    if name == "fmnist":
        return datasets.FashionMNIST(root, train=train, download=True, transform=transforms.ToTensor())
    steps = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if (train and augment) else []
    steps += [transforms.ToTensor(), transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD)]
    return datasets.CIFAR10(root, train=train, download=True, transform=transforms.Compose(steps))


_CACHE: dict[tuple, Dataset] = {}


class LazyDataset(Dataset):
    """A torchvision dataset that is loaded once per process and pickles as its four arguments.

    Flower's simulation pickles each client to a Ray worker; this keeps that payload small.
    """

    def __init__(self, name: str, root: str, train: bool, augment: bool = False):
        self.args = (name, root, bool(train), bool(augment))

    @property
    def data(self) -> Dataset:
        if self.args not in _CACHE:
            _CACHE[self.args] = _load(*self.args)
        return _CACHE[self.args]

    def __getstate__(self):
        return {"args": self.args}

    def __setstate__(self, state):
        self.args = state["args"]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    @property
    def targets(self) -> np.ndarray:
        t = self.data.targets
        return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


def shard_partition(labels: np.ndarray, num_clients: int, shard_size: int, shards_per_client: int,
                    classes_per_client: int, seed: int) -> dict[int, list[int]]:
    """Shard partition of ShapeFL: each class is cut into shards of ``shard_size`` samples and each
    client receives ``shards_per_client`` shards drawn from ``classes_per_client`` classes."""
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(labels))
    class_indices = {c: np.where(labels == c)[0].tolist() for c in range(num_classes)}
    for c in range(num_classes):
        rng.shuffle(class_indices[c])
    shards = {c: [class_indices[c][i * shard_size:(i + 1) * shard_size]
                  for i in range(len(class_indices[c]) // shard_size)] for c in range(num_classes)}

    wanted_per_class = max(1, shards_per_client // max(classes_per_client, 1))
    supply = sum(len(s) for s in shards.values())
    # With scarce shards, prefer the classes with the most shards left so later clients are not starved.
    balanced = supply < 2.0 * max(num_clients * shards_per_client, 1)

    partitions: dict[int, list[int]] = {n: [] for n in range(num_clients)}
    short = 0
    for n in range(num_clients):
        non_empty = [c for c in range(num_classes) if shards[c]]
        sufficient = [c for c in non_empty if len(shards[c]) >= wanted_per_class]
        pool = sufficient if len(sufficient) >= classes_per_client else non_empty
        if not pool:
            raise RuntimeError(f"shard pool exhausted at client {n}: reduce clients or shards per client")
        if len(pool) < classes_per_client:
            chosen = pool
        elif balanced:
            chosen = sorted(pool, key=lambda c: (-len(shards[c]), rng.random()))[:classes_per_client]
        else:
            chosen = rng.choice(pool, classes_per_client, replace=False)
        base, extra = divmod(shards_per_client, len(chosen))
        granted = 0
        for i, c in enumerate(chosen):
            for _ in range(base + (1 if i < extra else 0)):
                if shards[c]:
                    partitions[n].extend(shards[c].pop())
                    granted += 1
        short += granted < shards_per_client
    if short:
        warnings.warn(f"{short} of {num_clients} clients received fewer than {shards_per_client} shards", stacklevel=2)
    return partitions


def dirichlet_partition(labels: np.ndarray, num_clients: int, samples_per_client: int, alpha: float,
                        seed: int) -> dict[int, list[int]]:
    """Label-skewed partition: each client's class mix is drawn from Dir(alpha); all clients hold
    ``samples_per_client`` samples (the same budget as the shard partition)."""
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    pools = {c: rng.permutation(np.where(labels == c)[0]).tolist() for c in range(num_classes)}
    partitions: dict[int, list[int]] = {}
    for n in range(num_clients):
        available = np.array([len(pools[c]) for c in range(num_classes)], dtype=np.float64)
        mix = rng.dirichlet(np.full(num_classes, alpha)) * (available > 0)
        counts = rng.multinomial(samples_per_client, mix / mix.sum())
        chosen: list[int] = []
        for c in range(num_classes):
            take = min(int(counts[c]), len(pools[c]))
            chosen.extend(pools[c][:take])
            del pools[c][:take]
        partitions[n] = chosen
    return partitions
