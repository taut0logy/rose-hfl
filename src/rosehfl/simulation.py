"""Set up and run one experiment in Flower's simulation engine."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader

from .attacks import select_byzantine_clients
from .client import make_client_fn
from .compression import dense_bytes, payload_ratio
from .config import ExperimentConfig
from .data import DATASETS, LazyDataset, default_root, dirichlet_partition, shard_partition
from .models import build_model, get_weights, set_weights, uncompressed_layers
from .planner import Plan, default_capacity, plan_cost_first, priced_costs
from .server import HierarchicalFL
from .topology import LinkCosts, link_costs

LABEL_COUNT_BYTES = 4  # the setup upload: one int32 label count per class and client


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_evaluate_fn(cfg: ExperimentConfig, test_set, device: str):
    info = DATASETS[cfg.dataset]
    loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False)
    model = build_model(cfg.model, info.num_classes, info.in_channels)

    def evaluate(weights) -> tuple[float, float]:
        set_weights(model, weights)
        model.to(device).eval()
        loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss += torch.nn.functional.cross_entropy(out, y).item() * y.size(0)
                correct += (out.argmax(dim=1) == y).sum().item()
                total += y.size(0)
        return loss / total, correct / total

    return evaluate


def plan_network(cfg: ExperimentConfig, initial, dense_layers: set[int],
                 data_sizes: dict[int, int]) -> tuple[Plan, LinkCosts, float]:
    """Link costs, the Cost First plan and the cost of the one-off setup upload (label counts to the cloud)."""
    model_bytes = dense_bytes(initial)
    costs = link_costs(cfg.topology, cfg.num_clients, model_bytes)
    # Payload-aware planning: price each tier at the payload ratio of the uploads it will mostly carry.
    ratio = payload_ratio(initial, cfg.keep_ratio, dense_layers) if cfg.keep_ratio < 1.0 else 1.0
    client_ratio = ratio if cfg.client_compression_from <= cfg.cycles else 1.0
    edge_ratio = ratio if cfg.edge_compression_from <= cfg.cycles else 1.0
    plan = plan_cost_first(priced_costs(costs, client_ratio, edge_ratio), data_sizes, cfg.edge_rounds,
                           default_capacity(cfg.num_clients))
    num_classes = DATASETS[cfg.dataset].num_classes
    setup_cost = sum(costs.edge_cloud[n] * LABEL_COUNT_BYTES * num_classes / model_bytes for n in data_sizes)
    return plan, costs, setup_cost


def build_strategy(cfg: ExperimentConfig, data_root: str, device: str):
    """Everything the run needs, in a fixed order: the seed, the initial model, the data, the
    Byzantine clients, the link costs and the plan. Returns the strategy and the client_fn."""
    seed_everything(cfg.seed)
    info = DATASETS[cfg.dataset]
    model = build_model(cfg.model, info.num_classes, info.in_channels)
    initial = get_weights(model)

    train_set = LazyDataset(cfg.dataset, data_root, train=True, augment=cfg.augment)
    test_set = LazyDataset(cfg.dataset, data_root, train=False)
    labels = train_set.targets
    if cfg.partition == "dirichlet":
        partitions = dirichlet_partition(labels, cfg.num_clients, cfg.shard_size * cfg.shards_per_client,
                                         cfg.dirichlet_alpha, cfg.seed)
    else:
        partitions = shard_partition(labels, cfg.num_clients, cfg.shard_size, cfg.shards_per_client,
                                     cfg.classes_per_client, cfg.seed)
    byzantine = set(select_byzantine_clients(cfg.num_clients, cfg.byzantine_fraction, cfg.seed))

    dense_layers = uncompressed_layers(model)
    data_sizes = {n: len(p) for n, p in partitions.items()}
    plan, costs, setup_cost = plan_network(cfg, initial, dense_layers, data_sizes)
    strategy = HierarchicalFL(cfg, plan, costs, initial, dense_bytes(initial), dense_layers, byzantine, setup_cost,
                              make_evaluate_fn(cfg, test_set, device))
    client_fn = make_client_fn(cfg.model, cfg.dataset, train_set, partitions, byzantine, cfg.client_attack,
                               cfg.batch_size, device, cfg.seed)
    return strategy, client_fn


def run(cfg: ExperimentConfig, out_dir: str | Path | None = None, data_root: str | None = None,
        device: str | None = None, client_cpus: float = 1.0, client_gpus: float = 0.5,
        ray_object_store_mb: int | None = None) -> dict:
    """Run one experiment and return (and optionally save) its per-cycle history."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    strategy, client_fn = build_strategy(cfg, data_root or default_root(), device)
    resources = {"num_cpus": client_cpus, **({"num_gpus": client_gpus} if device.startswith("cuda") else {})}
    ray_args = {"include_dashboard": False, "ignore_reinit_error": True}
    if ray_object_store_mb:
        ray_args["object_store_memory"] = ray_object_store_mb * 1024 * 1024

    start = time.time()
    fl.simulation.start_simulation(client_fn=client_fn, num_clients=cfg.num_clients,
                                   config=fl.server.ServerConfig(num_rounds=cfg.rounds), strategy=strategy,
                                   client_resources=resources, ray_init_args=ray_args)
    plan = strategy.plan
    result = {
        "config": dataclasses.asdict(cfg),
        "plan": {"edges": list(plan.edges), "members": {str(e): list(m) for e, m in plan.members.items()}},
        "byzantine_clients": sorted(strategy.byzantine),
        "seconds": round(time.time() - start, 1),
        **dataclasses.asdict(strategy.history),
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=1))
    return result
