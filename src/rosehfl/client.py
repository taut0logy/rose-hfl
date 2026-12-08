"""Flower client: local SGD on one partition, plus the non-colluding Byzantine attacks."""

from __future__ import annotations

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from . import attacks
from .data import DATASETS
from .models import build_model, get_weights, set_weights


def round_seed(seed: int, node: int, server_round: int) -> int:
    """Seed for one client's local training in one round: same run, same batches."""
    return int(np.random.SeedSequence([seed, node, server_round]).generate_state(1)[0])


def dro_loss(per_sample: torch.Tensor, beta: float, log_el: float | None, log_qmin: float,
             log_qmax: float) -> tuple[torch.Tensor, float]:
    """FedAegis loss: mean_k q_k L_k with q_k = clip(exp(beta L_k) / EL, qmin, qmax), q not differentiated.

    Works in log space. Returns the loss and log sum_k exp(beta L_k) over the batch, which the server
    pools into the next round's EL. Before the first EL is known the loss is the plain mean.
    """
    with torch.no_grad():
        scaled = beta * per_sample.detach().double()
        batch_lse = float(torch.logsumexp(scaled, dim=0).item())
    if log_el is None:
        return per_sample.mean(), batch_lse
    with torch.no_grad():
        q = torch.exp(torch.clamp(scaled - log_el, log_qmin, log_qmax)).to(per_sample.dtype)
    return (q * per_sample).mean(), batch_lse


class HFLClient(fl.client.NumPyClient):
    def __init__(self, node: int, model: nn.Module, train_set: Dataset, batch_size: int, device: str,
                 attack: str, seed: int):
        self.node, self.model, self.train_set = node, model, train_set
        self.batch_size, self.device, self.attack, self.seed = batch_size, device, attack, seed

    def get_properties(self, config):
        return {"node": self.node}

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        seed = round_seed(self.seed, self.node, int(config["round"]))
        torch.manual_seed(seed)  # data augmentation draws from the global generator
        loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        beta = float(config.get("dro_beta", 0.0))
        log_el = float(config["dro_log_el"]) if "dro_log_el" in config else None
        log_qmin, log_qmax = np.log(float(config.get("dro_qmin", 0.6))), np.log(float(config.get("dro_qmax", 6.0)))
        dro_lse, dro_count = -np.inf, 0

        self.model.to(self.device).train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=float(config["lr"]), momentum=float(config["momentum"]))
        for _ in range(int(config["epochs"])):
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                out = self.model(x)
                if beta > 0:
                    per_sample = nn.functional.cross_entropy(out, y, reduction="none")
                    loss, batch_lse = dro_loss(per_sample, beta, log_el, log_qmin, log_qmax)
                    dro_lse = float(np.logaddexp(dro_lse, batch_lse))
                    dro_count += int(per_sample.numel())
                else:
                    loss = nn.functional.cross_entropy(out, y)
                loss.backward()
                optimizer.step()

        weights = get_weights(self.model)
        if self.attack == "sign_flip":
            weights = attacks.sign_flip(weights)
        elif self.attack == "update_flip":
            weights = attacks.update_flip(weights, parameters)
        metrics = {"node": self.node}
        if beta > 0 and dro_count > 0:
            metrics.update(dro_lse=dro_lse, dro_count=dro_count)
        return weights, len(self.train_set), metrics


def make_client_fn(model_name: str, dataset: str, train_set: Dataset, partitions: dict[int, list[int]],
                   byzantine: set[int], attack: str, batch_size: int, device: str, seed: int):
    """Flower ``client_fn``. Byzantine clients run ``attack`` only if it is a non-colluding one;
    colluding attacks are crafted by the server, where all uploads of an edge meet."""
    info = DATASETS[dataset]
    own_attack = attack if attack in ("sign_flip", "update_flip") else "none"

    def client_fn(context) -> fl.client.Client:
        node = int(context.node_config["partition-id"])
        return HFLClient(node, build_model(model_name, info.num_classes, info.in_channels),
                         Subset(train_set, partitions[node]), batch_size, device,
                         own_attack if node in byzantine else "none", seed).to_client()

    return client_fn
