"""The edge servers and the cloud, simulated as one Flower strategy.

Each Flower round is one edge round: every client trains from its edge model (from the cloud model
in a cycle's first round) and uploads, possibly compressed; each edge aggregates its clients. After
``edge_rounds`` rounds a cycle ends: the edges upload to the cloud, possibly compressed, and the
cloud aggregates them. Uploads are processed in client order, so a run is repeatable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import flwr as fl
import numpy as np
from flwr.common import FitIns, GetPropertiesIns, ndarrays_to_parameters, parameters_to_ndarrays

from . import attacks
from .aggregation import cloud_aggregate
from .compression import compress_update
from .config import ExperimentConfig
from .methods import METHODS
from .planner import Plan
from .topology import LinkCosts
from .weights import Weights, flatten

EvaluateFn = Callable[[Weights], tuple[float, float]]  # weights -> (loss, accuracy)


@dataclass
class History:
    """Per-cycle record of a run. Costs are in the units of Section III-D."""

    accuracy: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    payload_bytes: list[int] = field(default_factory=list)        # model bytes uploaded in the cycle
    cost: list[float] = field(default_factory=list)                 # communication cost of the cycle
    cumulative_cost: list[float] = field(default_factory=list)      # including the setup upload
    dropped_edge_uploads: int = 0                                    # non-finite uploads the cloud dropped


class HierarchicalFL(fl.server.strategy.Strategy):
    def __init__(self, cfg: ExperimentConfig, plan: Plan, costs: LinkCosts, initial: Weights, model_bytes: int,
                 dense_layers: set[int], byzantine: set[int], setup_cost: float, evaluate_fn: EvaluateFn):
        self.cfg, self.method = cfg, METHODS[cfg.method]
        self.plan, self.costs, self.model_bytes = plan, costs, model_bytes
        self.dense_layers, self.byzantine, self.evaluate_fn = dense_layers, byzantine, evaluate_fn
        self.global_model: Weights = initial
        self.edge_models: dict[int, Weights] = {}
        self.client_residuals: dict[int, Weights] = {}
        self.edge_residuals: dict[int, Weights] = {}
        self.cycle = 0           # completed cycles
        self.edge_round = 0      # completed edge rounds in the current cycle
        self.log_el: float | None = None             # FedAegis: log of the pooled mean exp(beta * loss)
        self.previous_update: np.ndarray | None = None  # ROP: the last cloud update
        self.node_of_cid: dict[str, int] = {}
        self.history = History()
        self.total_cost = setup_cost
        self.cycle_bytes, self.cycle_cost = 0, 0.0

    # ------------------------------------------------------------------ Flower interface

    def initialize_parameters(self, client_manager):
        return ndarrays_to_parameters(self.global_model)

    def configure_fit(self, server_round, parameters, client_manager):
        n = self.cfg.num_clients
        clients = client_manager.sample(num_clients=n, min_num_clients=n)
        config = {"round": server_round, "epochs": self.cfg.local_epochs, "lr": self.cfg.lr,
                  "momentum": self.cfg.momentum}
        if self.method.dro_beta > 0:
            config.update(dro_beta=self.method.dro_beta, dro_qmin=self.method.dro_q_range[0],
                          dro_qmax=self.method.dro_q_range[1])
            if self.log_el is not None:
                config["dro_log_el"] = self.log_el
        return [(c, FitIns(ndarrays_to_parameters(self._start_model(self._node(c))), config)) for c in clients]

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            raise RuntimeError(f"{len(failures)} client(s) failed in round {server_round}: {failures[0]!r}")
        uploads = sorted(((int(r.metrics["node"]), parameters_to_ndarrays(r.parameters), int(r.num_examples))
                          for _, r in results), key=lambda u: u[0])
        self._update_log_el([r.metrics for _, r in results])
        nodes = [u[0] for u in uploads]
        weights = self._colluding_attack(nodes, [u[1] for u in uploads], [u[2] for u in uploads], server_round)

        by_edge: dict[int, tuple[list[Weights], list[int]]] = defaultdict(lambda: ([], []))
        for node, w, (_, _, size) in zip(nodes, weights, uploads):
            edge = self.plan.edge_of[node]
            w, payload = self._client_upload(node, edge, w)
            self._charge(self.costs.client_edge[(node, edge)], payload)
            by_edge[edge][0].append(w)
            by_edge[edge][1].append(size)
        for edge, (ws, sizes) in by_edge.items():
            self.edge_models[edge] = self.method.edge(ws, sizes, reference=self._edge_reference(edge),
                                                      seed=self._bucket_seed(server_round, edge))
        self.edge_round += 1
        if self.edge_round == self.cfg.edge_rounds:
            self._end_cycle()
        return ndarrays_to_parameters(self.global_model), {}

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        """Test the cloud model once per cycle, right after the cloud aggregation."""
        if self.edge_round != 0 or len(self.history.accuracy) == self.cycle:
            return None
        loss, accuracy = self.evaluate_fn(self.global_model)
        h = self.history
        h.accuracy.append(accuracy)
        h.loss.append(loss)
        print(f"cycle {self.cycle:3d}/{self.cfg.cycles}  accuracy {accuracy:.4f}  loss {loss:.4f}  "
              f"cumulative cost {h.cumulative_cost[-1]:.4f}", flush=True)
        return loss, {"accuracy": accuracy}

    # ------------------------------------------------------------------ one round

    def _node(self, client) -> int:
        """The partition id of a Flower client, asked once and then cached."""
        if client.cid not in self.node_of_cid:
            props = client.get_properties(GetPropertiesIns(config={}), timeout=None, group_id=None)
            self.node_of_cid[client.cid] = int(props.properties["node"])
        return self.node_of_cid[client.cid]

    def _start_model(self, node: int) -> Weights:
        return self.global_model if self.edge_round == 0 else self.edge_models[self.plan.edge_of[node]]

    def _edge_reference(self, edge: int) -> Weights:
        """The model the edge's clients started this round from."""
        return self.global_model if self.edge_round == 0 else self.edge_models[edge]

    def _bucket_seed(self, server_round: int, edge: int) -> int:
        return (self.cfg.seed * 1_000_003 + server_round * 101 + edge) % 2 ** 32

    def _compresses(self, tier: str) -> bool:
        """Whether this tier compresses in the current cycle (cycles count from 1)."""
        cfg = self.cfg
        if cfg.keep_ratio >= 1.0 or (tier == "client" and cfg.dense_client_uploads):
            return False
        start = cfg.client_compression_from if tier == "client" else cfg.edge_compression_from
        return self.cycle + 1 >= start

    def _client_upload(self, node: int, edge: int, weights: Weights) -> tuple[Weights, int]:
        """What the edge receives from a client, and its size in bytes."""
        if not self._compresses("client"):
            return weights, self.model_bytes
        c = compress_update(self._edge_reference(edge), weights, self.cfg.keep_ratio,
                            self.client_residuals.get(node), self.dense_layers)
        self.client_residuals[node] = c.residuals
        return c.weights, c.payload_bytes

    def _charge(self, dense_cost: float, payload_bytes: int) -> None:
        if payload_bytes > 0:
            self.cycle_bytes += payload_bytes
            self.cycle_cost += dense_cost * payload_bytes / self.model_bytes

    def _update_log_el(self, metrics: list[dict]) -> None:
        """FedAegis: EL for the next round is the mean of exp(beta * loss) over all samples of this round."""
        pairs = [(float(m["dro_lse"]), int(m["dro_count"])) for m in metrics
                 if "dro_lse" in m and int(m.get("dro_count", 0)) > 0 and np.isfinite(float(m["dro_lse"]))]
        if pairs:
            lses = np.array([lse for lse, _ in pairs], dtype=np.float64)
            top = float(lses.max())
            self.log_el = top + float(np.log(np.exp(lses - top).sum())) - float(np.log(sum(c for _, c in pairs)))

    # ------------------------------------------------------------------ attacks

    def _colluding_attack(self, nodes: list[int], weights: list[Weights], sizes: list[int],
                          server_round: int) -> list[Weights]:
        """Replace the uploads of colluding Byzantine clients, edge by edge, before compression."""
        attack = self.cfg.client_attack
        bad = [n in self.byzantine for n in nodes]
        if attack not in attacks.COLLUDING_ATTACKS or not any(bad):
            return weights
        z = self.cfg.alie_z or attacks.alie_default_shift(len(nodes), sum(bad))
        out = list(weights)
        for edge in self.plan.edges:
            idx = [i for i, n in enumerate(nodes) if self.plan.edge_of[n] == edge]
            if not any(bad[i] for i in idx):
                continue
            ups = [weights[i] for i in idx]
            if attack == "alie":
                crafted = attacks.alie_upload(ups, z)
            elif attack in ("minmax", "minsum"):
                crafted = attacks.minmax_upload(ups, attack)
            else:
                ref, sz, seed = self._edge_reference(edge), [sizes[i] for i in idx], self._bucket_seed(server_round, edge)
                rule = lambda cand: self.method.edge(cand, sz, reference=ref, seed=seed)  # noqa: E731
                crafted = attacks.tailored_client_upload(ups, [bad[i] for i in idx], ref, rule)
            for i in idx:
                if bad[i]:
                    out[i] = crafted
        return out

    def _edge_attack(self, uploads: list[Weights], sizes: list[int], encode) -> list[Weights]:
        """Compromised edges (the largest by data) replace their upload to the cloud."""
        mode, k = self.cfg.edge_attack, self.cfg.compromised_edges
        if mode == "none" or k <= 0:
            return uploads
        attacked = sorted(range(len(uploads)), key=lambda i: (-sizes[i], i))[:k]
        g = self.global_model
        rule = lambda cand: cloud_aggregate(self.method.cloud, cand, sizes, g)[0]  # noqa: E731
        if mode == "tailored":
            return attacks.tailored_edge_uploads(uploads, sizes, attacked, g, rule)
        if mode == "rop":
            return attacks.rop_edge_uploads(uploads, sizes, attacked, g, self.previous_update, rule, encode)
        out = list(uploads)
        for i in attacked:
            out[i] = attacks.flipped_edge_upload(uploads[i], g, 1.0 if mode == "flip" else 4.0)
        return out

    # ------------------------------------------------------------------ end of a cycle

    def _end_cycle(self) -> None:
        g = self.global_model
        compress = self._compresses("edge")
        uploads, sizes = [], []
        for e in self.plan.edges:
            w, payload = self.edge_models[e], self.model_bytes
            if compress:
                c = compress_update(g, w, self.cfg.keep_ratio, self.edge_residuals.get(e), self.dense_layers)
                w, payload, self.edge_residuals[e] = c.weights, c.payload_bytes, c.residuals
            uploads.append(w)
            sizes.append(self.plan.data[e])
            self._charge(self.costs.edge_cloud[e], payload)

        def encode(w: Weights) -> Weights:  # a forged upload goes through the same encoding, without residual
            return compress_update(g, w, self.cfg.keep_ratio, None, self.dense_layers).weights if compress else w

        uploads = self._edge_attack(uploads, sizes, encode)
        new_global, dropped = cloud_aggregate(self.method.cloud, uploads, sizes, g)
        if self.cfg.edge_attack == "rop":
            self.previous_update = flatten(new_global) - flatten(g)
        self.global_model = new_global

        h = self.history
        self.total_cost += self.cycle_cost
        h.payload_bytes.append(self.cycle_bytes)
        h.cost.append(self.cycle_cost)
        h.cumulative_cost.append(self.total_cost)
        h.dropped_edge_uploads += dropped
        self.cycle_bytes, self.cycle_cost = 0, 0.0
        self.cycle += 1
        self.edge_round = 0
