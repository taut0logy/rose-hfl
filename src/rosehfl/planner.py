"""Cost First edge selection and client assignment (Section III-B).

An exact mixed-integer program picks the edge servers x_e and the assignment y_ne that minimise

    kappa_c * sum_{n,e} c_ne y_ne  +  sum_e c_e x_e

subject to: every client is assigned to exactly one edge, only to an opened edge, and an edge
serves at most B_e clients. With compressed uploads each tier's link price is scaled by that
tier's payload ratio (payload-aware planning, E-CCM).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pulp

from .topology import LinkCosts


@dataclass(frozen=True)
class Plan:
    edges: tuple[int, ...]               # opened edge servers, sorted
    members: dict[int, tuple[int, ...]]  # edge -> its clients, sorted
    edge_of: dict[int, int]              # client -> its edge
    data: dict[int, int]                 # edge -> number of training samples it aggregates


def default_capacity(num_clients: int) -> int:
    """B_e = max(3, ceil(N / 3))."""
    return max(3, math.ceil(num_clients / 3))


def priced_costs(costs: LinkCosts, client_ratio: float, edge_ratio: float) -> LinkCosts:
    """Link costs with each tier scaled by the payload ratio of the uploads it carries."""
    return LinkCosts({k: v * client_ratio for k, v in costs.client_edge.items()},
                     {k: v * edge_ratio for k, v in costs.edge_cloud.items()})


def plan_cost_first(costs: LinkCosts, data_sizes: dict[int, int], edge_rounds: int, capacity: int) -> Plan:
    """Solve the Cost First program exactly with CBC. Every client is a candidate edge."""
    clients = sorted(data_sizes)
    problem = pulp.LpProblem("cost_first_exact", pulp.LpMinimize)
    x = {e: pulp.LpVariable(f"x_{e}", cat="Binary") for e in clients}
    y = {(n, e): pulp.LpVariable(f"y_{n}_{e}", cat="Binary") for n in clients for e in clients}

    problem += (pulp.lpSum(edge_rounds * costs.client_edge[(n, e)] * y[(n, e)] for n in clients for e in clients)
                + pulp.lpSum(costs.edge_cloud[e] * x[e] for e in clients))
    for n in clients:
        problem += pulp.lpSum(y[(n, e)] for e in clients) == 1
    for n in clients:
        for e in clients:
            problem += y[(n, e)] <= x[e]
    for e in clients:
        problem += pulp.lpSum(y[(n, e)] for n in clients) <= capacity

    status = problem.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Cost First program not solved to optimality: {pulp.LpStatus[status]}")

    edge_of = {n: next(e for e in clients if pulp.value(y[(n, e)]) > 0.5) for n in clients}
    edges = tuple(sorted({e for e in clients if pulp.value(x[e]) > 0.5}))
    members = {e: tuple(n for n in clients if edge_of[n] == e) for e in edges}
    data = {e: sum(data_sizes[n] for n in members[e]) for e in edges}
    return Plan(edges, members, edge_of, data)


def plan_cost(plan: Plan, costs: LinkCosts, edge_rounds: int) -> float:
    """Dense cost of one cycle under ``plan``: kappa_c client uploads per client plus one upload per edge."""
    client_tier = sum(costs.client_edge[(n, e)] for e in plan.edges for n in plan.members[e])
    return edge_rounds * client_tier + sum(costs.edge_cloud[e] for e in plan.edges)
