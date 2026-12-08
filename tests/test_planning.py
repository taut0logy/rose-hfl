from rosehfl.planner import default_capacity, plan_cost, plan_cost_first, priced_costs
from rosehfl.topology import link_costs

MODEL_BYTES = 246_824


def test_link_costs_are_deterministic_and_zero_on_the_diagonal():
    a, b = link_costs("geant2010", 30, MODEL_BYTES), link_costs("geant2010", 30, MODEL_BYTES)
    assert a == b
    assert all(a.client_edge[(n, n)] == 0.0 for n in range(30))
    assert all(v > 0 for v in a.edge_cloud.values())


def test_plan_assigns_every_client_within_capacity():
    costs = link_costs("tinet", 30, MODEL_BYTES)
    sizes = {n: 180 for n in range(30)}
    plan = plan_cost_first(costs, sizes, edge_rounds=10, capacity=default_capacity(30))
    assert sorted(plan.edge_of) == list(range(30))
    assert all(len(m) <= 10 for m in plan.members.values())
    assert sum(plan.data.values()) == 30 * 180
    assert all(plan.edge_of[n] == e for e, m in plan.members.items() for n in m)


def test_plan_is_optimal_against_a_single_edge():
    costs = link_costs("geant2010", 9, MODEL_BYTES)
    sizes = {n: 1 for n in range(9)}
    plan = plan_cost_first(costs, sizes, edge_rounds=10, capacity=9)
    for e in range(9):
        single = sum(10 * costs.client_edge[(n, e)] for n in range(9)) + costs.edge_cloud[e]
        assert plan_cost(plan, costs, 10) <= single + 1e-12


def test_pricing_scales_each_tier():
    costs = link_costs("geant2010", 30, MODEL_BYTES)
    priced = priced_costs(costs, 0.5, 0.25)
    assert priced.client_edge[(0, 1)] == costs.client_edge[(0, 1)] * 0.5
    assert priced.edge_cloud[3] == costs.edge_cloud[3] * 0.25
