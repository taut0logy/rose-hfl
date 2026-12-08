"""Network topologies and link costs (Sections II-D and VII-A).

Clients are placed on nodes of a Topology Zoo graph (Knight et al., 2011). Every client can serve
as an edge server. Sending one dense model over a client-edge link costs 0.002 * d * S_m and over
an edge-cloud link 0.02 * d * S_m, where d is the shortest-path distance in km and S_m the model
size in GB (the cost model of ShapeFL). The cloud sits in Seattle.
"""

from __future__ import annotations

import heapq
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOPOLOGY_FILES = {
    "geant2010": "Geant2010.graphml",
    "tinet": "Tinet.graphml",
    "uunet": "Uunet.graphml",
    "viatel": "VtlWavenet2011.graphml",
}
CLOUD_LAT_LON = (47.6062, -122.3321)
CLIENT_EDGE_PRICE = 0.002   # per km per GB
EDGE_CLOUD_PRICE = 0.02     # per km per GB
PLACEMENT_SEED = 123        # fixed, so every method and seed sees the same network

_GRAPHML_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}
_INVALID_LABELS = {"", "none", "null"}


@dataclass(frozen=True)
class LinkCosts:
    """Cost of one dense model over each link: ``client_edge[(n, e)]`` and ``edge_cloud[e]``."""

    client_edge: dict[tuple[int, int], float]
    edge_cloud: dict[int, float]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _float_or_none(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def load_graph(name: str) -> tuple[list[tuple[float, float]], list[tuple[int, int, float]]]:
    """Node coordinates and great-circle-weighted links of a Topology Zoo graph.

    Nodes without a label or coordinates are dropped, then nodes left without links.
    """
    path = Path(__file__).parent / "topologies" / TOPOLOGY_FILES[name]
    root = ET.parse(path).getroot()
    keys = {k.attrib["id"]: (k.attrib.get("for"), k.attrib.get("attr.name"))
            for k in root.findall("g:key", _GRAPHML_NS)}
    graph = root.find("g:graph", _GRAPHML_NS)

    coords: list[tuple[float, float]] = []
    index: dict[str, int] = {}
    for node in graph.findall("g:node", _GRAPHML_NS):
        data = {keys[d.attrib["key"]][1]: (d.text or "").strip()
                for d in node.findall("g:data", _GRAPHML_NS)
                if d.attrib["key"] in keys and keys[d.attrib["key"]][0] == "node"}
        lat, lon = _float_or_none(data.get("Latitude")), _float_or_none(data.get("Longitude"))
        if (data.get("label") or "").strip().lower() in _INVALID_LABELS or lat is None or lon is None:
            continue
        index[node.attrib["id"]] = len(coords)
        coords.append((lat, lon))

    links: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for edge in graph.findall("g:edge", _GRAPHML_NS):
        u, v = index.get(edge.attrib.get("source")), index.get(edge.attrib.get("target"))
        if u is None or v is None or u == v or (min(u, v), max(u, v)) in seen:
            continue
        seen.add((min(u, v), max(u, v)))
        links.append((u, v, haversine_km(*coords[u], *coords[v])))

    connected = sorted({u for u, _, _ in links} | {v for _, v, _ in links})
    if links and len(connected) < len(coords):
        remap = {old: new for new, old in enumerate(connected)}
        coords = [coords[i] for i in connected]
        links = [(remap[u], remap[v], w) for u, v, w in links]
    return coords, links


def shortest_paths(num_nodes: int, links: list[tuple[int, int, float]]) -> dict[tuple[int, int], float]:
    """All-pairs shortest path lengths (Dijkstra from every node)."""
    adjacency: dict[int, list[tuple[int, float]]] = {i: [] for i in range(num_nodes)}
    for u, v, w in links:
        adjacency[u].append((v, w))
        adjacency[v].append((u, w))
    paths: dict[tuple[int, int], float] = {}
    for source in range(num_nodes):
        dist = [math.inf] * num_nodes
        dist[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            d, u = heapq.heappop(queue)
            if d > dist[u]:
                continue
            for v, w in adjacency[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    heapq.heappush(queue, (d + w, v))
        paths.update({(source, t): d for t, d in enumerate(dist) if d < math.inf})
    return paths


def link_costs(name: str, num_clients: int, model_bytes: int, seed: int = PLACEMENT_SEED) -> LinkCosts:
    """Place ``num_clients`` clients on random graph nodes and price every client-edge and edge-cloud link."""
    coords, links = load_graph(name)
    if num_clients > len(coords):
        raise ValueError(f"topology '{name}' has {len(coords)} usable nodes; cannot place {num_clients} clients")
    paths = shortest_paths(len(coords), links)
    size_gb = model_bytes / 1024 ** 3
    placed = sorted(np.random.default_rng(seed).choice(len(coords), size=num_clients, replace=False).tolist())

    client_edge = {}
    for n, node in enumerate(placed):
        for e, edge in enumerate(placed):
            distance = paths.get((node, edge))
            if distance is None:  # disconnected component: fall back to the great-circle distance
                distance = haversine_km(*coords[node], *coords[edge])
            client_edge[(n, e)] = CLIENT_EDGE_PRICE * distance * size_gb
    edge_cloud = {e: EDGE_CLOUD_PRICE * haversine_km(*coords[node], *CLOUD_LAT_LON) * size_gb
                  for e, node in enumerate(placed)}
    return LinkCosts(client_edge, edge_cloud)
