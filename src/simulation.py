"""Reproducible synthetic building-clearance routing experiment.

This module deliberately contains no empirical building data.  It constructs
three labelled synthetic graphs, creates two deterministic plans for each team
count, and evaluates them with paired Monte Carlo draws.  The stochastic model
is a transparent stress-test model, not a calibrated prediction of emergency
response times.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Iterable, Sequence

import numpy as np


BASE_WALK_SPEED_MPS = 1.25
ROOM_TIME_INTERCEPT_S = 30.0
ROOM_TIME_PER_M2_S = 1.10
ROOM_NOISE_CV = 0.30
FACILITY_SERVICE_CV = 0.12
FACILITY_MOBILITY_CV = 0.10
TEAM_SPEED_CV = 0.08


@dataclass(frozen=True)
class Node:
    id: str
    x_m: float
    y_m: float
    kind: str
    area_m2: float = 0.0

    @property
    def expected_service_s(self) -> float:
        if self.kind != "room":
            return 0.0
        return ROOM_TIME_INTERCEPT_S + ROOM_TIME_PER_M2_S * self.area_m2


@dataclass(frozen=True)
class Edge:
    u: str
    v: str
    length_m: float


@dataclass
class Layout:
    name: str
    description: str
    nodes: list[Node]
    edges: list[Edge]
    depot_id: str

    def __post_init__(self) -> None:
        self.node_index = {node.id: i for i, node in enumerate(self.nodes)}
        if len(self.node_index) != len(self.nodes):
            raise ValueError(f"Duplicate node identifier in {self.name}")
        if self.depot_id not in self.node_index:
            raise ValueError(f"Missing depot in {self.name}")
        self.room_ids = [node.id for node in self.nodes if node.kind == "room"]
        self.room_index = {room_id: i for i, room_id in enumerate(self.room_ids)}
        self.coordinates = np.array(
            [[self.node(room_id).x_m, self.node(room_id).y_m] for room_id in self.room_ids],
            dtype=float,
        )
        self.expected_service = np.array(
            [self.node(room_id).expected_service_s for room_id in self.room_ids], dtype=float
        )
        self._adjacency = self._make_adjacency()
        self.metric = self._room_metric()
        self._validate()

    def node(self, node_id: str) -> Node:
        return self.nodes[self.node_index[node_id]]

    def _make_adjacency(self) -> dict[str, list[tuple[str, float]]]:
        adjacency = {node.id: [] for node in self.nodes}
        seen: set[tuple[str, str]] = set()
        for edge in self.edges:
            if edge.u not in adjacency or edge.v not in adjacency:
                raise ValueError(f"Unknown edge endpoint in {self.name}: {edge}")
            if edge.u == edge.v or edge.length_m <= 0:
                raise ValueError(f"Invalid edge in {self.name}: {edge}")
            key = tuple(sorted((edge.u, edge.v)))
            if key in seen:
                raise ValueError(f"Duplicate undirected edge in {self.name}: {edge}")
            seen.add(key)
            adjacency[edge.u].append((edge.v, edge.length_m))
            adjacency[edge.v].append((edge.u, edge.length_m))
        return adjacency

    def _dijkstra(self, source: str) -> dict[str, float]:
        distance = {node.id: math.inf for node in self.nodes}
        distance[source] = 0.0
        queue: list[tuple[float, str]] = [(0.0, source)]
        while queue:
            current, node_id = heapq.heappop(queue)
            if current != distance[node_id]:
                continue
            for neighbor, length in self._adjacency[node_id]:
                candidate = current + length
                if candidate < distance[neighbor]:
                    distance[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        return distance

    def _room_metric(self) -> np.ndarray:
        relevant = [self.depot_id] + self.room_ids
        metric = np.empty((len(relevant), len(relevant)), dtype=float)
        for i, source in enumerate(relevant):
            distances = self._dijkstra(source)
            metric[i] = [distances[target] for target in relevant]
        return metric

    def distance(self, source: str, target: str) -> float:
        def metric_index(node_id: str) -> int:
            if node_id == self.depot_id:
                return 0
            return 1 + self.room_index[node_id]

        return float(self.metric[metric_index(source), metric_index(target)])

    def _validate(self) -> None:
        if not self.room_ids:
            raise ValueError(f"No rooms in {self.name}")
        if not np.all(np.isfinite(self.metric)):
            raise ValueError(f"Disconnected graph in {self.name}")
        if not np.allclose(self.metric, self.metric.T, atol=1e-10):
            raise ValueError(f"Asymmetric metric in {self.name}")


@dataclass(frozen=True)
class Plan:
    method: str
    layout: str
    k: int
    routes: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class MonteCarloInputs:
    service_seconds: np.ndarray
    facility_mobility: np.ndarray
    team_speed: np.ndarray


def _edge_length(nodes: dict[str, Node], u: str, v: str) -> float:
    a, b = nodes[u], nodes[v]
    return math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)


def _attach_room(
    nodes: list[Node], edges: list[Edge], room_id: str, x: float, y: float,
    corridor_id: str, area_m2: float, door_length_m: float = 2.0,
) -> None:
    nodes.append(Node(room_id, x, y, "room", area_m2))
    edges.append(Edge(corridor_id, room_id, door_length_m))


def make_grid_layout() -> Layout:
    """A 5-by-6 corridor grid whose geometry and topology mostly agree."""
    nodes: list[Node] = []
    edges: list[Edge] = []
    n_rows, n_cols = 5, 6
    spacing_x, spacing_y = 12.0, 10.0
    for row in range(n_rows):
        for col in range(n_cols):
            node_id = f"G_C{row:02d}_{col:02d}"
            nodes.append(Node(node_id, col * spacing_x, row * spacing_y, "corridor"))
    lookup = {node.id: node for node in nodes}
    for row in range(n_rows):
        for col in range(n_cols):
            current = f"G_C{row:02d}_{col:02d}"
            if col + 1 < n_cols:
                neighbor = f"G_C{row:02d}_{col + 1:02d}"
                edges.append(Edge(current, neighbor, _edge_length(lookup, current, neighbor)))
            if row + 1 < n_rows:
                neighbor = f"G_C{row + 1:02d}_{col:02d}"
                edges.append(Edge(current, neighbor, _edge_length(lookup, current, neighbor)))
    depot = "G_DEPOT"
    nodes.append(Node(depot, -6.0, 0.0, "depot"))
    edges.append(Edge(depot, "G_C00_00", 6.0))
    # A deterministic but heterogeneous area pattern avoids tying workload to a
    # single coordinate direction.
    for row in range(n_rows):
        for col in range(n_cols):
            area = 34.0 + float((17 * row + 23 * col + 11 * row * col) % 65)
            corridor = f"G_C{row:02d}_{col:02d}"
            room = f"G_R{row:02d}_{col:02d}"
            x = col * spacing_x + (1.2 if (row + col) % 2 == 0 else -1.2)
            y = row * spacing_y + (2.0 if row % 2 == 0 else -2.0)
            _attach_room(nodes, edges, room, x, y, corridor, area)
    return Layout(
        "grid",
        "Thirty rooms attached to a rectangular corridor mesh; Euclidean proximity closely matches graph distance.",
        nodes,
        edges,
        depot,
    )


def make_branched_layout() -> Layout:
    """A central spine with four unequal branches and heterogeneous rooms."""
    nodes: list[Node] = []
    edges: list[Edge] = []
    depot = "B_DEPOT"
    nodes.append(Node(depot, -8.0, 0.0, "depot"))
    # Six-node main spine.
    for j in range(6):
        nodes.append(Node(f"B_S{j:02d}", j * 12.0, 0.0, "corridor"))
    lookup = {node.id: node for node in nodes}
    edges.append(Edge(depot, "B_S00", 8.0))
    for j in range(5):
        u, v = f"B_S{j:02d}", f"B_S{j + 1:02d}"
        edges.append(Edge(u, v, _edge_length(lookup, u, v)))

    branch_specs = [
        ("NW", 1, -1.0, 5, 10.0),
        ("NE", 4, -1.0, 7, 9.0),
        ("SW", 2, 1.0, 8, 8.0),
        ("SE", 5, 1.0, 6, 11.0),
    ]
    for branch_idx, (label, spine_j, sign, length, step) in enumerate(branch_specs):
        previous = f"B_S{spine_j:02d}"
        base_x = spine_j * 12.0
        for depth in range(1, length + 1):
            # Slight diagonal drift makes the layout spatially plausible while
            # retaining a strict branch topology.
            x = base_x + (depth * 1.6 if label.endswith("E") else -depth * 1.3)
            y = sign * depth * step
            corridor = f"B_{label}C{depth:02d}"
            nodes.append(Node(corridor, x, y, "corridor"))
            edges.append(Edge(previous, corridor, math.hypot(x - next(n.x_m for n in nodes if n.id == previous), y - next(n.y_m for n in nodes if n.id == previous))))
            area = 32.0 + float((29 * branch_idx + 19 * depth + 7 * depth * depth) % 78)
            room = f"B_{label}R{depth:02d}"
            _attach_room(nodes, edges, room, x + (2.2 if branch_idx % 2 == 0 else -2.2), y, corridor, area)
            previous = corridor
    # Six rooms also open from the spine, yielding 32 rooms total.
    for j in range(6):
        area = 40.0 + float((31 * j + 13) % 62)
        _attach_room(nodes, edges, f"B_SR{j:02d}", j * 12.0, 2.2, f"B_S{j:02d}", area)
    return Layout(
        "branched",
        "Thirty-two rooms on four unequal dead-end wings and a central spine; branch depth matters to route cost.",
        nodes,
        edges,
        depot,
    )


def make_barrier_layout() -> Layout:
    """Two nearby parallel wings separated by a barrier and joined only at one end."""
    nodes: list[Node] = []
    edges: list[Edge] = []
    depot = "W_DEPOT"
    nodes.append(Node(depot, -7.0, 0.0, "depot"))
    n_positions = 16
    spacing = 6.0
    for wing, y in (("L", 0.0), ("U", 8.0)):
        for p in range(n_positions):
            nodes.append(Node(f"W_{wing}C{p:02d}", p * spacing, y, "corridor"))
    nodes_by_id = {node.id: node for node in nodes}
    edges.append(Edge(depot, "W_LC00", 7.0))
    for wing in ("L", "U"):
        for p in range(n_positions - 1):
            u, v = f"W_{wing}C{p:02d}", f"W_{wing}C{p + 1:02d}"
            edges.append(Edge(u, v, _edge_length(nodes_by_id, u, v)))
    # Only this far-end connector crosses the barrier.
    edges.append(Edge(f"W_LC{n_positions - 1:02d}", f"W_UC{n_positions - 1:02d}", 8.0))
    for wing_idx, (wing, y) in enumerate((("L", 0.0), ("U", 8.0))):
        for p in range(n_positions):
            area = 36.0 + float((37 * wing_idx + 21 * p + 5 * p * p) % 70)
            offset = -2.0 if wing == "L" else 2.0
            _attach_room(
                nodes,
                edges,
                f"W_{wing}R{p:02d}",
                p * spacing,
                y + offset,
                f"W_{wing}C{p:02d}",
                area,
            )
    return Layout(
        "barrier",
        "Thirty-two rooms on parallel wings that are close in the plane but connected only at the far end.",
        nodes,
        edges,
        depot,
    )


def make_layouts() -> list[Layout]:
    return [make_grid_layout(), make_branched_layout(), make_barrier_layout()]


def make_six_room_validation_layout() -> Layout:
    """Return a tiny corridor tree used only for exhaustive implementation checks.

    The six-room instance is intentionally separate from the primary scenarios.
    Its small size permits enumeration of every ordered, nonempty K-route plan.
    """
    nodes: list[Node] = [Node("V_DEPOT", -5.0, 0.0, "depot")]
    edges: list[Edge] = []
    for position in range(3):
        nodes.append(Node(f"V_C{position}", position * 10.0, 0.0, "corridor"))
    edges.append(Edge("V_DEPOT", "V_C0", 5.0))
    edges.append(Edge("V_C0", "V_C1", 10.0))
    edges.append(Edge("V_C1", "V_C2", 10.0))
    areas = (32.0, 45.0, 58.0, 71.0, 84.0, 97.0)
    for room_idx, area in enumerate(areas):
        position = room_idx // 2
        side = -1.0 if room_idx % 2 == 0 else 1.0
        _attach_room(
            nodes,
            edges,
            f"V_R{room_idx + 1}",
            position * 10.0,
            side * 2.0,
            f"V_C{position}",
            area,
            door_length_m=2.0,
        )
    return Layout(
        "six_room_validation",
        "Six rooms on a three-node corridor tree; reserved for exhaustive implementation checks.",
        nodes,
        edges,
        "V_DEPOT",
    )


def exact_nominal_plan(layout: Layout, k: int) -> tuple[Plan, int]:
    """Enumerate every labelled, nonempty ordered-route plan and return an optimum.

    Concatenating the K ordered routes gives one permutation of all rooms, while
    K-1 cut positions identify the route boundaries.  Enumerating all n!
    permutations and all C(n-1, K-1) cut sets therefore covers every assignment
    and within-route ordering exactly once for labelled teams.
    """
    n = len(layout.room_ids)
    if not 1 <= k <= n:
        raise ValueError("k outside feasible range")
    best_key: tuple[float, float, tuple[tuple[str, ...], ...]] | None = None
    best_routes: tuple[tuple[str, ...], ...] | None = None
    enumerated = 0
    for permutation in itertools.permutations(layout.room_ids):
        for cuts in itertools.combinations(range(1, n), k - 1):
            boundaries = (0,) + cuts + (n,)
            routes = tuple(
                tuple(permutation[boundaries[i] : boundaries[i + 1]]) for i in range(k)
            )
            times = tuple(route_nominal_time(layout, route) for route in routes)
            key = (round(max(times), 12), round(sum(times), 12), routes)
            if best_key is None or key < best_key:
                best_key = key
                best_routes = routes
            enumerated += 1
    assert best_routes is not None
    expected_count = math.factorial(n) * math.comb(n - 1, k - 1)
    if enumerated != expected_count:
        raise AssertionError("Exhaustive-enumeration count mismatch")
    plan = Plan("exact_nominal_optimum", layout.name, k, best_routes)
    validate_plan(layout, plan)
    return plan, enumerated


def _kmeans_plus_plus(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(points)
    centers = np.empty((k, points.shape[1]), dtype=float)
    first = int(rng.integers(0, n))
    centers[0] = points[first]
    closest_sq = np.sum((points - centers[0]) ** 2, axis=1)
    for center_idx in range(1, k):
        total = float(np.sum(closest_sq))
        if total <= 0:
            remaining = [i for i in range(n) if not any(np.array_equal(points[i], c) for c in centers[:center_idx])]
            selected = remaining[0]
        else:
            selected = int(rng.choice(n, p=closest_sq / total))
        centers[center_idx] = points[selected]
        candidate_sq = np.sum((points - centers[center_idx]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, candidate_sq)
    return centers


def spatial_kmeans_labels(
    points: np.ndarray, k: int, seed: int = 314159, restarts: int = 64,
) -> np.ndarray:
    """Return the minimum-SSE solution from reproducible k-means++ restarts."""
    if not 1 <= k <= len(points):
        raise ValueError("k outside feasible range")
    rng = np.random.default_rng(seed + 1009 * k)
    best: tuple[float, tuple[int, ...], np.ndarray] | None = None
    for _ in range(restarts):
        centers = _kmeans_plus_plus(points, k, rng)
        labels = np.zeros(len(points), dtype=int)
        for _iteration in range(200):
            squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(squared, axis=1)
            # Repair empty clusters by moving the point with the largest
            # squared residual from a cluster that has at least two members.
            for empty in [c for c in range(k) if not np.any(new_labels == c)]:
                residual = squared[np.arange(len(points)), new_labels].copy()
                counts = np.bincount(new_labels, minlength=k)
                residual[counts[new_labels] <= 1] = -1.0
                moved = int(np.argmax(residual))
                new_labels[moved] = empty
            new_centers = np.vstack([points[new_labels == c].mean(axis=0) for c in range(k)])
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers
        squared = np.sum((points - centers[labels]) ** 2, axis=1)
        score = float(np.sum(squared))
        # Canonicalize labels by centroid location so route/team indices are stable.
        order = sorted(range(k), key=lambda c: (centers[c, 0], centers[c, 1]))
        remap = {old: new for new, old in enumerate(order)}
        canonical = np.array([remap[int(label)] for label in labels], dtype=int)
        key = tuple(int(v) for v in canonical)
        candidate = (score, key, canonical)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    return best[2]


def route_distance(layout: Layout, route: Sequence[str]) -> float:
    if not route:
        return 0.0
    distance = layout.distance(layout.depot_id, route[0])
    distance += sum(layout.distance(a, b) for a, b in zip(route, route[1:]))
    return float(distance)


def route_nominal_time(layout: Layout, route: Sequence[str]) -> float:
    service = sum(layout.node(room_id).expected_service_s for room_id in route)
    return service + route_distance(layout, route) / BASE_WALK_SPEED_MPS


def _two_opt_open(layout: Layout, route: Sequence[str]) -> list[str]:
    best = list(route)
    best_distance = route_distance(layout, best)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                candidate_distance = route_distance(layout, candidate)
                if candidate_distance < best_distance - 1e-9:
                    best, best_distance = candidate, candidate_distance
                    improved = True
                    break
            if improved:
                break
    return best


def optimize_route(layout: Layout, room_ids: Iterable[str]) -> list[str]:
    """Build a deterministic open route by cheapest insertion followed by 2-opt."""
    remaining = sorted(set(room_ids))
    if not remaining:
        return []
    # Start with the farthest room, a common open-route heuristic because the
    # route is not required to return to the depot.
    first = max(remaining, key=lambda room: (layout.distance(layout.depot_id, room), room))
    route = [first]
    remaining.remove(first)
    while remaining:
        best: tuple[float, str, int, list[str]] | None = None
        current_distance = route_distance(layout, route)
        for room in remaining:
            for position in range(len(route) + 1):
                candidate_route = route[:position] + [room] + route[position:]
                increase = route_distance(layout, candidate_route) - current_distance
                candidate = (increase, room, position, candidate_route)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        assert best is not None
        route = best[3]
        remaining.remove(best[1])
    return _two_opt_open(layout, route)


def make_spatial_plan(layout: Layout, k: int) -> Plan:
    labels = spatial_kmeans_labels(layout.coordinates, k)
    routes = []
    for label in range(k):
        cluster = [layout.room_ids[i] for i in range(len(layout.room_ids)) if labels[i] == label]
        routes.append(tuple(optimize_route(layout, cluster)))
    routes = _canonical_routes(layout, routes)
    return Plan("spatial_kmeans", layout.name, k, tuple(tuple(route) for route in routes))


def _plan_objective(layout: Layout, routes: Sequence[Sequence[str]]) -> tuple[float, float, float]:
    loads = np.array([route_nominal_time(layout, route) for route in routes], dtype=float)
    # Lexicographic minimization: expected makespan first, then dispersion, then
    # total work.  Rounding keeps machine-noise from changing tie-breaking.
    return (
        round(float(np.max(loads)), 9),
        round(float(np.std(loads)), 9),
        round(float(np.sum(loads)), 9),
    )


def _canonical_routes(layout: Layout, routes: Sequence[Sequence[str]]) -> list[list[str]]:
    optimized = [optimize_route(layout, route) for route in routes]
    return sorted(
        optimized,
        key=lambda route: (
            layout.coordinates[layout.room_index[route[0]], 0] if route else math.inf,
            layout.coordinates[layout.room_index[route[0]], 1] if route else math.inf,
            tuple(route),
        ),
    )


def make_topology_balanced_plan(layout: Layout, k: int) -> Plan:
    """Create graph-aware routes by balanced insertion and deterministic local search.

    Each room is inserted where it yields the best lexicographic objective
    (nominal makespan, load standard deviation, total travel-plus-service).
    Single-room relocations are then accepted while they improve the same
    objective.  Shortest-path graph distance is used throughout.
    """
    difficulty = {
        room: layout.node(room).expected_service_s
        + layout.distance(layout.depot_id, room) / BASE_WALK_SPEED_MPS
        for room in layout.room_ids
    }
    ordered = sorted(layout.room_ids, key=lambda room: (-difficulty[room], room))
    routes: list[list[str]] = [[] for _ in range(k)]
    for room in ordered:
        best: tuple[tuple[float, float, float], int, int, list[list[str]]] | None = None
        for route_idx in range(k):
            for position in range(len(routes[route_idx]) + 1):
                candidate = [list(route) for route in routes]
                candidate[route_idx].insert(position, room)
                objective = _plan_objective(layout, candidate)
                record = (objective, route_idx, position, candidate)
                if best is None or record[:3] < best[:3]:
                    best = record
        assert best is not None
        routes = best[3]
        routes[best[1]] = _two_opt_open(layout, routes[best[1]])

    # Deterministic first-improvement single-room relocation search. Prevent empty
    # routes so the comparison always represents exactly k active teams.
    routes = _canonical_routes(layout, routes)
    improved = True
    while improved:
        improved = False
        current_objective = _plan_objective(layout, routes)
        for source_idx in range(k):
            if len(routes[source_idx]) <= 1:
                continue
            for room in list(routes[source_idx]):
                for target_idx in range(k):
                    if target_idx == source_idx:
                        continue
                    source_without = list(routes[source_idx])
                    source_without.remove(room)
                    source_without = _two_opt_open(layout, source_without)
                    for position in range(len(routes[target_idx]) + 1):
                        candidate = [list(route) for route in routes]
                        candidate[source_idx] = source_without
                        candidate[target_idx].insert(position, room)
                        if _plan_objective(layout, candidate) < current_objective:
                            candidate[target_idx] = _two_opt_open(layout, candidate[target_idx])
                            routes = _canonical_routes(layout, candidate)
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
    routes = _canonical_routes(layout, routes)
    return Plan("topology_balanced", layout.name, k, tuple(tuple(route) for route in routes))


def validate_plan(layout: Layout, plan: Plan) -> None:
    if plan.layout != layout.name:
        raise ValueError("Plan/layout mismatch")
    if len(plan.routes) != plan.k:
        raise ValueError("Incorrect number of routes")
    if any(len(route) == 0 for route in plan.routes):
        raise ValueError("Empty active-team route")
    flattened = [room for route in plan.routes for room in route]
    if sorted(flattened) != sorted(layout.room_ids):
        raise ValueError("Plan must assign every room exactly once")


def _lognormal_mu_sigma(mean: float, cv: float) -> tuple[float, float]:
    sigma2 = math.log1p(cv * cv)
    return math.log(mean) - 0.5 * sigma2, math.sqrt(sigma2)


def draw_monte_carlo_inputs(layout: Layout, n: int, seed: int) -> MonteCarloInputs:
    """Generate common random numbers shared by both planning methods."""
    rng = np.random.default_rng(seed)
    service_mu, service_sigma = _lognormal_mu_sigma(1.0, ROOM_NOISE_CV)
    facility_mu, facility_sigma = _lognormal_mu_sigma(1.0, FACILITY_SERVICE_CV)
    mobility_mu, mobility_sigma = _lognormal_mu_sigma(1.0, FACILITY_MOBILITY_CV)
    team_mu, team_sigma = _lognormal_mu_sigma(1.0, TEAM_SPEED_CV)
    room_noise = rng.lognormal(service_mu, service_sigma, size=(n, len(layout.room_ids)))
    facility_service = rng.lognormal(facility_mu, facility_sigma, size=(n, 1))
    service = room_noise * facility_service * layout.expected_service[None, :]
    facility_mobility = rng.lognormal(mobility_mu, mobility_sigma, size=n)
    team_speed = rng.lognormal(team_mu, team_sigma, size=(n, 8))
    return MonteCarloInputs(service, facility_mobility, team_speed)


def evaluate_plan(layout: Layout, plan: Plan, draws: MonteCarloInputs) -> np.ndarray:
    validate_plan(layout, plan)
    n = len(draws.facility_mobility)
    completion = np.empty((n, plan.k), dtype=float)
    for team_idx, route in enumerate(plan.routes):
        indices = [layout.room_index[room] for room in route]
        service = draws.service_seconds[:, indices].sum(axis=1)
        speed = (
            BASE_WALK_SPEED_MPS
            * draws.facility_mobility
            * draws.team_speed[:, team_idx]
        )
        travel = route_distance(layout, route) / speed
        completion[:, team_idx] = service + travel
    return np.max(completion, axis=1)


def quantile(values: np.ndarray, probability: float) -> float:
    return float(np.quantile(values, probability, method="linear"))


def paired_block_stability(
    spatial: np.ndarray, topology: np.ndarray, blocks: int = 10,
) -> dict[str, float]:
    if blocks != 10:
        raise ValueError("The documented stability protocol requires exactly ten blocks")
    if len(spatial) != len(topology) or len(spatial) % blocks != 0:
        raise ValueError("Equal arrays divisible by blocks are required")
    spatial_blocks = np.split(spatial, blocks)
    topology_blocks = np.split(topology, blocks)
    deltas = np.array(
        [quantile(t, 0.95) - quantile(s, 0.95) for s, t in zip(spatial_blocks, topology_blocks)]
    )
    mean_delta = float(np.mean(deltas))
    sd_delta = float(np.std(deltas, ddof=1))
    # t_0.975,9; fixed because the protocol specifies ten equal blocks.
    half_width = 2.262157 * sd_delta / math.sqrt(blocks)
    direction = math.copysign(1.0, mean_delta) if mean_delta != 0 else 0.0
    agreement = float(np.mean(np.sign(deltas) == direction)) if direction else float(np.mean(deltas == 0))
    return {
        "block_mean_delta_s": mean_delta,
        "block_sd_delta_s": sd_delta,
        "block_interval_low_s": mean_delta - half_width,
        "block_interval_high_s": mean_delta + half_width,
        "block_min_delta_s": float(np.min(deltas)),
        "block_max_delta_s": float(np.max(deltas)),
        "block_direction_agreement": agreement,
    }
