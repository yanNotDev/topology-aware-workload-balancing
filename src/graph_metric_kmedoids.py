"""Deterministic graph-metric PAM comparator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


METHOD = "graph_metric_kmedoids"
ROUND_DIGITS = 9


@dataclass(frozen=True)
class PamSolution:
    """Canonical medoids, assignment labels, and rounded distance objective."""

    medoid_indices: tuple[int, ...]
    medoid_ids: tuple[str, ...]
    labels: tuple[int, ...]
    objective: float


def _validate_metric(distance: np.ndarray, room_ids: Sequence[str], k: int) -> None:
    n = len(room_ids)
    if distance.shape != (n, n):
        raise ValueError("distance matrix shape does not match room identifiers")
    if len(set(room_ids)) != n:
        raise ValueError("room identifiers must be unique")
    if not 1 <= k <= n:
        raise ValueError("k outside feasible range")
    if not np.all(np.isfinite(distance)):
        raise ValueError("distance matrix must be finite")
    if np.any(distance < 0.0):
        raise ValueError("distance matrix must be nonnegative")
    if not np.allclose(distance, distance.T, atol=1e-10, rtol=0.0):
        raise ValueError("distance matrix must be symmetric")
    if not np.allclose(np.diag(distance), 0.0, atol=1e-10, rtol=0.0):
        raise ValueError("distance matrix diagonal must be zero")
    off_diagonal = distance[~np.eye(n, dtype=bool)]
    if np.any(off_diagonal <= 0.0):
        raise ValueError("distinct rooms must have positive graph distance")


def _canonical_indices(indices: Sequence[int], room_ids: Sequence[str]) -> tuple[int, ...]:
    return tuple(sorted((int(i) for i in indices), key=lambda i: room_ids[i]))


def _objective(distance: np.ndarray, medoids: Sequence[int]) -> float:
    return round(float(np.min(distance[:, tuple(medoids)], axis=1).sum()), ROUND_DIGITS)


def _candidate_key(
    distance: np.ndarray, medoids: Sequence[int], room_ids: Sequence[str]
) -> tuple[float, tuple[str, ...]]:
    canonical = _canonical_indices(medoids, room_ids)
    return _objective(distance, canonical), tuple(room_ids[i] for i in canonical)


def pam(distance: np.ndarray, room_ids: Sequence[str], k: int) -> PamSolution:
    """Run canonical PAM BUILD plus exhaustive best SWAP."""

    distance = np.asarray(distance, dtype=float)
    room_ids = tuple(str(room_id) for room_id in room_ids)
    _validate_metric(distance, room_ids, k)

    medoids: tuple[int, ...] = ()
    while len(medoids) < k:
        candidates = (
            _canonical_indices((*medoids, candidate), room_ids)
            for candidate in range(len(room_ids))
            if candidate not in medoids
        )
        medoids = min(candidates, key=lambda item: _candidate_key(distance, item, room_ids))

    while True:
        current_objective = _objective(distance, medoids)
        nonmedoids = tuple(i for i in range(len(room_ids)) if i not in medoids)
        candidates = []
        for outgoing in medoids:
            for incoming in nonmedoids:
                swapped = _canonical_indices(
                    tuple(i for i in medoids if i != outgoing) + (incoming,), room_ids
                )
                candidates.append(swapped)
        if not candidates:
            break
        best = min(candidates, key=lambda item: _candidate_key(distance, item, room_ids))
        best_objective = _objective(distance, best)
        if best_objective >= current_objective:
            break
        medoids = best

    medoids = _canonical_indices(medoids, room_ids)
    labels_array = np.argmin(distance[:, medoids], axis=1)
    counts = np.bincount(labels_array, minlength=k)
    if np.any(counts == 0):
        raise AssertionError("PAM produced an empty cluster despite positive distances")
    return PamSolution(
        medoid_indices=medoids,
        medoid_ids=tuple(room_ids[i] for i in medoids),
        labels=tuple(int(label) for label in labels_array),
        objective=_objective(distance, medoids),
    )


def make_graph_metric_kmedoids_plan(layout: object, k: int, simulation: object) -> object:
    """Cluster on graph distance, then reuse the same route construction."""

    solution = pam(np.asarray(layout.metric[1:, 1:]), layout.room_ids, k)
    routes = []
    for label in range(k):
        cluster = [
            layout.room_ids[index]
            for index, assigned in enumerate(solution.labels)
            if assigned == label
        ]
        routes.append(tuple(simulation.optimize_route(layout, cluster)))
    routes = simulation._canonical_routes(layout, routes)
    plan = simulation.Plan(
        METHOD,
        layout.name,
        k,
        tuple(tuple(route) for route in routes),
    )
    return plan
