"""Opt-in deterministic cycle guard for the topology planner.

This module does not edit ``simulation.py``.  It exposes a drop-in planner and
installer.  For every terminating case it preserves the original loop order,
comparisons, route rebuilding, and ordered NumPy reductions.  At the exact
post-canonical restart boundary, it additionally remembers full route states.
On the first exact repeat only, it returns the best boundary state seen under
``(rounded objective, full route tuple)``. This is a deterministic termination
correction for otherwise nonterminating cycles.

The implementation also saves work only by memoizing pure computations:

* nominal time for an unchanged ordered route;
* 2-opt for an unchanged ordered route;
* ``optimize_route`` for an unchanged room membership; and
* completed plans with identical planner-relevant inputs.

The completed-plan cache stores routes rather than ``Plan`` objects so that a
cache hit is reconstructed with the active layout name and simulation class.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
import math
from types import ModuleType
from typing import Iterable, Sequence

import numpy as np


_INSTALL_MARKER = "_exact_topology_cycle_guard_v1"


def _state_sha256(
    planner_key: bytes, routes: tuple[tuple[str, ...], ...]
) -> str:
    digest = hashlib.sha256()
    digest.update(planner_key)
    digest.update(len(routes).to_bytes(8, "big"))
    for route in routes:
        digest.update(len(route).to_bytes(8, "big"))
        for room in route:
            encoded = room.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _planner_key(simulation: ModuleType, layout: object, k: int) -> bytes:
    """Hash every input that can affect the topology planner."""
    digest = hashlib.sha256()

    def add_text(value: object) -> None:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    add_text(k)
    add_text(layout.depot_id)
    add_text(float(simulation.BASE_WALK_SPEED_MPS).hex())
    for room in layout.room_ids:
        add_text(room)
        add_text(float(layout.node(room).expected_service_s).hex())

    # Canonical route sorting reads coordinates; route construction reads the
    # shortest-path metric.  Hash their exact in-memory representations.
    for array in (layout.metric, layout.coordinates):
        contiguous = np.ascontiguousarray(array)
        add_text(contiguous.dtype.str)
        for dimension in contiguous.shape:
            add_text(dimension)
        digest.update(contiguous.tobytes(order="C"))
    return digest.digest()


def make_topology_balanced_plan_cycle_guarded(
    simulation: ModuleType,
    layout: object,
    k: int,
    event_sink: list[dict[str, object]] | None = None,
) -> object:
    """Run the planner with an exact-repeat termination guard."""
    two_opt_cache: dict[tuple[str, ...], tuple[str, ...]] = {}
    membership_cache: dict[tuple[str, ...], tuple[str, ...]] = {}

    room_metric_index = {
        room: 1 + layout.room_index[room] for room in layout.room_ids
    }
    service_by_room = {
        room: float(layout.node(room).expected_service_s) for room in layout.room_ids
    }
    metric = layout.metric

    def pair_distance(source: str, target: str) -> float:
        source_index = 0 if source == layout.depot_id else room_metric_index[source]
        target_index = 0 if target == layout.depot_id else room_metric_index[target]
        return float(metric[source_index, target_index])

    @lru_cache(maxsize=65_536)
    def route_distance(route: tuple[str, ...]) -> float:
        if not route:
            return 0.0
        # This is the exact statement order used by route_distance:
        # one depot leg, then Python's left-to-right sum of inter-room legs.
        distance = pair_distance(layout.depot_id, route[0])
        distance += sum(pair_distance(a, b) for a, b in zip(route, route[1:]))
        return float(distance)

    @lru_cache(maxsize=65_536)
    def route_load(route: Sequence[str]) -> float:
        # This is the exact statement order used by route_nominal_time.
        service = sum(service_by_room[room] for room in route)
        return service + route_distance(tuple(route)) / simulation.BASE_WALK_SPEED_MPS

    load_workspace = np.empty(k, dtype=float)

    def prepare_loads(route_loads: Sequence[float]) -> np.ndarray:
        # Reusing storage changes no reduction input: the original implementation
        # also constructs a contiguous float64 vector in route-index order.
        load_workspace[:] = route_loads
        return load_workspace

    def objective_from_loads(
        route_loads: Sequence[float],
    ) -> tuple[float, float, float]:
        # Keep the original route order, dtype, NumPy reductions, and rounding.
        loads = prepare_loads(route_loads)
        return (
            round(float(np.max(loads)), 9),
            round(float(np.std(loads)), 9),
            round(float(np.sum(loads)), 9),
        )

    def loads_are_better(
        route_loads: Sequence[float],
        reference: tuple[float, float, float],
    ) -> bool:
        """Exact lexicographic comparison with safe early termination."""
        loads = prepare_loads(route_loads)
        makespan = round(float(np.max(loads)), 9)
        if makespan != reference[0]:
            return makespan < reference[0]
        dispersion = round(float(np.std(loads)), 9)
        if dispersion != reference[1]:
            return dispersion < reference[1]
        total = round(float(np.sum(loads)), 9)
        return total < reference[2]

    def better_objective_or_none(
        route_loads: Sequence[float],
        reference: tuple[float, float, float],
    ) -> tuple[float, float, float] | None:
        """Return the full objective only when it beats ``reference``."""
        loads = prepare_loads(route_loads)
        makespan = round(float(np.max(loads)), 9)
        if makespan > reference[0]:
            return None
        if makespan < reference[0]:
            return (
                makespan,
                round(float(np.std(loads)), 9),
                round(float(np.sum(loads)), 9),
            )
        dispersion = round(float(np.std(loads)), 9)
        if dispersion > reference[1]:
            return None
        if dispersion < reference[1]:
            return (
                makespan,
                dispersion,
                round(float(np.sum(loads)), 9),
            )
        total = round(float(np.sum(loads)), 9)
        if total < reference[2]:
            return (makespan, dispersion, total)
        return None

    def objective(routes: Sequence[Sequence[str]]) -> tuple[float, float, float]:
        return objective_from_loads(
            [route_load(tuple(route)) for route in routes]
        )

    fixed_planner_key = _planner_key(simulation, layout, k)
    seen_boundary_states: dict[tuple[tuple[str, ...], ...], int] = {}
    best_boundary_record: tuple[
        tuple[float, float, float],
        tuple[tuple[str, ...], ...],
        int,
    ] | None = None

    def observe_boundary(
        boundary_routes: Sequence[Sequence[str]], iteration: int
    ) -> tuple[tuple[str, ...], ...] | None:
        nonlocal best_boundary_record
        state = tuple(tuple(route) for route in boundary_routes)
        state_objective = objective(state)
        prior_iteration = seen_boundary_states.get(state)
        if prior_iteration is not None:
            assert best_boundary_record is not None
            best_objective, best_state, best_iteration = best_boundary_record
            event = {
                "termination_rule": (
                    "first_exact_restart_state_repeat_return_best_seen_by_"
                    "rounded_objective_then_full_route_tuple"
                ),
                "first_iteration": prior_iteration,
                "repeat_iteration": iteration,
                "cycle_length": iteration - prior_iteration,
                "unique_boundary_states": len(seen_boundary_states),
                "repeated_state_sha256": _state_sha256(
                    fixed_planner_key, state
                ),
                "repeated_state_objective": list(state_objective),
                "selected_iteration": best_iteration,
                "selected_state_sha256": _state_sha256(
                    fixed_planner_key, best_state
                ),
                "selected_state_objective": list(best_objective),
                "layout_id": layout.name,
                "k": k,
            }
            if event_sink is not None:
                event_sink.append(event)
            return best_state
        seen_boundary_states[state] = iteration
        record = (state_objective, state, iteration)
        if best_boundary_record is None or record[:2] < best_boundary_record[:2]:
            best_boundary_record = record
        return None

    def two_opt(route: Sequence[str]) -> list[str]:
        key = tuple(route)
        cached = two_opt_cache.get(key)
        if cached is None:
            best = list(route)
            best_distance = route_distance(tuple(best))
            improved = True
            while improved:
                improved = False
                for i in range(len(best) - 1):
                    for j in range(i + 1, len(best)):
                        candidate = (
                            best[:i]
                            + list(reversed(best[i : j + 1]))
                            + best[j + 1 :]
                        )
                        candidate_distance = route_distance(tuple(candidate))
                        if candidate_distance < best_distance - 1e-9:
                            best, best_distance = candidate, candidate_distance
                            improved = True
                            break
                    if improved:
                        break
            cached = tuple(best)
            two_opt_cache[key] = cached
        return list(cached)

    def optimize_membership(room_ids: Iterable[str]) -> list[str]:
        # optimize_route begins with sorted(set(room_ids)); therefore its
        # output is a pure function of this canonical membership key.
        key = tuple(sorted(set(room_ids)))
        cached = membership_cache.get(key)
        if cached is None:
            remaining = list(key)
            if not remaining:
                cached = ()
                membership_cache[key] = cached
                return []
            first = max(
                remaining,
                key=lambda room: (
                    pair_distance(layout.depot_id, room),
                    room,
                ),
            )
            route = [first]
            remaining.remove(first)
            while remaining:
                best: tuple[float, str, int, list[str]] | None = None
                current_distance = route_distance(tuple(route))
                for room in remaining:
                    for position in range(len(route) + 1):
                        candidate_route = route[:position] + [room] + route[position:]
                        increase = (
                            route_distance(tuple(candidate_route)) - current_distance
                        )
                        candidate = (increase, room, position, candidate_route)
                        if best is None or candidate[:3] < best[:3]:
                            best = candidate
                assert best is not None
                route = best[3]
                remaining.remove(best[1])
            cached = tuple(two_opt(route))
            membership_cache[key] = cached
        return list(cached)

    def canonical_routes(routes: Sequence[Sequence[str]]) -> list[list[str]]:
        optimized = [optimize_membership(route) for route in routes]
        return sorted(
            optimized,
            key=lambda route: (
                layout.coordinates[layout.room_index[route[0]], 0]
                if route
                else math.inf,
                layout.coordinates[layout.room_index[route[0]], 1]
                if route
                else math.inf,
                tuple(route),
            ),
        )

    difficulty = {
        room: layout.node(room).expected_service_s
        + layout.distance(layout.depot_id, room) / simulation.BASE_WALK_SPEED_MPS
        for room in layout.room_ids
    }
    ordered = sorted(layout.room_ids, key=lambda room: (-difficulty[room], room))
    routes: list[list[str]] = [[] for _ in range(k)]
    for room in ordered:
        base_loads = [route_load(tuple(route)) for route in routes]
        best: tuple[tuple[float, float, float], int, int, list[str]] | None = None
        for route_idx in range(k):
            for position in range(len(routes[route_idx]) + 1):
                candidate_route = (
                    routes[route_idx][:position]
                    + [room]
                    + routes[route_idx][position:]
                )
                candidate_loads = list(base_loads)
                candidate_loads[route_idx] = route_load(tuple(candidate_route))
                if best is None:
                    best = (
                        objective_from_loads(candidate_loads),
                        route_idx,
                        position,
                        candidate_route,
                    )
                else:
                    candidate_objective = better_objective_or_none(
                        candidate_loads, best[0]
                    )
                    if candidate_objective is not None:
                        best = (
                            candidate_objective,
                            route_idx,
                            position,
                            candidate_route,
                        )
        assert best is not None
        routes[best[1]] = two_opt(best[3])

    routes = canonical_routes(routes)
    accepted_relocations = 0
    assert observe_boundary(routes, accepted_relocations) is None
    cycle_guard_triggered = False
    improved = True
    while improved:
        improved = False
        current_loads = [route_load(tuple(route)) for route in routes]
        current_objective = objective_from_loads(current_loads)
        for source_idx in range(k):
            if len(routes[source_idx]) <= 1:
                continue
            for room in list(routes[source_idx]):
                # The original recomputes this identical value once per target.
                # Hoisting the pure call changes no candidate or comparison.
                source_without_base = list(routes[source_idx])
                source_without_base.remove(room)
                source_without_cached = two_opt(source_without_base)
                source_without_load = route_load(tuple(source_without_cached))
                for target_idx in range(k):
                    if target_idx == source_idx:
                        continue
                    source_without = list(source_without_cached)
                    for position in range(len(routes[target_idx]) + 1):
                        target_with = (
                            routes[target_idx][:position]
                            + [room]
                            + routes[target_idx][position:]
                        )
                        candidate_loads = list(current_loads)
                        candidate_loads[source_idx] = source_without_load
                        candidate_loads[target_idx] = route_load(tuple(target_with))
                        if loads_are_better(candidate_loads, current_objective):
                            candidate = [list(route) for route in routes]
                            candidate[source_idx] = source_without
                            candidate[target_idx] = target_with
                            candidate[target_idx] = two_opt(candidate[target_idx])
                            routes = canonical_routes(candidate)
                            accepted_relocations += 1
                            selected_on_repeat = observe_boundary(
                                routes, accepted_relocations
                            )
                            if selected_on_repeat is not None:
                                routes = [list(route) for route in selected_on_repeat]
                                cycle_guard_triggered = True
                                improved = False
                            else:
                                improved = True
                            break
                    if improved or cycle_guard_triggered:
                        break
                if improved or cycle_guard_triggered:
                    break
            if improved or cycle_guard_triggered:
                break
        if cycle_guard_triggered:
            break
        if improved:
            continue
    routes = canonical_routes(routes)
    return simulation.Plan(
        "topology_balanced",
        layout.name,
        k,
        tuple(tuple(route) for route in routes),
    )


def install_cycle_guarded_planner(simulation: ModuleType) -> ModuleType:
    """Install the exact-state cycle guard; idempotent."""
    if getattr(simulation, _INSTALL_MARKER, False):
        return simulation

    original = simulation.make_topology_balanced_plan
    plan_cache: dict[bytes, tuple[tuple[str, ...], ...]] = {}
    guard_events: list[dict[str, object]] = []

    def accelerated(layout: object, k: int) -> object:
        key = _planner_key(simulation, layout, k)
        routes = plan_cache.get(key)
        if routes is None:
            plan = make_topology_balanced_plan_cycle_guarded(
                simulation, layout, k, event_sink=guard_events
            )
            routes = tuple(tuple(route) for route in plan.routes)
            plan_cache[key] = routes
        return simulation.Plan("topology_balanced", layout.name, k, routes)

    accelerated.__name__ = original.__name__
    accelerated.__doc__ = original.__doc__
    accelerated.__module__ = original.__module__
    setattr(simulation, "_make_topology_balanced_plan_unaccelerated", original)
    setattr(simulation, "_exact_topology_plan_cache", plan_cache)
    setattr(simulation, "_topology_cycle_guard_events", guard_events)
    setattr(simulation, "make_topology_balanced_plan", accelerated)
    setattr(simulation, _INSTALL_MARKER, True)
    return simulation
