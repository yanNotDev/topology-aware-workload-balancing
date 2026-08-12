"""Benchmark the three planners with validation outside timed intervals."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Callable

import numpy as np

from graph_metric_kmedoids import METHOD as PAM_METHOD
from graph_metric_kmedoids import make_graph_metric_kmedoids_plan


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REAL_INPUT = ROOT / "data" / "real_layouts"
OUTCOMES = ROOT / "results" / "graph_pam"
PROTOCOL_VERSION = "runtime-benchmark-v1"
METHODS = ("spatial_kmeans", PAM_METHOD, "topology_balanced")
EXPECTED_METRIC_ROWS = 33 * 7
EXPECTED_PLANNER_ROWS = 33 * 7 * 3 * 7
EXPECTED_PLANS = 33 * 7 * 3


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


simulation = _load_module("runtime_simulation", HERE / "simulation.py")
real_layouts = _load_module("runtime_real_layouts", HERE / "real_layouts.py")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_route_tuple_sha256(
    method: str, layout_id: str, k: int, routes: tuple[tuple[str, ...], ...]
) -> str:
    payload = {
        "method": str(method),
        "layout": str(layout_id),
        "k": int(k),
        "routes": [list(route) for route in routes],
    }
    encoded = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_expected_plan_hashes() -> dict[tuple[str, int, str], str]:
    path = OUTCOMES / "route_plans.csv"
    grouped: dict[tuple[str, int, str], list[tuple[int, tuple[str, ...]]]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"layout_id", "method", "k", "team", "route_order"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("route-plan table has an invalid header")
        for row in reader:
            key = (row["layout_id"], int(row["k"]), row["method"])
            route = tuple(filter(None, row["route_order"].split("|")))
            grouped.setdefault(key, []).append((int(row["team"]), route))
    result = {}
    for (layout_id, k, method), rows in grouped.items():
        ordered = sorted(rows)
        teams = [team for team, _ in ordered]
        if teams != list(range(1, k + 1)):
            raise ValueError(f"noncanonical team rows for {(layout_id, k, method)}")
        routes = tuple(route for _, route in ordered)
        result[(layout_id, k, method)] = plan_route_tuple_sha256(
            method, layout_id, k, routes
        )
    if len(result) != EXPECTED_PLANS:
        raise ValueError(f"expected {EXPECTED_PLANS} plan hashes; found {len(result)}")
    for method in METHODS:
        if sum(key[2] == method for key in result) != 33 * 7:
            raise ValueError(f"incomplete expected-plan coverage for {method}")
    return result


def verify_inputs() -> None:
    required = (
        HERE / "simulation.py",
        HERE / "real_layouts.py",
        OUTCOMES / "route_plans.csv",
        REAL_INPUT / "layouts.csv",
        REAL_INPUT / "nodes.csv",
        REAL_INPUT / "edges.csv",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required repository files: " + ", ".join(missing))


def layout_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for layout in simulation.make_layouts():
        records.append(
            {
                "layout_family": "synthetic",
                "layout": layout,
                "room_stratum": room_stratum(len(layout.room_ids)),
            }
        )
    real = real_layouts.load_real_layouts(REAL_INPUT, simulation)
    if len(real) != 30:
        raise AssertionError("real-layout count is not 30")
    for record in real:
        records.append(
            {
                "layout_family": "real",
                "layout": record.layout,
                "room_stratum": room_stratum(len(record.layout.room_ids)),
            }
        )
    if len(records) != 33:
        raise AssertionError("total layout count is not 33")
    return records


def room_stratum(n: int) -> str:
    if n <= 24:
        return "16-24" if n >= 16 else "under-16"
    if n <= 39:
        return "25-39"
    return "40-100" if n <= 100 else "over-100"


def makers() -> dict[str, Callable[[object, int], object]]:
    return {
        "spatial_kmeans": simulation.make_spatial_plan,
        PAM_METHOD: lambda layout, k: make_graph_metric_kmedoids_plan(layout, k, simulation),
        "topology_balanced": simulation.make_topology_balanced_plan,
    }


def verify_plan_identity(
    layout: object,
    plan: object,
    expected_hashes: dict[tuple[str, int, str], str],
) -> tuple[str, str]:
    simulation.validate_plan(layout, plan)
    observed = plan_route_tuple_sha256(plan.method, plan.layout, plan.k, plan.routes)
    expected = expected_hashes[(plan.layout, plan.k, plan.method)]
    if observed != expected:
        raise AssertionError(
            f"route-tuple identity mismatch for {(plan.layout, plan.k, plan.method)}"
        )
    return observed, expected


def timed_call(call: Callable[[], object]) -> tuple[object, int, int]:
    gc.collect()
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    result = call()
    cpu_ns = time.process_time_ns() - cpu_start
    wall_ns = time.perf_counter_ns() - wall_start
    return result, wall_ns, cpu_ns


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(
    raw: list[dict[str, object]], group_fields: tuple[str, ...]
) -> list[dict[str, object]]:
    keys = sorted({tuple(row[field] for field in group_fields) for row in raw})
    result = []
    for key in keys:
        selected = [row for row in raw if tuple(row[field] for field in group_fields) == key]
        wall = np.array([float(row["wall_ms"]) for row in selected])
        cpu = np.array([float(row["cpu_ms"]) for row in selected])
        result.append(
            {
                **dict(zip(group_fields, key)),
                "observations": len(selected),
                "wall_median_ms": float(np.median(wall)),
                "wall_q1_ms": float(np.quantile(wall, 0.25, method="linear")),
                "wall_q3_ms": float(np.quantile(wall, 0.75, method="linear")),
                "cpu_median_ms": float(np.median(cpu)),
                "cpu_q1_ms": float(np.quantile(cpu, 0.25, method="linear")),
                "cpu_q3_ms": float(np.quantile(cpu, 0.75, method="linear")),
            }
        )
    return result


def run(output: Path) -> None:
    verify_inputs()
    if output.exists():
        raise FileExistsError(f"fresh runtime output required: {output}")
    expected_hashes = load_expected_plan_hashes()
    records = layout_records()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    output.mkdir(parents=True)

    metric_rows: list[dict[str, object]] = []
    planner_rows: list[dict[str, object]] = []
    planner_makers = makers()
    for record in records:
        layout = record["layout"]
        timed_call(layout._room_metric)  # unreported warm-up
        for repetition in range(7):
            metric, wall_ns, cpu_ns = timed_call(layout._room_metric)
            if metric.shape != layout.metric.shape or not np.allclose(metric, layout.metric):
                raise AssertionError("fresh metric preprocessing did not reproduce layout.metric")
            metric_rows.append(
                {
                    "layout_family": record["layout_family"],
                    "layout_id": layout.name,
                    "service_rooms": len(layout.room_ids),
                    "all_nodes": len(layout.nodes),
                    "room_stratum": record["room_stratum"],
                    "repetition": repetition + 1,
                    "wall_ms": wall_ns / 1_000_000.0,
                    "cpu_ms": cpu_ns / 1_000_000.0,
                    "metric_reproduced": True,
                }
            )

    cell_index = 0
    for record in records:
        layout = record["layout"]
        for k in range(2, 9):
            warm_rotation = cell_index % len(METHODS)
            warm_order = METHODS[warm_rotation:] + METHODS[:warm_rotation]
            for method in warm_order:
                plan, _, _ = timed_call(lambda m=method: planner_makers[m](layout, k))
                verify_plan_identity(layout, plan, expected_hashes)
            for repetition in range(7):
                rotation = (cell_index + repetition) % len(METHODS)
                order = METHODS[rotation:] + METHODS[:rotation]
                for order_position, method in enumerate(order, start=1):
                    plan, wall_ns, cpu_ns = timed_call(
                        lambda m=method: planner_makers[m](layout, k)
                    )
                    observed, expected = verify_plan_identity(layout, plan, expected_hashes)
                    planner_rows.append(
                        {
                            "layout_family": record["layout_family"],
                            "layout_id": layout.name,
                            "service_rooms": len(layout.room_ids),
                            "room_stratum": record["room_stratum"],
                            "k": k,
                            "method": method,
                            "repetition": repetition + 1,
                            "cyclic_order_position": order_position,
                            "wall_ms": wall_ns / 1_000_000.0,
                            "cpu_ms": cpu_ns / 1_000_000.0,
                            "plan_route_tuple_sha256": observed,
                            "expected_plan_route_tuple_sha256": expected,
                            "plan_hash_match": True,
                        }
                    )
            cell_index += 1

    completed_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if len(metric_rows) != EXPECTED_METRIC_ROWS:
        raise AssertionError("metric runtime row count mismatch")
    if len(planner_rows) != EXPECTED_PLANNER_ROWS:
        raise AssertionError("planner runtime row count mismatch")
    if any(row["plan_route_tuple_sha256"] != row["expected_plan_route_tuple_sha256"] for row in planner_rows):
        raise AssertionError("one or more recorded plan hashes did not match")

    write_csv(output / "metric_preprocessing_raw.csv", metric_rows)
    write_csv(output / "planner_runtime_raw.csv", planner_rows)
    write_csv(
        output / "metric_preprocessing_summary.csv",
        summary_rows(metric_rows, ("layout_family", "room_stratum")),
    )
    write_csv(
        output / "planner_runtime_summary_by_stratum_k.csv",
        summary_rows(planner_rows, ("layout_family", "room_stratum", "k", "method")),
    )
    write_csv(
        output / "planner_runtime_summary_by_method.csv",
        summary_rows(planner_rows, ("layout_family", "method")),
    )

    environment = {
        "protocol_version": PROTOCOL_VERSION,
        "started_utc": started_utc,
        "completed_utc": completed_utc,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "os": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "clock_functions": ["perf_counter_ns", "process_time_ns"],
        "warmups_per_layout_metric": 1,
        "warmups_per_layout_k_method": 1,
        "recorded_repetitions": 7,
        "parallel_execution": False,
        "metric_preprocessing_excluded_from_planner_time": True,
        "validation_and_plan_hashing_excluded_from_planner_time": True,
        "runtime_runner_sha256": sha256_file(Path(__file__)),
        "comparator_source_sha256": sha256_file(HERE / "graph_metric_kmedoids.py"),
        "simulation_source_sha256": sha256_file(HERE / "simulation.py"),
        "real_layout_loader_source_sha256": sha256_file(HERE / "real_layouts.py"),
        "expected_route_plan_table_sha256": sha256_file(OUTCOMES / "route_plans.csv"),
    }
    (output / "runtime_environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "runtime_rerun"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.output)
