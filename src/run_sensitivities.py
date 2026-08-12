"""Run the secondary sensitivity scenarios on the selected real layouts.

The central scenario is produced by ``run_real_layout.py`` with 30,000
paired replicates. This program evaluates the specified alternatives, using
10,000 paired replicates per layout--K cell.  Geometry remains empirical while
all task and mobility times remain modeled assumptions.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import platform
from typing import Iterator

import numpy as np

from real_layouts import load_real_layouts, load_simulation_module, sha256_file
from run_real_layout import DEFAULT_SIMULATION_DIR
from cycle_guard import install_cycle_guarded_planner


HERE = Path(__file__).resolve().parent
BASE_SEED = 20260811
SENSITIVITY_REPLICATES = 10_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulation-dir", type=Path, default=DEFAULT_SIMULATION_DIR)
    parser.add_argument("--n", type=int, default=SENSITIVITY_REPLICATES)
    parser.add_argument("--base-seed", type=int, default=BASE_SEED)
    return parser.parse_args()


def _seed(label: str, base_seed: int) -> int:
    payload = f"{base_seed}:{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty result table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def _constants(simulation: object, **changes: float) -> Iterator[None]:
    original = {name: getattr(simulation, name) for name in changes}
    try:
        for name, value in changes.items():
            setattr(simulation, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(simulation, name, value)


def _clone_layout(simulation: object, base: object, depot_id: str | None = None) -> object:
    """Rebuild a layout so cached expected service reflects active constants."""
    return simulation.Layout(
        base.name,
        base.description,
        list(base.nodes),
        list(base.edges),
        depot_id or base.depot_id,
    )


def _read_alternative_depots(input_dir: Path) -> dict[str, str]:
    path = input_dir / "depot_candidates.csv"
    if not path.is_file():
        raise FileNotFoundError(
            "depot_candidates.csv is required by the alternative-depot sensitivity"
        )
    alternatives: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["depot_rank"]) == 2:
                alternatives[row["layout_id"]] = row["primary_layout_canonical_id"]
    return alternatives


def _scenario_constants(
    scenario: str,
    base_constants: dict[str, float],
    mean_area: float,
) -> dict[str, float]:
    values = dict(base_constants)
    if scenario == "speed_0.75_mps":
        values["BASE_WALK_SPEED_MPS"] = 0.75
    elif scenario == "speed_1.75_mps":
        values["BASE_WALK_SPEED_MPS"] = 1.75
    elif scenario == "workload_equal_room":
        mean_primary = (
            base_constants["ROOM_TIME_INTERCEPT_S"]
            + base_constants["ROOM_TIME_PER_M2_S"] * mean_area
        )
        values["ROOM_TIME_INTERCEPT_S"] = mean_primary
        values["ROOM_TIME_PER_M2_S"] = 0.0
    elif scenario == "workload_area_only":
        mean_primary = (
            base_constants["ROOM_TIME_INTERCEPT_S"]
            + base_constants["ROOM_TIME_PER_M2_S"] * mean_area
        )
        values["ROOM_TIME_INTERCEPT_S"] = 0.0
        values["ROOM_TIME_PER_M2_S"] = mean_primary / mean_area
    elif scenario == "all_cv_x0.5":
        for name in (
            "ROOM_NOISE_CV",
            "FACILITY_SERVICE_CV",
            "FACILITY_MOBILITY_CV",
            "TEAM_SPEED_CV",
        ):
            values[name] *= 0.5
    elif scenario == "all_cv_x2.0":
        for name in (
            "ROOM_NOISE_CV",
            "FACILITY_SERVICE_CV",
            "FACILITY_MOBILITY_CV",
            "TEAM_SPEED_CV",
        ):
            values[name] *= 2.0
    elif scenario == "next_ranked_public_depot":
        pass
    else:
        raise ValueError(f"Unknown sensitivity scenario: {scenario}")
    return values


def run(
    input_dir: Path,
    output: Path,
    simulation_dir: Path,
    n: int = SENSITIVITY_REPLICATES,
    base_seed: int = BASE_SEED,
) -> None:
    if n < 100:
        raise ValueError("Sensitivity replicate count must be at least 100")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    simulation = load_simulation_module(simulation_dir)
    install_cycle_guarded_planner(simulation)
    records = load_real_layouts(input_dir, simulation)
    alternatives = _read_alternative_depots(input_dir)
    constant_names = (
        "BASE_WALK_SPEED_MPS",
        "ROOM_TIME_INTERCEPT_S",
        "ROOM_TIME_PER_M2_S",
        "ROOM_NOISE_CV",
        "FACILITY_SERVICE_CV",
        "FACILITY_MOBILITY_CV",
        "TEAM_SPEED_CV",
    )
    base_constants = {name: float(getattr(simulation, name)) for name in constant_names}
    scenarios = (
        "speed_0.75_mps",
        "speed_1.75_mps",
        "workload_equal_room",
        "workload_area_only",
        "all_cv_x0.5",
        "all_cv_x2.0",
        "next_ranked_public_depot",
    )

    rows: list[dict[str, object]] = []
    unavailable: list[dict[str, object]] = []
    for record in records:
        base_layout = record.layout
        mean_area = float(
            np.mean([base_layout.node(room).area_m2 for room in base_layout.room_ids])
        )
        for scenario in scenarios:
            if scenario == "next_ranked_public_depot" and base_layout.name not in alternatives:
                unavailable.append(
                    {
                        "layout_id": base_layout.name,
                        "scenario": scenario,
                        "reason": "only_one_qualifying_public_depot",
                    }
                )
                continue
            active = _scenario_constants(scenario, base_constants, mean_area)
            depot_id = alternatives.get(base_layout.name) if scenario == "next_ranked_public_depot" else None
            with _constants(simulation, **active):
                layout = _clone_layout(simulation, base_layout, depot_id=depot_id)
                seed = _seed(f"sensitivity:{scenario}:{layout.name}", base_seed)
                draws = simulation.draw_monte_carlo_inputs(layout, n, seed)
                for k in range(2, 9):
                    spatial = simulation.make_spatial_plan(layout, k)
                    topology = simulation.make_topology_balanced_plan(layout, k)
                    simulation.validate_plan(layout, spatial)
                    simulation.validate_plan(layout, topology)
                    spatial_values = simulation.evaluate_plan(layout, spatial, draws)
                    topology_values = simulation.evaluate_plan(layout, topology, draws)
                    sq = {
                        probability: simulation.quantile(spatial_values, probability)
                        for probability in (0.50, 0.90, 0.95, 0.99)
                    }
                    tq = {
                        probability: simulation.quantile(topology_values, probability)
                        for probability in (0.50, 0.90, 0.95, 0.99)
                    }
                    rows.append(
                        {
                            "scenario": scenario,
                            "layout_id": layout.name,
                            "k": k,
                            "n_paired_replicates": n,
                            "seed": seed,
                            "depot_id": layout.depot_id,
                            "spatial_p50_s": sq[0.50],
                            "topology_p50_s": tq[0.50],
                            "p50_change_percent": 100.0 * (tq[0.50] - sq[0.50]) / sq[0.50],
                            "spatial_p90_s": sq[0.90],
                            "topology_p90_s": tq[0.90],
                            "p90_change_percent": 100.0 * (tq[0.90] - sq[0.90]) / sq[0.90],
                            "spatial_p95_s": sq[0.95],
                            "topology_p95_s": tq[0.95],
                            "p95_delta_s": tq[0.95] - sq[0.95],
                            "p95_change_percent": 100.0 * (tq[0.95] - sq[0.95]) / sq[0.95],
                            "spatial_p99_s": sq[0.99],
                            "topology_p99_s": tq[0.99],
                            "p99_change_percent": 100.0 * (tq[0.99] - sq[0.99]) / sq[0.99],
                            "spatial_nominal_makespan_s": max(
                                simulation.route_nominal_time(layout, route)
                                for route in spatial.routes
                            ),
                            "topology_nominal_makespan_s": max(
                                simulation.route_nominal_time(layout, route)
                                for route in topology.routes
                            ),
                        }
                    )

    _write_csv(output / "sensitivity_cell_results.csv", rows)
    if unavailable:
        _write_csv(output / "sensitivity_unavailable_layouts.csv", unavailable)

    building_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        layout_ids = sorted({str(row["layout_id"]) for row in rows if row["scenario"] == scenario})
        for layout_id in layout_ids:
            values = np.array(
                [
                    float(row["p95_change_percent"])
                    for row in rows
                    if row["scenario"] == scenario and row["layout_id"] == layout_id
                ]
            )
            building_rows.append(
                {
                    "scenario": scenario,
                    "layout_id": layout_id,
                    "k_cells": len(values),
                    "mean_p95_change_percent_across_k": float(np.mean(values)),
                    "median_p95_change_percent_across_k": float(np.median(values)),
                    "cells_topology_lower_p95": int(np.sum(values < 0)),
                    "cells_within_plus_minus_2_percent": int(np.sum(np.abs(values) <= 2.0)),
                }
            )
    _write_csv(output / "sensitivity_building_effects.csv", building_rows)

    summary_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        scenario_buildings = [row for row in building_rows if row["scenario"] == scenario]
        effects = np.array(
            [float(row["mean_p95_change_percent_across_k"]) for row in scenario_buildings]
        )
        scenario_cells = [row for row in rows if row["scenario"] == scenario]
        changes = np.array([float(row["p95_change_percent"]) for row in scenario_cells])
        if not len(effects):
            continue
        summary_rows.append(
            {
                "scenario": scenario,
                "layouts": len(effects),
                "cells": len(changes),
                "mean_building_effect_percent": float(np.mean(effects)),
                "median_building_effect_percent": float(np.median(effects)),
                "buildings_topology_lower_mean_p95": int(np.sum(effects < 0)),
                "cells_topology_lower_p95": int(np.sum(changes < 0)),
                "cells_within_plus_minus_2_percent": int(np.sum(np.abs(changes) <= 2.0)),
                "min_cell_change_percent": float(np.min(changes)),
                "max_cell_change_percent": float(np.max(changes)),
            }
        )
    _write_csv(output / "sensitivity_summary.csv", summary_rows)

    input_names = (
        "layouts.csv",
        "nodes.csv",
        "edges.csv",
        "depot_candidates.csv",
        "selection_summary.json",
    )
    protocol = {
        "protocol_version": "real-layout-v1",
        "study_label": "prespecified secondary real-layout sensitivity analysis",
        "claim_boundary": (
            "Real floor geometry is used, but task and mobility times are modeled assumptions; "
            "these scenarios do not validate operational completion times or safety."
        ),
        "scenarios": list(scenarios),
        "n_paired_replicates_per_cell": n,
        "base_seed": base_seed,
        "input_hashes": {
            name: sha256_file(input_dir / name) for name in input_names
        },
        "simulation_sha256": sha256_file(simulation_dir / "simulation.py"),
        "adapter_sha256": sha256_file(HERE / "real_layouts.py"),
        "runner_sha256": sha256_file(Path(__file__)),
        "cycle_guard_sha256": sha256_file(HERE / "cycle_guard.py"),
        "cycle_guard_events": list(
            getattr(simulation, "_topology_cycle_guard_events", [])
        ),
        "software": {"python": platform.python_version(), "numpy": np.__version__},
    }
    (output / "sensitivity_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )

if __name__ == "__main__":
    args = parse_args()
    run(
        input_dir=args.input_dir,
        output=args.output,
        simulation_dir=args.simulation_dir,
        n=args.n,
        base_seed=args.base_seed,
    )
