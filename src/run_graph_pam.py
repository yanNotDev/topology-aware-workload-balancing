"""Run the graph-metric PAM robustness comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Callable, Iterable

import numpy as np

from graph_metric_kmedoids import METHOD as PAM_METHOD
from graph_metric_kmedoids import make_graph_metric_kmedoids_plan


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REAL_INPUT = ROOT / "data" / "real_layouts"
PROTOCOL_VERSION = "secondary-graph-pam-v1"
METHODS = ("spatial_kmeans", PAM_METHOD, "topology_balanced")
PAIRS = (
    ("topology_vs_graph_pam", "topology_balanced", PAM_METHOD),
    ("graph_pam_vs_spatial", PAM_METHOD, "spatial_kmeans"),
)
REAL_BASE_SEED = 20260811
REAL_STABILITY_LABELS = (7103, 12209, 19309, 27409, 35521)
SYNTHETIC_MAIN_SEEDS = {"grid": 20251103, "branched": 20252207, "barrier": 20253319}
SYNTHETIC_STABILITY_LABELS = (7103, 12209, 19309, 27409, 35521)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


simulation = _load_module("graph_pam_simulation", HERE / "simulation.py")
real_layouts = _load_module("graph_pam_real_layouts", HERE / "real_layouts.py")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed(label: str, base_seed: int) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{base_seed}:{label}".encode("utf-8")).digest()[:4], "big"
    )


def _building_bootstrap_seed(comparison: str) -> int:
    """Return the fixed seed used for the published building bootstrap."""
    published = {
        "topology_vs_graph_pam": 2250685935,
        "graph_pam_vs_spatial": 1760672002,
    }
    return published[comparison]


def _verify_inputs() -> None:
    required = (
        HERE / "simulation.py",
        HERE / "real_layouts.py",
        REAL_INPUT / "layouts.csv",
        REAL_INPUT / "nodes.csv",
        REAL_INPUT / "edges.csv",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required repository files: " + ", ".join(missing))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _describe(values: np.ndarray) -> dict[str, float]:
    return {
        "mean_s": float(np.mean(values)),
        "sd_s": float(np.std(values, ddof=1)),
        "median_s": simulation.quantile(values, 0.50),
        "p90_s": simulation.quantile(values, 0.90),
        "p95_s": simulation.quantile(values, 0.95),
        "p99_s": simulation.quantile(values, 0.99),
    }


def _block_stats(reference: np.ndarray, candidate: np.ndarray, blocks: int) -> dict[str, float]:
    if blocks != 10 or len(reference) != len(candidate) or len(reference) % blocks:
        raise ValueError("block protocol requires equal arrays divisible into ten")
    deltas = np.array(
        [
            simulation.quantile(c, 0.95) - simulation.quantile(r, 0.95)
            for r, c in zip(np.split(reference, blocks), np.split(candidate, blocks))
        ]
    )
    mean = float(np.mean(deltas))
    sd = float(np.std(deltas, ddof=1))
    half = 2.262157 * sd / np.sqrt(blocks)
    direction = np.sign(mean)
    return {
        "block_mean_delta_s": mean,
        "block_sd_delta_s": sd,
        "block_interval_low_s": mean - half,
        "block_interval_high_s": mean + half,
        "block_min_delta_s": float(np.min(deltas)),
        "block_max_delta_s": float(np.max(deltas)),
        "block_direction_agreement": float(np.mean(np.sign(deltas) == direction))
        if direction
        else float(np.mean(deltas == 0.0)),
    }


def _room_stratum(n: int) -> str:
    if n <= 24:
        return "16-24" if n >= 16 else "under-16"
    if n <= 39:
        return "25-39"
    return "40-100" if n <= 100 else "over-100"


def _layout_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for index, layout in enumerate(simulation.make_layouts()):
        records.append(
            {
                "family": "synthetic",
                "layout": layout,
                "room_stratum": _room_stratum(len(layout.room_ids)),
                "synthetic_index": index,
            }
        )
    loaded = real_layouts.load_real_layouts(REAL_INPUT, simulation)
    if len(loaded) != 30:
        raise AssertionError("real-layout count is not 30")
    for record in loaded:
        records.append(
            {
                "family": "real",
                "layout": record.layout,
                "room_stratum": _room_stratum(len(record.layout.room_ids)),
                "synthetic_index": None,
            }
        )
    return records


def _makers() -> dict[str, Callable[[object, int], object]]:
    return {
        "spatial_kmeans": simulation.make_spatial_plan,
        PAM_METHOD: lambda layout, k: make_graph_metric_kmedoids_plan(layout, k, simulation),
        "topology_balanced": simulation.make_topology_balanced_plan,
    }


def _draws(record: dict[str, object], n_main: int, n_stability: int):
    layout = record["layout"]
    if record["family"] == "real":
        main_seed = _seed(f"{layout.name}:main", REAL_BASE_SEED)
        stability = [
            (
                _seed(f"{layout.name}:stability:{label}", REAL_BASE_SEED),
                simulation.draw_monte_carlo_inputs(
                    layout,
                    n_stability,
                    _seed(f"{layout.name}:stability:{label}", REAL_BASE_SEED),
                ),
            )
            for label in REAL_STABILITY_LABELS
        ]
    else:
        main_seed = SYNTHETIC_MAIN_SEEDS[layout.name]
        offset = 100000 * (1 + int(record["synthetic_index"]))
        stability = [
            (label + offset, simulation.draw_monte_carlo_inputs(layout, n_stability, label + offset))
            for label in SYNTHETIC_STABILITY_LABELS
        ]
    return (
        main_seed,
        simulation.draw_monte_carlo_inputs(layout, n_main, main_seed),
        stability,
    )


def run_outcomes(output: Path, n_main: int, n_stability: int, blocks: int) -> None:
    _verify_inputs()
    if output.exists():
        raise FileExistsError(f"outcome directory already exists: {output}")
    if n_main != 30000 or n_stability != 8000 or blocks != 10:
        raise ValueError("this comparison requires 30000, 8000, and 10")
    output.mkdir(parents=True)
    route_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []
    makers = _makers()

    for record in _layout_records():
        layout = record["layout"]
        main_seed, main_draws, stability_draws = _draws(record, n_main, n_stability)
        for k in range(2, 9):
            plans = {method: maker(layout, k) for method, maker in makers.items()}
            for plan in plans.values():
                simulation.validate_plan(layout, plan)
                for team, route in enumerate(plan.routes, start=1):
                    route_rows.append(
                        {
                            "layout_family": record["family"],
                            "layout_id": layout.name,
                            "service_rooms": len(layout.room_ids),
                            "room_stratum": record["room_stratum"],
                            "method": plan.method,
                            "k": k,
                            "team": team,
                            "room_count": len(route),
                            "route_order": "|".join(route),
                            "route_distance_m": simulation.route_distance(layout, route),
                            "expected_service_s": sum(
                                layout.node(room).expected_service_s for room in route
                            ),
                            "nominal_route_time_s": simulation.route_nominal_time(layout, route),
                        }
                    )
            main_values = {
                method: simulation.evaluate_plan(layout, plan, main_draws)
                for method, plan in plans.items()
            }
            for method, values in main_values.items():
                summary_rows.append(
                    {
                        "layout_family": record["family"],
                        "layout_id": layout.name,
                        "service_rooms": len(layout.room_ids),
                        "room_stratum": record["room_stratum"],
                        "method": method,
                        "k": k,
                        "n_replicates": n_main,
                        "main_seed": main_seed,
                        **_describe(values),
                    }
                )
            for comparison, candidate_method, reference_method in PAIRS:
                candidate = main_values[candidate_method]
                reference = main_values[reference_method]
                c95 = simulation.quantile(candidate, 0.95)
                r95 = simulation.quantile(reference, 0.95)
                c50 = simulation.quantile(candidate, 0.50)
                r50 = simulation.quantile(reference, 0.50)
                c_plan, r_plan = plans[candidate_method], plans[reference_method]
                c_nominal = np.array(
                    [simulation.route_nominal_time(layout, route) for route in c_plan.routes]
                )
                r_nominal = np.array(
                    [simulation.route_nominal_time(layout, route) for route in r_plan.routes]
                )
                c_distance = sum(simulation.route_distance(layout, route) for route in c_plan.routes)
                r_distance = sum(simulation.route_distance(layout, route) for route in r_plan.routes)
                change = 100.0 * (c95 - r95) / r95
                comparison_rows.append(
                    {
                        "layout_family": record["family"],
                        "layout_id": layout.name,
                        "service_rooms": len(layout.room_ids),
                        "room_stratum": record["room_stratum"],
                        "k": k,
                        "comparison": comparison,
                        "candidate_method": candidate_method,
                        "reference_method": reference_method,
                        "n_paired_replicates": n_main,
                        "main_seed": main_seed,
                        "reference_p95_s": r95,
                        "candidate_p95_s": c95,
                        "p95_delta_s": c95 - r95,
                        "p95_change_percent": change,
                        "p95_practical_class": "candidate_lower_beyond_2_percent"
                        if change < -2.0
                        else "within_plus_minus_2_percent"
                        if change <= 2.0
                        else "candidate_higher_beyond_2_percent",
                        "reference_p50_s": r50,
                        "candidate_p50_s": c50,
                        "p50_delta_s": c50 - r50,
                        "p50_change_percent": 100.0 * (c50 - r50) / r50,
                        "reference_nominal_makespan_s": float(np.max(r_nominal)),
                        "candidate_nominal_makespan_s": float(np.max(c_nominal)),
                        "nominal_makespan_delta_s": float(np.max(c_nominal) - np.max(r_nominal)),
                        "reference_nominal_load_sd_s": float(np.std(r_nominal)),
                        "candidate_nominal_load_sd_s": float(np.std(c_nominal)),
                        "reference_total_route_distance_m": r_distance,
                        "candidate_total_route_distance_m": c_distance,
                        "total_route_distance_delta_m": c_distance - r_distance,
                        **_block_stats(reference, candidate, blocks),
                    }
                )
            for seed, draws in stability_draws:
                values = {
                    method: simulation.evaluate_plan(layout, plan, draws)
                    for method, plan in plans.items()
                }
                for comparison, candidate_method, reference_method in PAIRS:
                    c95 = simulation.quantile(values[candidate_method], 0.95)
                    r95 = simulation.quantile(values[reference_method], 0.95)
                    stability_rows.append(
                        {
                            "layout_family": record["family"],
                            "layout_id": layout.name,
                            "service_rooms": len(layout.room_ids),
                            "room_stratum": record["room_stratum"],
                            "k": k,
                            "comparison": comparison,
                            "seed": seed,
                            "n_paired_replicates": n_stability,
                            "reference_p95_s": r95,
                            "candidate_p95_s": c95,
                            "p95_delta_s": c95 - r95,
                            "p95_change_percent": 100.0 * (c95 - r95) / r95,
                        }
                    )

    _write_csv(output / "route_plans.csv", route_rows)
    _write_csv(output / "monte_carlo_summary.csv", summary_rows)
    _write_csv(output / "paired_p95_comparison.csv", comparison_rows)
    _write_csv(output / "independent_seed_stability.csv", stability_rows)

    seed_summary_rows = []
    cell_keys = sorted(
        {(r["layout_family"], r["layout_id"], r["k"], r["comparison"]) for r in stability_rows}
    )
    main_lookup = {
        (r["layout_family"], r["layout_id"], r["k"], r["comparison"]): r
        for r in comparison_rows
    }
    for key in cell_keys:
        rows = [
            r
            for r in stability_rows
            if (r["layout_family"], r["layout_id"], r["k"], r["comparison"]) == key
        ]
        deltas = np.array([float(r["p95_delta_s"]) for r in rows])
        main_delta = float(main_lookup[key]["p95_delta_s"])
        seed_summary_rows.append(
            {
                "layout_family": key[0],
                "layout_id": key[1],
                "k": key[2],
                "comparison": key[3],
                "independent_seeds": len(rows),
                "seeds_matching_main_direction": int(np.sum(np.sign(deltas) == np.sign(main_delta))),
                "min_p95_delta_s": float(np.min(deltas)),
                "max_p95_delta_s": float(np.max(deltas)),
                "mean_p95_delta_s": float(np.mean(deltas)),
                "sd_p95_delta_s": float(np.std(deltas, ddof=1)),
            }
        )
    _write_csv(output / "independent_seed_summary.csv", seed_summary_rows)

    building_rows = []
    summaries: dict[str, object] = {}
    for comparison in ("topology_vs_graph_pam", "graph_pam_vs_spatial"):
        real_rows = [
            r for r in comparison_rows if r["layout_family"] == "real" and r["comparison"] == comparison
        ]
        ids = sorted({str(r["layout_id"]) for r in real_rows})
        effects = []
        for layout_id in ids:
            rows = [r for r in real_rows if r["layout_id"] == layout_id]
            changes = np.array([float(r["p95_change_percent"]) for r in rows])
            effect = float(np.mean(changes))
            effects.append(effect)
            building_rows.append(
                {
                    "comparison": comparison,
                    "layout_id": layout_id,
                    "service_rooms": rows[0]["service_rooms"],
                    "room_stratum": rows[0]["room_stratum"],
                    "k_cells": len(rows),
                    "mean_p95_change_percent_across_k": effect,
                    "median_p95_change_percent_across_k": float(np.median(changes)),
                    "min_p95_change_percent_across_k": float(np.min(changes)),
                    "max_p95_change_percent_across_k": float(np.max(changes)),
                    "cells_candidate_lower_p95": int(np.sum(changes < 0.0)),
                    "cells_candidate_lower_beyond_2_percent": int(np.sum(changes < -2.0)),
                    "cells_within_plus_minus_2_percent": int(np.sum(np.abs(changes) <= 2.0)),
                    "cells_candidate_higher_beyond_2_percent": int(np.sum(changes > 2.0)),
                }
            )
        effects_array = np.asarray(effects)
        bootstrap_rng = np.random.default_rng(_building_bootstrap_seed(comparison))
        bootstrap = np.mean(
            bootstrap_rng.choice(effects_array, size=(10000, len(effects_array)), replace=True), axis=1
        )
        cell_changes = np.array([float(r["p95_change_percent"]) for r in real_rows])
        summaries[comparison] = {
            "buildings": len(effects),
            "mean_building_effect_percent": float(np.mean(effects_array)),
            "median_building_effect_percent": float(np.median(effects_array)),
            "bootstrap_95_interval_percent": [
                float(np.quantile(bootstrap, 0.025, method="linear")),
                float(np.quantile(bootstrap, 0.975, method="linear")),
            ],
            "bootstrap_resamples": 10000,
            "buildings_candidate_lower_mean_p95": int(np.sum(effects_array < 0.0)),
            "cells": len(cell_changes),
            "cells_candidate_lower_beyond_2_percent": int(np.sum(cell_changes < -2.0)),
            "cells_within_plus_minus_2_percent": int(np.sum(np.abs(cell_changes) <= 2.0)),
            "cells_candidate_higher_beyond_2_percent": int(np.sum(cell_changes > 2.0)),
        }
    _write_csv(output / "building_effects.csv", building_rows)
    k_summary_rows = []
    for family in ("real", "synthetic"):
        for comparison in ("topology_vs_graph_pam", "graph_pam_vs_spatial"):
            for k in range(2, 9):
                rows = [
                    row
                    for row in comparison_rows
                    if row["layout_family"] == family
                    and row["comparison"] == comparison
                    and int(row["k"]) == k
                ]
                changes = np.array([float(row["p95_change_percent"]) for row in rows])
                deltas = np.array([float(row["p95_delta_s"]) for row in rows])
                distance_deltas = np.array(
                    [float(row["total_route_distance_delta_m"]) for row in rows]
                )
                k_summary_rows.append(
                    {
                        "layout_family": family,
                        "comparison": comparison,
                        "k": k,
                        "layouts": len(rows),
                        "mean_p95_change_percent": float(np.mean(changes)),
                        "median_p95_change_percent": float(np.median(changes)),
                        "mean_p95_delta_s": float(np.mean(deltas)),
                        "median_p95_delta_s": float(np.median(deltas)),
                        "cells_candidate_lower_beyond_2_percent": int(np.sum(changes < -2.0)),
                        "cells_within_plus_minus_2_percent": int(np.sum(np.abs(changes) <= 2.0)),
                        "cells_candidate_higher_beyond_2_percent": int(np.sum(changes > 2.0)),
                        "mean_total_route_distance_delta_m": float(np.mean(distance_deltas)),
                        "median_total_route_distance_delta_m": float(np.median(distance_deltas)),
                    }
                )
    _write_csv(output / "k_specific_summary.csv", k_summary_rows)
    (output / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "primary_secondary_comparison": "topology_vs_graph_pam",
                "primary_estimand": "equal-building mean of within-building mean relative P95 change across K=2,...,8",
                "comparisons": summaries,
                "synthetic_scope": "descriptive only",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "protocol.json").write_text(
        json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "n_main": n_main,
                "n_stability": n_stability,
                "blocks": blocks,
                "methods": list(METHODS),
                "pairs": [list(pair) for pair in PAIRS],
                "real_layouts": 30,
                "synthetic_layouts": 3,
                "k_range": [2, 8],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--n-main", type=int, default=30000)
    parser.add_argument("--n-stability", type=int, default=8000)
    parser.add_argument("--blocks", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_outcomes(
        args.output or ROOT / "results" / "graph_pam_rerun",
        args.n_main,
        args.n_stability,
        args.blocks,
    )
