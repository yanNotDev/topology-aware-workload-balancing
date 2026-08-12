"""Run the study planners on provenance-documented real-layout graphs.

The building geometry may be empirical, but all service times and mobility
draws remain simulated under the assumptions in the base model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from real_layouts import (
    LAYOUT_COLUMNS,
    OPTIONAL_LAYOUT_COLUMNS,
    load_real_layouts,
    load_simulation_module,
    sha256_file,
)


HERE = Path(__file__).resolve().parent
DEFAULT_SIMULATION_DIR = HERE
DEFAULT_STABILITY_SEEDS = (7103, 12209, 19309, 27409, 35521)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulation-dir", type=Path, default=DEFAULT_SIMULATION_DIR)
    parser.add_argument("--n-main", type=int, default=30000)
    parser.add_argument("--n-stability", type=int, default=8000)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--min-rooms", type=int, default=16)
    parser.add_argument("--max-rooms", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=20260811)
    return parser.parse_args()


def _seed(label: str, base_seed: int) -> int:
    payload = f"{base_seed}:{label}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _describe(values: np.ndarray, simulation: object) -> dict[str, float]:
    return {
        "mean_s": float(np.mean(values)),
        "sd_s": float(np.std(values, ddof=1)),
        "median_s": simulation.quantile(values, 0.50),
        "p90_s": simulation.quantile(values, 0.90),
        "p95_s": simulation.quantile(values, 0.95),
        "p99_s": simulation.quantile(values, 0.99),
    }


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive total")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
        / denominator
    )
    return float(center - half_width), float(center + half_width)


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _effect_color(value: float, limit: float) -> tuple[int, int, int]:
    scaled = min(abs(value) / max(limit, 1e-12), 1.0)
    if value < 0:
        target = (37, 99, 168)
    else:
        target = (202, 72, 66)
    return tuple(int(round(248 + scaled * (channel - 248))) for channel in target)


def _draw_effect_heatmap(
    comparison_rows: list[dict[str, object]],
    room_count_by_layout: dict[str, int],
    output: Path,
) -> None:
    layout_ids = sorted(
        room_count_by_layout,
        key=lambda layout_id: (room_count_by_layout[layout_id], layout_id),
    )
    ks = sorted({int(row["k"]) for row in comparison_rows})
    lookup = {
        (str(row["layout_id"]), int(row["k"])): float(row["p95_change_percent"])
        for row in comparison_rows
    }
    values = np.array(list(lookup.values()), dtype=float)
    color_limit = max(2.0, float(np.quantile(np.abs(values), 0.95, method="linear")))
    left, top, cell_w, cell_h = 310, 120, 105, 34
    width = left + len(ks) * cell_w + 90
    height = top + len(layout_ids) * cell_h + 120
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((35, 25), "Relative change in modeled P95 by real-layout graph", fill=(20, 20, 20), font=_font(28, bold=True))
    draw.text((35, 62), "Negative values favor topology-balanced routing; rows are ordered by room count then anonymous layout ID.", fill=(70, 70, 70), font=_font(16))
    for column, k in enumerate(ks):
        x = left + column * cell_w
        draw.text((x + 38, top - 30), f"K={k}", fill=(30, 30, 30), font=_font(15, bold=True))
    for row_index, layout_id in enumerate(layout_ids):
        y = top + row_index * cell_h
        label = f"{layout_id}  ({room_count_by_layout[layout_id]} rooms)"
        draw.text((22, y + 8), label, fill=(35, 35, 35), font=_font(13))
        for column, k in enumerate(ks):
            x = left + column * cell_w
            value = lookup[(layout_id, k)]
            draw.rectangle((x, y, x + cell_w - 3, y + cell_h - 2), fill=_effect_color(value, color_limit), outline=(225, 225, 225))
            label_color = (255, 255, 255) if abs(value) / color_limit > 0.55 else (25, 25, 25)
            rendered = "0.0%" if round(value, 1) == 0 else f"{value:+.1f}%"
            draw.text((x + 25, y + 8), rendered, fill=label_color, font=_font(13, bold=True))
    legend_y = top + len(layout_ids) * cell_h + 35
    draw.text((left, legend_y), f"Color capped at the 95th percentile of |change| ({color_limit:.1f}%).", fill=(70, 70, 70), font=_font(14))
    image.save(output, dpi=(300, 300))


def _draw_building_dot_plot(building_rows: list[dict[str, object]], output: Path) -> None:
    rows = sorted(
        building_rows,
        key=lambda row: (int(row["service_rooms"]), str(row["layout_id"])),
    )
    all_limits = [
        abs(float(row[field]))
        for row in rows
        for field in ("min_p95_change_percent_across_k", "max_p95_change_percent_across_k")
    ]
    limit = max(2.0, max(all_limits)) * 1.08
    left, right, top, row_h = 315, 1110, 105, 34
    height = top + len(rows) * row_h + 95
    image = Image.new("RGB", (1200, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((35, 22), "Building-level mean relative P95 change", fill=(20, 20, 20), font=_font(28, bold=True))
    draw.text((35, 59), "Dots are means across K=2–8; horizontal lines span the seven cell effects.", fill=(70, 70, 70), font=_font(16))
    x_for = lambda value: left + (float(value) + limit) / (2.0 * limit) * (right - left)
    zero_x = x_for(0.0)
    draw.line((zero_x, top - 12, zero_x, top + len(rows) * row_h), fill=(60, 60, 60), width=2)
    draw.line((x_for(-2.0), top - 12, x_for(-2.0), top + len(rows) * row_h), fill=(180, 180, 180), width=1)
    draw.line((x_for(2.0), top - 12, x_for(2.0), top + len(rows) * row_h), fill=(180, 180, 180), width=1)
    for index, row in enumerate(rows):
        y = top + index * row_h + row_h // 2
        layout_id = str(row["layout_id"])
        draw.text((22, y - 8), f"{layout_id}  ({row['service_rooms']} rooms)", fill=(35, 35, 35), font=_font(13))
        low = float(row["min_p95_change_percent_across_k"])
        high = float(row["max_p95_change_percent_across_k"])
        mean = float(row["mean_p95_change_percent_across_k"])
        draw.line((x_for(low), y, x_for(high), y), fill=(105, 105, 105), width=3)
        color = (37, 99, 168) if mean < 0 else (202, 72, 66)
        draw.ellipse((x_for(mean) - 6, y - 6, x_for(mean) + 6, y + 6), fill=color, outline=(20, 20, 20))
    axis_y = top + len(rows) * row_h + 25
    draw.line((left, axis_y, right, axis_y), fill=(40, 40, 40), width=2)
    for value in np.linspace(-limit, limit, 7):
        x = x_for(value)
        draw.line((x, axis_y - 5, x, axis_y + 5), fill=(40, 40, 40), width=1)
        draw.text((x - 22, axis_y + 10), f"{value:.0f}%", fill=(50, 50, 50), font=_font(13))
    image.save(output, dpi=(300, 300))


def _draw_qc_overlays(records: list[object], output: Path) -> None:
    by_stratum: dict[str, list[object]] = {"16-24": [], "25-39": [], "40-100": []}
    for record in records:
        rooms = len(record.layout.room_ids)
        label = "16-24" if rooms <= 24 else "25-39" if rooms <= 39 else "40-100"
        by_stratum[label].append(record)
    selected: list[tuple[str, object]] = []
    for label in ("16-24", "25-39", "40-100"):
        ordered = sorted(
            by_stratum[label],
            key=lambda record: (
                record.provenance.selection_hash
                or hashlib.sha256(record.provenance.layout_id.encode("utf-8")).hexdigest(),
                record.provenance.layout_id,
            ),
        )
        selected.extend((label, record) for record in ordered[:2])
    panel_w, panel_h = 760, 520
    image = Image.new("RGB", (panel_w * 2, panel_h * 3), "white")
    draw = ImageDraw.Draw(image)
    for panel, (stratum, record) in enumerate(selected):
        column, row = panel % 2, panel // 2
        ox, oy = column * panel_w, row * panel_h
        layout = record.layout
        xs = [node.x_m for node in layout.nodes]
        ys = [node.y_m for node in layout.nodes]
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
        span_x, span_y = max(max_x - min_x, 1e-9), max(max_y - min_y, 1e-9)
        scale = min((panel_w - 90) / span_x, (panel_h - 115) / span_y)
        def point(node: object) -> tuple[float, float]:
            return (
                ox + 45 + (node.x_m - min_x) * scale,
                oy + panel_h - 40 - (node.y_m - min_y) * scale,
            )
        for edge in layout.edges:
            draw.line((*point(layout.node(edge.u)), *point(layout.node(edge.v))), fill=(170, 170, 170), width=2)
        for node in layout.nodes:
            x, y = point(node)
            if node.kind == "depot":
                radius, color = 7, (239, 138, 44)
            elif node.kind == "room":
                radius, color = 4, (37, 99, 168)
            else:
                radius, color = 3, (115, 115, 115)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        draw.text((ox + 25, oy + 18), f"{record.provenance.layout_id} · {len(layout.room_ids)} rooms · stratum {stratum}", fill=(25, 25, 25), font=_font(17, bold=True))
        draw.rectangle((ox, oy, ox + panel_w - 1, oy + panel_h - 1), outline=(205, 205, 205), width=2)
    image.save(output, dpi=(300, 300))


def run(
    input_dir: Path,
    output: Path,
    simulation_dir: Path,
    n_main: int,
    n_stability: int,
    blocks: int,
    min_k: int,
    max_k: int,
    min_rooms: int,
    max_rooms: int,
    base_seed: int,
) -> None:
    if blocks != 10:
        raise ValueError("The stability routine requires exactly 10 blocks")
    if n_main < blocks or n_main % blocks != 0:
        raise ValueError("n-main must be positive and divisible by 10")
    if n_stability < 2:
        raise ValueError("n-stability must be at least 2")
    if not 2 <= min_k <= max_k <= 8:
        raise ValueError("The unchanged simulator supports 2 <= min-k <= max-k <= 8")
    if not 2 <= min_rooms <= max_rooms:
        raise ValueError("Require 2 <= min-rooms <= max-rooms")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    simulation = load_simulation_module(simulation_dir)
    records = load_real_layouts(input_dir, simulation)
    out_of_scope = [
        f"{record.provenance.layout_id} ({len(record.layout.room_ids)} rooms)"
        for record in records
        if not min_rooms <= len(record.layout.room_ids) <= max_rooms
    ]
    if out_of_scope:
        raise ValueError(
            "Input contains layouts outside the specified room-count range: "
            + ", ".join(out_of_scope)
        )
    summary_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    route_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []

    for record in records:
        layout = record.layout
        main_seed = _seed(f"{layout.name}:main", base_seed)
        main_draws = simulation.draw_monte_carlo_inputs(layout, n_main, main_seed)
        stability_draws = [
            (
                _seed(f"{layout.name}:stability:{seed}", base_seed),
                simulation.draw_monte_carlo_inputs(
                    layout,
                    n_stability,
                    _seed(f"{layout.name}:stability:{seed}", base_seed),
                ),
            )
            for seed in DEFAULT_STABILITY_SEEDS
        ]
        upper_k = min(max_k, len(layout.room_ids))
        if upper_k < min_k:
            raise ValueError(f"{layout.name} has too few rooms for min-k={min_k}")
        for k in range(min_k, upper_k + 1):
            spatial = simulation.make_spatial_plan(layout, k)
            topology = simulation.make_topology_balanced_plan(layout, k)
            simulation.validate_plan(layout, spatial)
            simulation.validate_plan(layout, topology)
            for plan in (spatial, topology):
                for team, route in enumerate(plan.routes, start=1):
                    route_rows.append(
                        {
                            "layout_id": layout.name,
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
            spatial_times = simulation.evaluate_plan(layout, spatial, main_draws)
            topology_times = simulation.evaluate_plan(layout, topology, main_draws)
            for method, values in (
                ("spatial_kmeans", spatial_times),
                ("topology_balanced", topology_times),
            ):
                summary_rows.append(
                    {
                        "layout_id": layout.name,
                        "method": method,
                        "k": k,
                        "n_replicates": n_main,
                        "main_seed": main_seed,
                        **_describe(values, simulation),
                    }
                )
            spatial_p95 = simulation.quantile(spatial_times, 0.95)
            topology_p95 = simulation.quantile(topology_times, 0.95)
            spatial_p50 = simulation.quantile(spatial_times, 0.50)
            topology_p50 = simulation.quantile(topology_times, 0.50)
            spatial_nominal_routes = np.array(
                [simulation.route_nominal_time(layout, route) for route in spatial.routes]
            )
            topology_nominal_routes = np.array(
                [simulation.route_nominal_time(layout, route) for route in topology.routes]
            )
            spatial_total_distance = float(
                sum(simulation.route_distance(layout, route) for route in spatial.routes)
            )
            topology_total_distance = float(
                sum(simulation.route_distance(layout, route) for route in topology.routes)
            )
            block = simulation.paired_block_stability(
                spatial_times, topology_times, blocks=blocks
            )
            p95_change = 100.0 * (topology_p95 - spatial_p95) / spatial_p95
            comparison_rows.append(
                {
                    "layout_id": layout.name,
                    "service_rooms": len(layout.room_ids),
                    "k": k,
                    "n_paired_replicates": n_main,
                    "main_seed": main_seed,
                    "spatial_p95_s": spatial_p95,
                    "topology_p95_s": topology_p95,
                    "p95_delta_s": topology_p95 - spatial_p95,
                    "p95_change_percent": p95_change,
                    "p95_practical_class": (
                        "topology_lower_beyond_2_percent"
                        if p95_change < -2.0
                        else "within_plus_minus_2_percent"
                        if p95_change <= 2.0
                        else "topology_higher_beyond_2_percent"
                    ),
                    "spatial_p50_s": spatial_p50,
                    "topology_p50_s": topology_p50,
                    "p50_delta_s": topology_p50 - spatial_p50,
                    "p50_change_percent": 100.0
                    * (topology_p50 - spatial_p50)
                    / spatial_p50,
                    "spatial_nominal_makespan_s": float(np.max(spatial_nominal_routes)),
                    "topology_nominal_makespan_s": float(np.max(topology_nominal_routes)),
                    "nominal_makespan_delta_s": float(
                        np.max(topology_nominal_routes) - np.max(spatial_nominal_routes)
                    ),
                    "spatial_nominal_load_sd_s": float(np.std(spatial_nominal_routes)),
                    "topology_nominal_load_sd_s": float(np.std(topology_nominal_routes)),
                    "spatial_total_route_distance_m": spatial_total_distance,
                    "topology_total_route_distance_m": topology_total_distance,
                    "total_route_distance_delta_m": topology_total_distance
                    - spatial_total_distance,
                    **block,
                }
            )
            for seed, draws in stability_draws:
                s_values = simulation.evaluate_plan(layout, spatial, draws)
                t_values = simulation.evaluate_plan(layout, topology, draws)
                s95 = simulation.quantile(s_values, 0.95)
                t95 = simulation.quantile(t_values, 0.95)
                stability_rows.append(
                    {
                        "layout_id": layout.name,
                        "k": k,
                        "seed": seed,
                        "n_paired_replicates": n_stability,
                        "spatial_p95_s": s95,
                        "topology_p95_s": t95,
                        "p95_delta_s": t95 - s95,
                        "p95_change_percent": 100.0 * (t95 - s95) / s95,
                    }
                )

    provenance_columns = [*LAYOUT_COLUMNS, *OPTIONAL_LAYOUT_COLUMNS]
    provenance_rows = [
        {field: getattr(record.provenance, field) for field in provenance_columns}
        for record in records
    ]
    _write_csv(output / "layout_provenance.csv", provenance_rows, provenance_columns)
    mapping_rows = [
        {
            "layout_id": record.provenance.layout_id,
            "source_node_id": mapping.source_node_id,
            "canonical_node_id": mapping.canonical_node_id,
            "kind": mapping.kind,
            "canonical_rank_within_kind": mapping.canonical_rank_within_kind,
        }
        for record in records
        for mapping in record.node_id_mapping
    ]
    _write_csv(output / "node_id_mapping.csv", mapping_rows, list(mapping_rows[0]))
    _write_csv(
        output / "monte_carlo_summary.csv",
        summary_rows,
        list(summary_rows[0]),
    )
    _write_csv(
        output / "paired_p95_comparison.csv",
        comparison_rows,
        list(comparison_rows[0]),
    )
    _write_csv(output / "route_plans.csv", route_rows, list(route_rows[0]))
    _write_csv(
        output / "independent_seed_stability.csv",
        stability_rows,
        list(stability_rows[0]),
    )

    seed_summary_rows: list[dict[str, object]] = []
    for layout_id in [record.provenance.layout_id for record in records]:
        for k in range(min_k, min(max_k, next(
            len(record.layout.room_ids)
            for record in records
            if record.provenance.layout_id == layout_id
        )) + 1):
            rows = [
                row
                for row in stability_rows
                if row["layout_id"] == layout_id and row["k"] == k
            ]
            main_delta = float(
                next(
                    row["p95_delta_s"]
                    for row in comparison_rows
                    if row["layout_id"] == layout_id and row["k"] == k
                )
            )
            deltas = np.array([float(row["p95_delta_s"]) for row in rows])
            seed_summary_rows.append(
                {
                    "layout_id": layout_id,
                    "k": k,
                    "independent_seeds": len(rows),
                    "seeds_matching_main_direction": int(
                        np.sum(np.sign(deltas) == np.sign(main_delta))
                    ),
                    "min_p95_delta_s": float(np.min(deltas)),
                    "max_p95_delta_s": float(np.max(deltas)),
                    "mean_p95_delta_s": float(np.mean(deltas)),
                    "sd_p95_delta_s": float(np.std(deltas, ddof=1)),
                }
            )
    _write_csv(
        output / "independent_seed_summary.csv",
        seed_summary_rows,
        list(seed_summary_rows[0]),
    )

    building_rows: list[dict[str, object]] = []
    aggregate_rows: list[dict[str, object]] = []
    for record in records:
        cells = [
            row
            for row in comparison_rows
            if row["layout_id"] == record.provenance.layout_id
        ]
        changes = np.array([float(row["p95_change_percent"]) for row in cells])
        building_rows.append(
            {
                "layout_id": record.provenance.layout_id,
                "service_rooms": len(record.layout.room_ids),
                "k_cells": len(cells),
                "mean_p95_change_percent_across_k": float(np.mean(changes)),
                "median_p95_change_percent_across_k": float(np.median(changes)),
                "min_p95_change_percent_across_k": float(np.min(changes)),
                "max_p95_change_percent_across_k": float(np.max(changes)),
                "cells_topology_lower_p95": int(np.sum(changes < 0)),
                "cells_practically_equivalent_plus_minus_2_percent": int(
                    np.sum(np.abs(changes) <= 2.0)
                ),
            }
        )
        aggregate_rows.append(
            {
                "layout_id": record.provenance.layout_id,
                "cells": len(cells),
                "median_p95_change_percent": float(np.median(changes)),
                "min_p95_change_percent": float(np.min(changes)),
                "max_p95_change_percent": float(np.max(changes)),
                "cells_topology_lower_p95": int(np.sum(changes < 0)),
                "cells_all_10_blocks_agree": int(
                    sum(float(row["block_direction_agreement"]) == 1.0 for row in cells)
                ),
            }
        )
    _write_csv(output / "building_effects.csv", building_rows, list(building_rows[0]))
    _write_csv(output / "aggregate_summary.csv", aggregate_rows, list(aggregate_rows[0]))

    k_summary_rows: list[dict[str, object]] = []
    for k in sorted({int(row["k"]) for row in comparison_rows}):
        cells = [row for row in comparison_rows if int(row["k"]) == k]
        changes = np.array([float(row["p95_change_percent"]) for row in cells])
        deltas = np.array([float(row["p95_delta_s"]) for row in cells])
        k_summary_rows.append(
            {
                "k": k,
                "buildings": len(cells),
                "mean_p95_change_percent": float(np.mean(changes)),
                "median_p95_change_percent": float(np.median(changes)),
                "mean_p95_delta_s": float(np.mean(deltas)),
                "median_p95_delta_s": float(np.median(deltas)),
                "cells_topology_lower_beyond_2_percent": int(np.sum(changes < -2.0)),
                "cells_within_plus_minus_2_percent": int(np.sum(np.abs(changes) <= 2.0)),
                "cells_topology_higher_beyond_2_percent": int(np.sum(changes > 2.0)),
            }
        )
    _write_csv(output / "k_specific_summary.csv", k_summary_rows, list(k_summary_rows[0]))

    building_effects = np.array(
        [float(row["mean_p95_change_percent_across_k"]) for row in building_rows]
    )
    bootstrap_rng = np.random.default_rng(_seed("building_bootstrap", base_seed))
    bootstrap_means = np.mean(
        bootstrap_rng.choice(
            building_effects,
            size=(10000, len(building_effects)),
            replace=True,
        ),
        axis=1,
    )
    building_wins = int(np.sum(building_effects < 0))
    win_interval = _wilson_interval(building_wins, len(building_effects))
    cell_changes = np.array(
        [float(row["p95_change_percent"]) for row in comparison_rows]
    )
    benchmark_summary = {
        "primary_estimand": (
            "Equal-weight mean across buildings of each building's mean relative P95 change across tested K values"
        ),
        "buildings": len(building_effects),
        "mean_building_effect_percent": float(np.mean(building_effects)),
        "median_building_effect_percent": float(np.median(building_effects)),
        "bootstrap_95_interval_percent": [
            float(np.quantile(bootstrap_means, 0.025, method="linear")),
            float(np.quantile(bootstrap_means, 0.975, method="linear")),
        ],
        "bootstrap_resamples": 10000,
        "buildings_topology_lower_mean_p95": building_wins,
        "building_win_proportion": building_wins / len(building_effects),
        "building_win_proportion_wilson_95_interval": list(win_interval),
        "cell_practical_equivalence_band_percent": [-2.0, 2.0],
        "cells_topology_lower_beyond_2_percent": int(np.sum(cell_changes < -2.0)),
        "cells_within_plus_minus_2_percent": int(np.sum(np.abs(cell_changes) <= 2.0)),
        "cells_topology_higher_beyond_2_percent": int(np.sum(cell_changes > 2.0)),
        "k_specific_summary_file": "k_specific_summary.csv",
    }
    (output / "benchmark_summary.json").write_text(
        json.dumps(benchmark_summary, indent=2) + "\n", encoding="utf-8"
    )

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    room_count_by_layout = {
        record.provenance.layout_id: len(record.layout.room_ids) for record in records
    }
    _draw_effect_heatmap(
        comparison_rows,
        room_count_by_layout,
        figures / "real_layout_p95_change_heatmap.png",
    )
    _draw_building_dot_plot(
        building_rows,
        figures / "building_effect_dot_plot.png",
    )
    _draw_qc_overlays(records, figures / "fixed_hash_qc_graph_overlays.png")

    input_files = sorted(path for path in input_dir.resolve().iterdir() if path.is_file())
    input_hash_rows = [
        {
            "filename": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in input_files
    ]
    _write_csv(output / "input_sha256.csv", input_hash_rows, list(input_hash_rows[0]))
    protocol = {
        "study_label": "real-layout geometry with simulated task and mobility times",
        "claim_boundary": (
            "This run tests algorithm behavior on documented building geometry; "
            "it is not a validation of real emergency completion times or operational safety."
        ),
        "layouts_included": [record.provenance.layout_id for record in records],
        "layout_selection": "Every valid row in layouts.csv was included; the runner performs no outcome-based filtering.",
        "n_main": n_main,
        "n_stability_per_seed": n_stability,
        "blocks": blocks,
        "k_range": [min_k, max_k],
        "eligible_room_count_range": [min_rooms, max_rooms],
        "base_seed": base_seed,
        "stability_seed_labels": list(DEFAULT_STABILITY_SEEDS),
        "simulation_source": "simulation.py",
        "simulation_sha256": sha256_file(simulation_dir.resolve() / "simulation.py"),
        "adapter_sha256": sha256_file(Path(__file__).with_name("real_layouts.py")),
        "runner_sha256": sha256_file(Path(__file__)),
        "stochastic_parameters": {
            "base_walk_speed_m_per_s": simulation.BASE_WALK_SPEED_MPS,
            "expected_service_seconds": (
                f"{simulation.ROOM_TIME_INTERCEPT_S} + "
                f"{simulation.ROOM_TIME_PER_M2_S} * area_m2"
            ),
            "room_noise_cv": simulation.ROOM_NOISE_CV,
            "facility_service_cv": simulation.FACILITY_SERVICE_CV,
            "facility_mobility_cv": simulation.FACILITY_MOBILITY_CV,
            "team_speed_cv": simulation.TEAM_SPEED_CV,
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "canonicalization": (
            "Within each layout, rooms are ordered by x_m, y_m, area_m2, then source node ID and renamed ROOM_0001...; "
            "corridors are ordered by x_m, y_m, then source node ID and renamed CORRIDOR_0001.... The depot is DEPOT."
        ),
        "figure_ordering": (
            "Heatmap and building plot rows are ordered by service-room count then anonymous layout ID; "
            "QC overlays are the two lowest selection hashes in each room-count stratum."
        ),
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    lower = sum(float(row["p95_delta_s"]) < 0 for row in comparison_rows)
    total = len(comparison_rows)
    median_change = float(
        np.median([float(row["p95_change_percent"]) for row in comparison_rows])
    )
    (output / "study_summary.md").write_text(
        "\n".join(
            [
                "# Real-layout geometry extension",
                "",
                "All documented layouts in the input were analyzed. Geometry is empirical; task and mobility times remain simulated.",
                "",
                f"The prespecified equal-building primary effect was {benchmark_summary['mean_building_effect_percent']:+.2f}% (95% building-bootstrap interval {benchmark_summary['bootstrap_95_interval_percent'][0]:+.2f}% to {benchmark_summary['bootstrap_95_interval_percent'][1]:+.2f}%). The median building effect was {benchmark_summary['median_building_effect_percent']:+.2f}% and {building_wins}/{len(building_effects)} buildings had a negative mean effect.",
                "",
                f"Across {total} layout-by-team-count cells, topology-balanced routing had a lower modeled P95 in {lower} cells. The median P95 change was {median_change:+.2f}%.",
                "",
                "These are descriptive, within-model results. They do not establish real emergency response times, safety, or deployment readiness.",
                "",
            ]
        ),
        encoding="utf-8",
    )
if __name__ == "__main__":
    args = parse_args()
    run(
        args.input_dir,
        args.output,
        args.simulation_dir,
        args.n_main,
        args.n_stability,
        args.blocks,
        args.min_k,
        args.max_k,
        args.min_rooms,
        args.max_rooms,
        args.base_seed,
    )
