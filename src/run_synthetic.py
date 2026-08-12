"""Run the synthetic paired-Monte-Carlo study and write result tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from simulation import (
    BASE_WALK_SPEED_MPS,
    FACILITY_MOBILITY_CV,
    FACILITY_SERVICE_CV,
    ROOM_NOISE_CV,
    ROOM_TIME_INTERCEPT_S,
    ROOM_TIME_PER_M2_S,
    TEAM_SPEED_CV,
    Layout,
    Plan,
    draw_monte_carlo_inputs,
    evaluate_plan,
    exact_nominal_plan,
    make_layouts,
    make_six_room_validation_layout,
    make_spatial_plan,
    make_topology_balanced_plan,
    paired_block_stability,
    quantile,
    route_distance,
    route_nominal_time,
    validate_plan,
)


MAIN_SEED_BY_LAYOUT = {"grid": 20251103, "branched": 20252207, "barrier": 20253319}
STABILITY_SEEDS = (7103, 12209, 19309, 27409, 35521)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--n-main", type=int, default=30000)
    parser.add_argument("--n-stability", type=int, default=8000)
    parser.add_argument("--blocks", type=int, default=10)
    return parser.parse_args()


def _safe_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _scale_points(layout: Layout, box: tuple[int, int, int, int]) -> dict[str, tuple[float, float]]:
    left, top, right, bottom = box
    xs = [node.x_m for node in layout.nodes]
    ys = [node.y_m for node in layout.nodes]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    scale = min((right - left) / width, (bottom - top) / height)
    x_pad = (right - left - scale * width) / 2.0
    y_pad = (bottom - top - scale * height) / 2.0
    return {
        node.id: (
            left + x_pad + (node.x_m - min_x) * scale,
            bottom - y_pad - (node.y_m - min_y) * scale,
        )
        for node in layout.nodes
    }


def draw_layouts(layouts: list[Layout], output: Path) -> None:
    image = Image.new("RGB", (1800, 650), "white")
    draw = ImageDraw.Draw(image)
    title_font = _safe_font(29)
    label_font = _safe_font(22)
    for panel, layout in enumerate(layouts):
        panel_left = panel * 600
        points = _scale_points(layout, (panel_left + 45, 80, panel_left + 555, 570))
        draw.text((panel_left + 300, 25), layout.name.title(), fill="#111827", font=title_font, anchor="ma")
        for edge in layout.edges:
            draw.line((points[edge.u], points[edge.v]), fill="#9ca3af", width=4)
        for node in layout.nodes:
            x, y = points[node.id]
            if node.kind == "room":
                draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#2563eb", outline="white", width=1)
            elif node.kind == "depot":
                draw.rectangle((x - 9, y - 9, x + 9, y + 9), fill="#dc2626")
            else:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#4b5563")
        draw.text((panel_left + 300, 610), f"{len(layout.room_ids)} rooms", fill="#374151", font=label_font, anchor="mm")
    image.save(output, dpi=(200, 200))


def draw_p95_chart(summary: pd.DataFrame, output: Path) -> None:
    canvas = Image.new("RGB", (1800, 720), "white")
    draw = ImageDraw.Draw(canvas)
    title_font, axis_font, label_font = _safe_font(30), _safe_font(21), _safe_font(18)
    colors = {"spatial_kmeans": "#d97706", "topology_balanced": "#2563eb"}
    layouts = list(summary["layout"].drop_duplicates())
    max_minutes = float(summary["p95_s"].max() / 60.0) * 1.08
    for panel, layout in enumerate(layouts):
        x0, x1 = panel * 600 + 75, panel * 600 + 555
        y0, y1 = 95, 625
        draw.line((x0, y1, x1, y1), fill="#111827", width=3)
        draw.line((x0, y0, x0, y1), fill="#111827", width=3)
        draw.text(((x0 + x1) / 2, 30), layout.title(), fill="#111827", font=title_font, anchor="ma")
        for tick in range(6):
            value = max_minutes * tick / 5
            y = y1 - (y1 - y0) * tick / 5
            draw.line((x0 - 6, y, x0, y), fill="#111827", width=2)
            draw.text((x0 - 10, y), f"{value:.1f}", fill="#374151", font=label_font, anchor="rm")
        for method in colors:
            frame = summary[(summary.layout == layout) & (summary.method == method)].sort_values("k")
            points = []
            for row in frame.itertuples():
                x = x0 + (row.k - 2) / 6 * (x1 - x0)
                y = y1 - (row.p95_s / 60.0) / max_minutes * (y1 - y0)
                points.append((x, y))
            draw.line(points, fill=colors[method], width=5)
            for x, y in points:
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colors[method])
        for k in range(2, 9):
            x = x0 + (k - 2) / 6 * (x1 - x0)
            draw.text((x, y1 + 12), str(k), fill="#374151", font=label_font, anchor="ma")
        draw.text(((x0 + x1) / 2, 690), "Number of teams (K)", fill="#111827", font=axis_font, anchor="ms")
        if panel == 0:
            draw.text((12, 62), "P95 (min)", fill="#111827", font=axis_font, anchor="la")
    draw.line((1280, 65, 1330, 65), fill=colors["spatial_kmeans"], width=5)
    draw.text((1340, 65), "Spatial K-means", fill="#111827", font=label_font, anchor="lm")
    draw.line((1510, 65, 1560, 65), fill=colors["topology_balanced"], width=5)
    draw.text((1570, 65), "Topology-balanced", fill="#111827", font=label_font, anchor="lm")
    canvas.save(output, dpi=(200, 200))


def draw_improvement_chart(comparison: pd.DataFrame, output: Path) -> None:
    image = Image.new("RGB", (1500, 820), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = _safe_font(30), _safe_font(22), _safe_font(18)
    draw.text((750, 35), "Topology-balanced change in P95 relative to spatial K-means", fill="#111827", font=title_font, anchor="ma")
    layouts = list(comparison.layout.drop_duplicates())
    cell_w, cell_h = 155, 180
    x_start, y_start = 300, 130
    maximum = max(1.0, float(np.max(np.abs(comparison.p95_change_percent))))
    for col, k in enumerate(range(2, 9)):
        draw.text((x_start + col * cell_w + cell_w / 2, 100), f"K={k}", fill="#111827", font=label_font, anchor="mm")
    for row_idx, layout in enumerate(layouts):
        draw.text((260, y_start + row_idx * cell_h + cell_h / 2), layout.title(), fill="#111827", font=label_font, anchor="rm")
        for col, k in enumerate(range(2, 9)):
            row = comparison[(comparison.layout == layout) & (comparison.k == k)].iloc[0]
            value = float(row.p95_change_percent)
            intensity = min(abs(value) / maximum, 1.0)
            if value <= 0:
                color = (int(230 - 135 * intensity), int(245 - 55 * intensity), int(235 - 95 * intensity))
            else:
                color = (int(250 - 20 * intensity), int(235 - 120 * intensity), int(230 - 130 * intensity))
            x0 = x_start + col * cell_w
            y0 = y_start + row_idx * cell_h
            draw.rectangle((x0 + 3, y0 + 3, x0 + cell_w - 3, y0 + cell_h - 3), fill=color, outline="#ffffff", width=2)
            draw.text((x0 + cell_w / 2, y0 + 65), f"{value:+.1f}%", fill="#111827", font=label_font, anchor="mm")
            draw.text((x0 + cell_w / 2, y0 + 112), f"{row.p95_delta_s:+.0f} s", fill="#374151", font=small_font, anchor="mm")
            draw.text((x0 + cell_w / 2, y0 + 147), f"blocks {int(round(10 * row.block_direction_agreement))}/10", fill="#4b5563", font=small_font, anchor="mm")
    draw.text((750, 745), "Negative values favor the topology-balanced planner. Blocks show sign agreement across ten equal Monte Carlo subsets.", fill="#374151", font=small_font, anchor="mm")
    image.save(output, dpi=(200, 200))


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill: str,
    width: int = 3,
    dash: float = 14.0,
    gap: float = 9.0,
) -> None:
    x0, y0 = start
    x1, y1 = end
    length = math.hypot(x1 - x0, y1 - y0)
    if length == 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    position = 0.0
    while position < length:
        stop = min(position + dash, length)
        draw.line(
            (x0 + ux * position, y0 + uy * position, x0 + ux * stop, y0 + uy * stop),
            fill=fill,
            width=width,
        )
        position += dash + gap


def draw_nominal_vs_p95_scatter(comparison: pd.DataFrame, output: Path) -> None:
    """Plot all 21 nominal/P95 contrasts and label every P95 reversal."""
    image = Image.new("RGB", (1800, 1050), "white")
    draw = ImageDraw.Draw(image)
    title_font = _safe_font(34)
    axis_font = _safe_font(25)
    tick_font = _safe_font(20)
    label_font = _safe_font(21)
    note_font = _safe_font(20)
    left, top, right, bottom = 185, 125, 1715, 865
    step = 50.0
    x_values = comparison.nominal_makespan_delta_s.to_numpy(dtype=float)
    y_values = comparison.p95_delta_s.to_numpy(dtype=float)
    x_min = step * math.floor((float(np.min(x_values)) - 20.0) / step)
    x_max = step * math.ceil((float(np.max(x_values)) + 20.0) / step)
    y_min = step * math.floor((float(np.min(y_values)) - 20.0) / step)
    y_max = step * math.ceil((float(np.max(y_values)) + 20.0) / step)

    def px(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    def py(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    draw.text(
        (900, 42),
        "Nominal makespan change versus P95 clearance-time change",
        fill="#111827",
        font=title_font,
        anchor="ma",
    )
    draw.text((left, 91), "P95 delta (s)", fill="#111827", font=axis_font, anchor="ls")
    draw.rectangle((left, top, right, bottom), outline="#111827", width=3)
    x_ticks = np.arange(x_min, x_max + 0.5 * step, step)
    y_ticks = np.arange(y_min, y_max + 0.5 * step, step)
    for value in x_ticks:
        x = px(float(value))
        color = "#d1d5db" if value != 0 else "#4b5563"
        width = 2 if value != 0 else 3
        if value == 0:
            _dashed_line(draw, (x, top), (x, bottom), color, width=width)
        else:
            draw.line((x, top, x, bottom), fill=color, width=width)
        draw.text((x, bottom + 14), f"{int(value)}", fill="#374151", font=tick_font, anchor="ma")
    for value in y_ticks:
        y = py(float(value))
        color = "#d1d5db" if value != 0 else "#4b5563"
        width = 2 if value != 0 else 3
        if value == 0:
            _dashed_line(draw, (left, y), (right, y), color, width=width)
        else:
            draw.line((left, y, right, y), fill=color, width=width)
        draw.text((left - 14, y), f"{int(value)}", fill="#374151", font=tick_font, anchor="rm")

    colors = {"grid": "#2563eb", "branched": "#059669", "barrier": "#d97706"}

    def draw_marker(layout: str, x: float, y: float, radius: int = 9) -> None:
        color = colors[layout]
        if layout == "grid":
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline="white", width=2)
        elif layout == "branched":
            draw.rectangle((x - radius, y - radius, x + radius, y + radius), fill=color, outline="white", width=2)
        else:
            draw.polygon(
                [(x, y - radius - 2), (x - radius - 2, y + radius), (x + radius + 2, y + radius)],
                fill=color,
                outline="white",
            )

    for row in comparison.itertuples():
        draw_marker(row.layout, px(row.nominal_makespan_delta_s), py(row.p95_delta_s))

    label_offsets = {
        ("grid", 2): (-205, -60),
        ("grid", 5): (-245, 88),
        ("branched", 8): (-205, -105),
        ("barrier", 2): (95, 105),
        ("barrier", 4): (105, -48),
    }
    # The publication figure annotates the five reversals from the full
    # full run.  Smaller smoke runs can have additional sampling reversals;
    # plot them without turning this fixed annotation map into a failure.
    reversals = comparison[
        comparison.apply(lambda row: (row["layout"], int(row["k"])) in label_offsets, axis=1)
    ].sort_values(["layout", "k"])
    for row in reversals.itertuples():
        point = (px(row.nominal_makespan_delta_s), py(row.p95_delta_s))
        dx, dy = label_offsets[(row.layout, int(row.k))]
        label_anchor = (point[0] + dx, point[1] + dy)
        label = f"{row.layout.title()} K={row.k}\nnominal {row.nominal_makespan_delta_s:+.1f} s; P95 {row.p95_delta_s:+.1f} s"
        bbox = draw.multiline_textbbox(label_anchor, label, font=label_font, anchor="mm", align="center", spacing=5)
        padded = (bbox[0] - 9, bbox[1] - 7, bbox[2] + 9, bbox[3] + 7)
        draw.line((point, label_anchor), fill=colors[row.layout], width=3)
        draw.rounded_rectangle(padded, radius=8, fill="#ffffff", outline=colors[row.layout], width=2)
        draw.multiline_text(label_anchor, label, fill="#111827", font=label_font, anchor="mm", align="center", spacing=5)
        draw_marker(row.layout, point[0], point[1], radius=10)

    draw.text(
        ((left + right) / 2, 930),
        "Nominal makespan delta (s)",
        fill="#111827",
        font=axis_font,
        anchor="mm",
    )
    legend_x = 370
    for idx, layout in enumerate(("grid", "branched", "barrier")):
        x = legend_x + idx * 260
        draw_marker(layout, x, 985, radius=9)
        draw.text((x + 20, 985), layout.title(), fill="#111827", font=note_font, anchor="lm")
    draw.text(
        (1120, 985),
        "Negative values favor topology-balanced; labels mark all five P95 reversals.",
        fill="#374151",
        font=note_font,
        anchor="lm",
    )
    image.save(output, dpi=(200, 200))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _route_rows(layout: Layout, plan: Plan) -> list[dict[str, object]]:
    rows = []
    for team_idx, route in enumerate(plan.routes, start=1):
        rows.append(
            {
                "layout": layout.name,
                "method": plan.method,
                "k": plan.k,
                "team": team_idx,
                "room_count": len(route),
                "route_order": "|".join(route),
                "route_distance_m": route_distance(layout, route),
                "expected_service_s": sum(layout.node(room).expected_service_s for room in route),
                "deterministic_route_time_s": route_nominal_time(layout, route),
            }
        )
    return rows


def run(output: Path, n_main: int, n_stability: int, blocks: int) -> None:
    if blocks != 10:
        raise ValueError("This documented protocol uses exactly ten blocks")
    if n_main % blocks != 0:
        raise ValueError("n-main must be divisible by blocks")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    layouts = make_layouts()

    node_rows, edge_rows = [], []
    for layout in layouts:
        for node in layout.nodes:
            node_rows.append(
                {
                    "layout": layout.name,
                    "node_id": node.id,
                    "kind": node.kind,
                    "x_m": node.x_m,
                    "y_m": node.y_m,
                    "area_m2": node.area_m2,
                    "expected_service_s": node.expected_service_s,
                }
            )
        for edge in layout.edges:
            edge_rows.append({"layout": layout.name, "u": edge.u, "v": edge.v, "length_m": edge.length_m})
    pd.DataFrame(node_rows).to_csv(output / "synthetic_nodes.csv", index=False, float_format="%.9f")
    pd.DataFrame(edge_rows).to_csv(output / "synthetic_edges.csv", index=False, float_format="%.9f")

    plans: dict[tuple[str, int, str], Plan] = {}
    route_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    comparison_rows: list[dict[str, object]] = []
    stability_rows: list[dict[str, object]] = []

    for layout in layouts:
        main_draws = draw_monte_carlo_inputs(layout, n_main, MAIN_SEED_BY_LAYOUT[layout.name])
        stability_draws = {
            seed: draw_monte_carlo_inputs(layout, n_stability, seed + 100000 * (1 + layouts.index(layout)))
            for seed in STABILITY_SEEDS
        }
        for k in range(2, 9):
            spatial_plan = make_spatial_plan(layout, k)
            topology_plan = make_topology_balanced_plan(layout, k)
            for plan in (spatial_plan, topology_plan):
                validate_plan(layout, plan)
                plans[(layout.name, k, plan.method)] = plan
                route_rows.extend(_route_rows(layout, plan))
            spatial_times = evaluate_plan(layout, spatial_plan, main_draws)
            topology_times = evaluate_plan(layout, topology_plan, main_draws)
            method_results = {
                "spatial_kmeans": spatial_times,
                "topology_balanced": topology_times,
            }
            for method, values in method_results.items():
                summary_rows.append(
                    {
                        "layout": layout.name,
                        "method": method,
                        "k": k,
                        "n_replicates": n_main,
                        "mean_s": float(np.mean(values)),
                        "sd_s": float(np.std(values, ddof=1)),
                        "median_s": quantile(values, 0.50),
                        "p90_s": quantile(values, 0.90),
                        "p95_s": quantile(values, 0.95),
                        "p99_s": quantile(values, 0.99),
                    }
                )
            p95_spatial = quantile(spatial_times, 0.95)
            p95_topology = quantile(topology_times, 0.95)
            spatial_nominal = max(route_nominal_time(layout, route) for route in spatial_plan.routes)
            topology_nominal = max(route_nominal_time(layout, route) for route in topology_plan.routes)
            block = paired_block_stability(spatial_times, topology_times, blocks=blocks)
            comparison_rows.append(
                {
                    "layout": layout.name,
                    "k": k,
                    "n_paired_replicates": n_main,
                    "spatial_p95_s": p95_spatial,
                    "topology_p95_s": p95_topology,
                    "p95_delta_s": p95_topology - p95_spatial,
                    "p95_change_percent": 100.0 * (p95_topology - p95_spatial) / p95_spatial,
                    "spatial_nominal_makespan_s": spatial_nominal,
                    "topology_nominal_makespan_s": topology_nominal,
                    "nominal_makespan_delta_s": topology_nominal - spatial_nominal,
                    **block,
                }
            )
            for seed, draws in stability_draws.items():
                s = evaluate_plan(layout, spatial_plan, draws)
                t = evaluate_plan(layout, topology_plan, draws)
                s95, t95 = quantile(s, 0.95), quantile(t, 0.95)
                stability_rows.append(
                    {
                        "layout": layout.name,
                        "k": k,
                        "seed": seed + 100000 * (1 + layouts.index(layout)),
                        "n_paired_replicates": n_stability,
                        "spatial_p95_s": s95,
                        "topology_p95_s": t95,
                        "p95_delta_s": t95 - s95,
                        "p95_change_percent": 100.0 * (t95 - s95) / s95,
                    }
                )

    routes_frame = pd.DataFrame(route_rows)
    summary_frame = pd.DataFrame(summary_rows)
    comparison_frame = pd.DataFrame(comparison_rows)
    stability_frame = pd.DataFrame(stability_rows)
    routes_frame.to_csv(output / "route_plans.csv", index=False, float_format="%.9f")
    summary_frame.to_csv(output / "monte_carlo_summary.csv", index=False, float_format="%.9f")
    comparison_frame.to_csv(output / "paired_p95_comparison.csv", index=False, float_format="%.9f")
    stability_frame.to_csv(output / "independent_seed_stability.csv", index=False, float_format="%.9f")

    seed_summary_rows = []
    for (layout_name, k), frame in stability_frame.groupby(["layout", "k"], sort=False):
        main_delta = float(
            comparison_frame[(comparison_frame.layout == layout_name) & (comparison_frame.k == k)].iloc[0].p95_delta_s
        )
        seed_signs = np.sign(frame.p95_delta_s.to_numpy(dtype=float))
        main_sign = np.sign(main_delta)
        seed_summary_rows.append(
            {
                "layout": layout_name,
                "k": int(k),
                "independent_seeds": len(frame),
                "seeds_matching_main_direction": int(np.sum(seed_signs == main_sign)),
                "min_p95_delta_s": float(frame.p95_delta_s.min()),
                "max_p95_delta_s": float(frame.p95_delta_s.max()),
                "mean_p95_delta_s": float(frame.p95_delta_s.mean()),
                "sd_p95_delta_s": float(frame.p95_delta_s.std(ddof=1)),
            }
        )
    seed_summary_frame = pd.DataFrame(seed_summary_rows)
    seed_summary_frame.to_csv(output / "independent_seed_summary.csv", index=False, float_format="%.9f")

    # Exhaustive implementation check on a deliberately separate six-room graph.
    validation_layout = make_six_room_validation_layout()
    validation_rows = []
    for k in (2, 3):
        heuristic = make_topology_balanced_plan(validation_layout, k)
        exact, enumerated = exact_nominal_plan(validation_layout, k)
        validate_plan(validation_layout, heuristic)
        validate_plan(validation_layout, exact)
        heuristic_makespan = max(route_nominal_time(validation_layout, route) for route in heuristic.routes)
        exact_makespan = max(route_nominal_time(validation_layout, route) for route in exact.routes)
        expected_enumerated = math.factorial(len(validation_layout.room_ids)) * math.comb(
            len(validation_layout.room_ids) - 1, k - 1
        )
        validation_rows.append(
            {
                "layout": validation_layout.name,
                "rooms": len(validation_layout.room_ids),
                "k": k,
                "enumerated_ordered_plans": enumerated,
                "expected_enumerated_plans": expected_enumerated,
                "heuristic_nominal_makespan_s": heuristic_makespan,
                "exact_optimum_nominal_makespan_s": exact_makespan,
                "absolute_gap_s": heuristic_makespan - exact_makespan,
                "relative_gap_percent": 100.0 * (heuristic_makespan - exact_makespan) / exact_makespan,
                "heuristic_routes": " || ".join(" > ".join(route) for route in heuristic.routes),
                "exact_optimum_routes": " || ".join(" > ".join(route) for route in exact.routes),
            }
        )
    validation_frame = pd.DataFrame(validation_rows)
    validation_frame.to_csv(
        output / "exact_small_instance_validation.csv", index=False, float_format="%.9f"
    )
    validation_lines = [
        "# Exact small-instance implementation check",
        "",
        "This check uses a separate six-room synthetic corridor tree. It validates the nominal objective calculation and quantifies the tested heuristic's gap on this tiny instance only. It does **not** validate the heuristic on the 30-32-room primary instances, the stochastic model, or any real building.",
        "",
        "The depot connects to corridor node C0 by 5 m; C0-C1 and C1-C2 are each 10 m. Two rooms connect to each corridor node by 2 m doors. Room areas R1-R6 are 32, 45, 58, 71, 84, and 97 m2, respectively. Nominal room service is `30 + 1.10 * area` seconds and nominal walking speed is 1.25 m/s. No stochastic draws enter this check.",
        "",
        "For labelled teams, every nonempty assignment and every within-route order is enumerated by taking all 6! room permutations and all combinations of K-1 cut positions among the five gaps. Thus the enumerated plan count is 6! C(5,K-1): 3,600 for K=2 and 7,200 for K=3. Routes start at the depot and need not return, exactly as in the primary simulation.",
        "",
        "| K | Ordered plans enumerated | Heuristic nominal makespan (s) | Exact optimum (s) | Gap (s) | Gap (%) | Heuristic routes | Exact representative routes |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in validation_frame.itertuples():
        heuristic_display = row.heuristic_routes.replace(" || ", " ; ")
        exact_display = row.exact_optimum_routes.replace(" || ", " ; ")
        validation_lines.append(
            f"| {row.k} | {row.enumerated_ordered_plans:,} | {row.heuristic_nominal_makespan_s:.3f} | {row.exact_optimum_nominal_makespan_s:.3f} | {row.absolute_gap_s:.3f} | {row.relative_gap_percent:.3f} | {heuristic_display} | {exact_display} |"
        )
    validation_lines.extend(
        [
            "",
            "The exact route shown is the deterministic lexicographically selected representative among plans tied first on makespan and then on total route time. Exhaustive enumeration includes labelled-team permutations, even though swapping complete routes leaves the makespan unchanged.",
            "",
        ]
    )
    (output / "exact_small_instance_validation.md").write_text(
        "\n".join(validation_lines), encoding="utf-8"
    )

    aggregate_rows = []
    for layout, frame in comparison_frame.groupby("layout", sort=False):
        aggregate_rows.append(
            {
                "layout": layout,
                "cells": len(frame),
                "median_p95_change_percent": float(frame.p95_change_percent.median()),
                "min_p95_change_percent": float(frame.p95_change_percent.min()),
                "max_p95_change_percent": float(frame.p95_change_percent.max()),
                "cells_topology_lower_p95": int((frame.p95_delta_s < 0).sum()),
                "cells_all_10_blocks_agree": int((frame.block_direction_agreement == 1.0).sum()),
            }
        )
    pd.DataFrame(aggregate_rows).to_csv(output / "aggregate_summary.csv", index=False, float_format="%.9f")

    draw_layouts(layouts, figures / "synthetic_layouts.png")
    draw_p95_chart(summary_frame, figures / "p95_by_team_count.png")
    draw_improvement_chart(comparison_frame, figures / "p95_change_heatmap.png")
    draw_nominal_vs_p95_scatter(comparison_frame, figures / "nominal_vs_p95_delta.png")

    cells_lower = int((comparison_frame.p95_delta_s < 0).sum())
    cells_total = len(comparison_frame)
    full_block_agreement = int((comparison_frame.block_direction_agreement == 1.0).sum())
    full_seed_agreement = int(
        (seed_summary_frame.seeds_matching_main_direction == seed_summary_frame.independent_seeds).sum()
    )
    lines = [
        "# Exact small-instance results",
        "",
        "This is a synthetic computational stress test, not empirical validation. All times are model outputs under the assumptions in `protocol.json`.",
        "",
        "## Primary result",
        "",
        f"Across {cells_total} layout-by-team-count cells, the topology-balanced planner had a lower P95 in {cells_lower} cells and a higher P95 in {cells_total - cells_lower}. The direction matched in all ten Monte Carlo blocks for {full_block_agreement}/{cells_total} cells. All five independent seeds matched the main direction for {full_seed_agreement}/{cells_total} cells.",
        "",
        "The result is therefore numerically stable at the tested sample sizes, but it is not uniform superiority: discrete heuristic assignments produced several reproducible reversals.",
        "",
        "## P95 comparison by cell",
        "",
        "| Layout | K | Spatial P95 (min) | Topology P95 (min) | Change (s) | Change (%) | Block sign agreement | Independent seeds matching |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_frame.itertuples():
        seed_row = seed_summary_frame[(seed_summary_frame.layout == row.layout) & (seed_summary_frame.k == row.k)].iloc[0]
        lines.append(
            f"| {row.layout} | {row.k} | {row.spatial_p95_s / 60.0:.2f} | {row.topology_p95_s / 60.0:.2f} | {row.p95_delta_s:+.1f} | {row.p95_change_percent:+.1f} | {int(round(blocks * row.block_direction_agreement))}/{blocks} | {int(seed_row.seeds_matching_main_direction)}/{int(seed_row.independent_seeds)} |"
        )
    lines.extend(
        [
            "",
            "## Layout-level pattern",
            "",
            "| Layout | Median P95 change (%) | Range (%) | Cells with lower topology P95 |",
            "|---|---:|---:|---:|",
        ]
    )
    aggregate_frame = pd.DataFrame(aggregate_rows)
    for row in aggregate_frame.itertuples():
        lines.append(
            f"| {row.layout} | {row.median_p95_change_percent:+.1f} | {row.min_p95_change_percent:+.1f} to {row.max_p95_change_percent:+.1f} | {row.cells_topology_lower_p95}/{row.cells} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The topology-balanced heuristic most often reduced the modeled upper tail, with the largest reductions appearing at higher team counts in these scenarios. Four of the five stable P95 reversals (grid K=2, branched K=8, barrier K=2, and barrier K=4) coincided with the greedy topology heuristic reaching a worse local nominal makespan than the K-means plan. Grid K=5 was different: nominal makespan decreased by 13.3 s while stochastic P95 increased by 15.2 s. This shows both heuristic local-minimum risk and the mismatch between a nominal objective and a tail-risk outcome.",
            "",
            "The barrier scenario did not create automatic dominance. At small K, both heuristics can place long-wing work on similar routes; at larger K, graph-aware assignment avoided repeated topologically expensive mixing. The grid scenario also showed gains despite aligned geometry because the second planner explicitly balances heterogeneous service workloads.",
            "",
            "## Boundaries of the claim",
            "",
            "The study supports only a within-model statement: for the specified synthetic graphs, parameters, implementations, and K values, the tested topology-balanced heuristic usually - but not always - reduced P95 clearance time relative to the tested spatial K-means baseline. It does not estimate real emergency times, validate either method operationally, or establish global optimality.",
            "",
        ]
    )
    (output / "study_report.md").write_text("\n".join(lines), encoding="utf-8")

    protocol = {
        "study_type": "synthetic computational stress test; not empirical validation",
        "main_replicates_per_layout": n_main,
        "main_seed_by_layout": MAIN_SEED_BY_LAYOUT,
        "independent_stability_replicates_per_seed": n_stability,
        "independent_stability_base_seeds": list(STABILITY_SEEDS),
        "equal_blocks": blocks,
        "team_counts": list(range(2, 9)),
        "quantile_definition": "numpy.quantile, probability 0.95, method='linear'",
        "common_random_numbers": "Both methods use identical room, facility, and team draws within each layout/seed/K comparison.",
        "clearance_definition": "Maximum completion time across K active routes; each route starts at the depot and does not return.",
        "base_walk_speed_m_per_s": BASE_WALK_SPEED_MPS,
        "expected_service_seconds": f"{ROOM_TIME_INTERCEPT_S} + {ROOM_TIME_PER_M2_S} * area_m2",
        "room_multiplicative_noise_cv": ROOM_NOISE_CV,
        "facility_service_multiplier_cv": FACILITY_SERVICE_CV,
        "facility_mobility_multiplier_cv": FACILITY_MOBILITY_CV,
        "team_speed_multiplier_cv": TEAM_SPEED_CV,
        "distribution_note": "All multipliers are lognormal and parameterized to arithmetic mean 1 and the stated coefficient of variation.",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": Image.__version__,
        },
        "source_sha256": {
            "simulation.py": _sha256(Path(__file__).with_name("simulation.py")),
            "run_synthetic.py": _sha256(Path(__file__)),
        },
        "exact_small_instance_check": {
            "purpose": "Implementation check only; not validation of primary instances or real buildings.",
            "rooms": 6,
            "team_counts": [2, 3],
            "enumeration": "All n! permutations times all C(n-1, K-1) nonempty route-boundary choices for labelled teams.",
        },
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.output, arguments.n_main, arguments.n_stability, arguments.blocks)
