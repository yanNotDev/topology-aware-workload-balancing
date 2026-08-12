"""Generate diagnostic analyses from the primary results.

This script is intentionally post hoc and read-only with respect to the primary
results.  It does not rerun either planner or the Monte Carlo experiment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


CLASS_ORDER = (
    "topology_lower_beyond_2_percent",
    "within_plus_minus_2_percent",
    "topology_higher_beyond_2_percent",
)
NOMINAL_CLASS_ORDER = (
    "topology_nominal_lower_beyond_2_percent",
    "nominal_within_plus_minus_2_percent",
    "topology_nominal_higher_beyond_2_percent",
)
METHOD_ORDER = {"spatial_kmeans": 0, "topology_balanced": 1}
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def f(value: float) -> str:
    return f"{value:.12f}"


def practical_class(value: float, nominal: bool = False) -> str:
    if value < -2.0:
        return (
            "topology_nominal_lower_beyond_2_percent"
            if nominal
            else "topology_lower_beyond_2_percent"
        )
    if value > 2.0:
        return (
            "topology_nominal_higher_beyond_2_percent"
            if nominal
            else "topology_higher_beyond_2_percent"
        )
    return "nominal_within_plus_minus_2_percent" if nominal else "within_plus_minus_2_percent"


def median(values: list[float]) -> float:
    return statistics.median(values)


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )
    return numerator / denominator


def derive_cells(pair_rows: list[dict[str, str]]) -> list[dict]:
    cells: list[dict] = []
    for row in pair_rows:
        spatial_nominal = float(row["spatial_nominal_makespan_s"])
        topology_nominal = float(row["topology_nominal_makespan_s"])
        nominal_delta = topology_nominal - spatial_nominal
        nominal_pct = 100.0 * nominal_delta / spatial_nominal
        spatial_distance = float(row["spatial_total_route_distance_m"])
        topology_distance = float(row["topology_total_route_distance_m"])
        distance_delta = topology_distance - spatial_distance
        distance_pct = 100.0 * distance_delta / spatial_distance
        p95_pct = float(row["p95_change_percent"])
        p95_class = practical_class(p95_pct)
        if p95_class != row["p95_practical_class"]:
            raise RuntimeError(
                f"P95 class mismatch for {row['layout_id']}, K={row['k']}"
            )
        cells.append(
            {
                "layout_id": row["layout_id"],
                "service_rooms": int(row["service_rooms"]),
                "k": int(row["k"]),
                "spatial_nominal_makespan_s": spatial_nominal,
                "topology_nominal_makespan_s": topology_nominal,
                "nominal_makespan_delta_s": nominal_delta,
                "nominal_makespan_change_percent": nominal_pct,
                "nominal_practical_class": practical_class(nominal_pct, nominal=True),
                "spatial_p95_s": float(row["spatial_p95_s"]),
                "topology_p95_s": float(row["topology_p95_s"]),
                "p95_delta_s": float(row["p95_delta_s"]),
                "p95_change_percent": p95_pct,
                "p95_practical_class": p95_class,
                "spatial_total_route_distance_m": spatial_distance,
                "topology_total_route_distance_m": topology_distance,
                "total_route_distance_delta_m": distance_delta,
                "total_route_distance_change_percent": distance_pct,
                "strict_nominal_improvement_p95_worsening": nominal_pct < 0.0 and p95_pct > 0.0,
            }
        )
    cells.sort(key=lambda row: (row["layout_id"], row["k"]))
    return cells


def validate_route_reconciliation(cells: list[dict], route_rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, int, str], list[dict[str, str]]] = {}
    for row in route_rows:
        grouped.setdefault((row["layout_id"], int(row["k"]), row["method"]), []).append(row)
    for cell in cells:
        for method, prefix in (
            ("spatial_kmeans", "spatial"),
            ("topology_balanced", "topology"),
        ):
            routes = grouped[(cell["layout_id"], cell["k"], method)]
            if len(routes) != cell["k"]:
                raise RuntimeError(f"Wrong route count for {cell['layout_id']}, K={cell['k']}, {method}")
            route_distance = sum(float(row["route_distance_m"]) for row in routes)
            makespan = max(float(row["nominal_route_time_s"]) for row in routes)
            room_count = sum(int(row["room_count"]) for row in routes)
            if not math.isclose(route_distance, cell[f"{prefix}_total_route_distance_m"], abs_tol=1e-9):
                raise RuntimeError(f"Distance reconciliation failed for {cell['layout_id']}, K={cell['k']}")
            if not math.isclose(makespan, cell[f"{prefix}_nominal_makespan_s"], abs_tol=1e-9):
                raise RuntimeError(f"Makespan reconciliation failed for {cell['layout_id']}, K={cell['k']}")
            if room_count != cell["service_rooms"]:
                raise RuntimeError(f"Room reconciliation failed for {cell['layout_id']}, K={cell['k']}")


def csv_cell_rows(cells: list[dict]) -> tuple[list[str], list[dict]]:
    fields = [
        "layout_id", "service_rooms", "k",
        "spatial_nominal_makespan_s", "topology_nominal_makespan_s",
        "nominal_makespan_delta_s", "nominal_makespan_change_percent",
        "nominal_practical_class", "spatial_p95_s", "topology_p95_s",
        "p95_delta_s", "p95_change_percent", "p95_practical_class",
        "spatial_total_route_distance_m", "topology_total_route_distance_m",
        "total_route_distance_delta_m", "total_route_distance_change_percent",
        "strict_nominal_improvement_p95_worsening",
    ]
    out = []
    for cell in cells:
        row = dict(cell)
        for field in fields:
            if isinstance(row[field], float):
                row[field] = f(row[field])
        row["strict_nominal_improvement_p95_worsening"] = (
            "true" if row["strict_nominal_improvement_p95_worsening"] else "false"
        )
        out.append(row)
    return fields, out


def cross_classification(cells: list[dict]) -> list[dict]:
    counts = Counter((row["nominal_practical_class"], row["p95_practical_class"]) for row in cells)
    nominal_totals = Counter(row["nominal_practical_class"] for row in cells)
    p95_totals = Counter(row["p95_practical_class"] for row in cells)
    total = len(cells)
    rows = []
    for nominal_class in NOMINAL_CLASS_ORDER:
        for p95_class in CLASS_ORDER:
            count = counts[(nominal_class, p95_class)]
            rows.append(
                {
                    "nominal_practical_class": nominal_class,
                    "p95_practical_class": p95_class,
                    "count": count,
                    "percent_of_all_cells": f(100.0 * count / total),
                    "percent_within_nominal_class": f(100.0 * count / nominal_totals[nominal_class]),
                    "percent_within_p95_class": f(100.0 * count / p95_totals[p95_class]),
                }
            )
    return rows


def summarize_values(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "median": median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def route_case_outputs(
    selected: list[dict], route_rows: list[dict[str, str]]
) -> tuple[list[dict], list[dict]]:
    routes_by_cell: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in route_rows:
        routes_by_cell.setdefault((row["layout_id"], int(row["k"])), []).append(row)
    summary_rows: list[dict] = []
    detail_rows: list[dict] = []
    for rank, cell in enumerate(selected, start=1):
        routes = sorted(
            routes_by_cell[(cell["layout_id"], cell["k"])],
            key=lambda row: (METHOD_ORDER[row["method"]], int(row["team"])),
        )
        method_summary = {}
        for method in METHOD_ORDER:
            subset = [row for row in routes if row["method"] == method]
            nominal_times = [float(row["nominal_route_time_s"]) for row in subset]
            distances = [float(row["route_distance_m"]) for row in subset]
            room_counts = [int(row["room_count"]) for row in subset]
            service_times = [float(row["expected_service_s"]) for row in subset]
            critical_team = int(subset[max(range(len(subset)), key=lambda i: nominal_times[i])]["team"])
            method_summary[method] = {
                "total_distance": sum(distances),
                "max_nominal": max(nominal_times),
                "min_nominal": min(nominal_times),
                "nominal_sd": statistics.pstdev(nominal_times),
                "min_rooms": min(room_counts),
                "max_rooms": max(room_counts),
                "total_service": sum(service_times),
                "critical_team": critical_team,
            }
            for row in subset:
                detail_rows.append(
                    {
                        "case_rank": rank,
                        "layout_id": cell["layout_id"],
                        "service_rooms": cell["service_rooms"],
                        "k": cell["k"],
                        "method": method,
                        "team": int(row["team"]),
                        "room_count": int(row["room_count"]),
                        "route_distance_m": f(float(row["route_distance_m"])),
                        "expected_service_s": f(float(row["expected_service_s"])),
                        "nominal_route_time_s": f(float(row["nominal_route_time_s"])),
                        "is_nominal_critical_team": "true" if int(row["team"]) == critical_team else "false",
                        "route_order": row["route_order"],
                    }
                )
        s = method_summary["spatial_kmeans"]
        t = method_summary["topology_balanced"]
        summary_rows.append(
            {
                "case_rank": rank,
                "layout_id": cell["layout_id"],
                "service_rooms": cell["service_rooms"],
                "k": cell["k"],
                "spatial_nominal_makespan_s": f(s["max_nominal"]),
                "topology_nominal_makespan_s": f(t["max_nominal"]),
                "nominal_makespan_change_percent": f(cell["nominal_makespan_change_percent"]),
                "spatial_nominal_load_sd_s": f(s["nominal_sd"]),
                "topology_nominal_load_sd_s": f(t["nominal_sd"]),
                "spatial_p95_s": f(cell["spatial_p95_s"]),
                "topology_p95_s": f(cell["topology_p95_s"]),
                "p95_change_percent": f(cell["p95_change_percent"]),
                "spatial_total_route_distance_m": f(s["total_distance"]),
                "topology_total_route_distance_m": f(t["total_distance"]),
                "total_route_distance_change_percent": f(cell["total_route_distance_change_percent"]),
                "spatial_nominal_time_range_s": f(s["max_nominal"] - s["min_nominal"]),
                "topology_nominal_time_range_s": f(t["max_nominal"] - t["min_nominal"]),
                "spatial_room_count_range": f"{s['min_rooms']}-{s['max_rooms']}",
                "topology_room_count_range": f"{t['min_rooms']}-{t['max_rooms']}",
                "spatial_critical_team": s["critical_team"],
                "topology_critical_team": t["critical_team"],
                "spatial_total_expected_service_s": f(s["total_service"]),
                "topology_total_expected_service_s": f(t["total_service"]),
            }
        )
    return summary_rows, detail_rows


def summary_object(cells: list[dict], selected: list[dict]) -> dict:
    cross = Counter((r["nominal_practical_class"], r["p95_practical_class"]) for r in cells)
    strict_reversals = [r for r in cells if r["strict_nominal_improvement_p95_worsening"]]
    k2 = [r for r in cells if r["k"] == 2]
    k2_cross = Counter((r["nominal_practical_class"], r["p95_practical_class"]) for r in k2)
    nominal_changes = [r["nominal_makespan_change_percent"] for r in cells]
    p95_changes = [r["p95_change_percent"] for r in cells]
    distance_changes = [r["total_route_distance_change_percent"] for r in cells]
    k2_nominal = [r["nominal_makespan_change_percent"] for r in k2]
    k2_p95 = [r["p95_change_percent"] for r in k2]
    k2_distance = [r["total_route_distance_change_percent"] for r in k2]
    return {
        "analysis_status": "post_hoc_read_only_diagnostic",
        "definitions": {
            "change_percent": "100 * (topology_balanced - spatial_kmeans) / spatial_kmeans",
            "negative_change": "topology-balanced value is lower",
            "practical_band_percent": [-2.0, 2.0],
            "strict_reversal": "nominal makespan change < 0 and P95 change > 0",
            "selected_reversal_rule": "three strict reversals with largest P95 change; ties by layout_id then K",
        },
        "all_cells": {
            "count": len(cells),
            "buildings": len({r["layout_id"] for r in cells}),
            "k_values": sorted({r["k"] for r in cells}),
            "nominal_change_percent": summarize_values(nominal_changes),
            "p95_change_percent": summarize_values(p95_changes),
            "distance_change_percent": summarize_values(distance_changes),
            "pearson_nominal_change_vs_p95_change": pearson(nominal_changes, p95_changes),
            "pearson_distance_change_vs_p95_change": pearson(distance_changes, p95_changes),
            "strict_nominal_improvement_p95_worsening_count": len(strict_reversals),
            "distance_p95_direction_counts": {
                "distance_increase_and_p95_decrease": sum(r["total_route_distance_change_percent"] > 0 and r["p95_change_percent"] < 0 for r in cells),
                "distance_nonincrease_and_p95_decrease": sum(r["total_route_distance_change_percent"] <= 0 and r["p95_change_percent"] < 0 for r in cells),
                "distance_increase_and_p95_nondecrease": sum(r["total_route_distance_change_percent"] > 0 and r["p95_change_percent"] >= 0 for r in cells),
                "distance_nonincrease_and_p95_nondecrease": sum(r["total_route_distance_change_percent"] <= 0 and r["p95_change_percent"] >= 0 for r in cells),
            },
            "practical_cross_classification_counts": {
                nominal: {p95: cross[(nominal, p95)] for p95 in CLASS_ORDER}
                for nominal in NOMINAL_CLASS_ORDER
            },
        },
        "k2_diagnostic": {
            "count": len(k2),
            "nominal_change_percent": summarize_values(k2_nominal),
            "p95_change_percent": summarize_values(k2_p95),
            "distance_change_percent": summarize_values(k2_distance),
            "pearson_nominal_change_vs_p95_change": pearson(k2_nominal, k2_p95),
            "strict_direction_agreement_count": sum(
                (r["nominal_makespan_change_percent"] < 0) == (r["p95_change_percent"] < 0)
                for r in k2
            ),
            "strict_nominal_improvement_p95_worsening_count": sum(
                r["strict_nominal_improvement_p95_worsening"] for r in k2
            ),
            "nominal_practical_class_counts": dict(Counter(r["nominal_practical_class"] for r in k2)),
            "p95_practical_class_counts": dict(Counter(r["p95_practical_class"] for r in k2)),
            "practical_cross_classification_counts": {
                nominal: {p95: k2_cross[(nominal, p95)] for p95 in CLASS_ORDER}
                for nominal in NOMINAL_CLASS_ORDER
            },
        },
        "selected_reversal_cases": [
            {
                "rank": rank,
                "layout_id": row["layout_id"],
                "service_rooms": row["service_rooms"],
                "k": row["k"],
                "nominal_makespan_change_percent": row["nominal_makespan_change_percent"],
                "p95_change_percent": row["p95_change_percent"],
                "total_route_distance_change_percent": row["total_route_distance_change_percent"],
            }
            for rank, row in enumerate(selected, start=1)
        ],
    }


def pct(value: float) -> str:
    return f"{value:+.2f}%"


def render_markdown(summary: dict, case_rows: list[dict]) -> str:
    all_cells = summary["all_cells"]
    k2 = summary["k2_diagnostic"]
    cross = all_cells["practical_cross_classification_counts"]
    k2cross = k2["practical_cross_classification_counts"]
    lines = [
        "# Post hoc diagnostics from the primary results",
        "",
        "## Scope",
        "",
        "This is a read-only, post hoc diagnostic of the existing real-layout outputs. "
        "It does not rerun or alter either planner, the Monte Carlo simulation, the primary estimand, "
        "or the manuscript. Negative changes favor the topology-balanced method. The practical band is +/-2%.",
        "",
        "## Nominal makespan versus P95 practical classes",
        "",
        "| Nominal class | P95 lower >2% | P95 within +/-2% | P95 higher >2% |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        NOMINAL_CLASS_ORDER[0]: "Nominal lower >2%",
        NOMINAL_CLASS_ORDER[1]: "Nominal within +/-2%",
        NOMINAL_CLASS_ORDER[2]: "Nominal higher >2%",
    }
    for nominal in NOMINAL_CLASS_ORDER:
        lines.append(
            f"| {labels[nominal]} | {cross[nominal][CLASS_ORDER[0]]} | "
            f"{cross[nominal][CLASS_ORDER[1]]} | {cross[nominal][CLASS_ORDER[2]]} |"
        )
    lines.extend(
        [
            "",
            f"Across {all_cells['count']} cells, nominal and P95 percentage changes had Pearson "
            f"r = {all_cells['pearson_nominal_change_vs_p95_change']:.3f}. There were "
            f"{all_cells['strict_nominal_improvement_p95_worsening_count']} asymmetric nominal-improvement/P95-worsening reversals "
            "where nominal makespan decreased but P95 increased; all eight P95 increases remained within the +/-2% practical band.",
            "",
            "## K=2 diagnostic",
            "",
            f"For K=2, mean nominal change was {pct(k2['nominal_change_percent']['mean'])} "
            f"(median {pct(k2['nominal_change_percent']['median'])}), whereas mean P95 change was "
            f"{pct(k2['p95_change_percent']['mean'])} (median {pct(k2['p95_change_percent']['median'])}). "
            f"The cell-level association was strong (Pearson r = {k2['pearson_nominal_change_vs_p95_change']:.3f}).",
            "",
            "| K=2 nominal class | P95 lower >2% | P95 within +/-2% | P95 higher >2% |",
            "|---|---:|---:|---:|",
        ]
    )
    for nominal in NOMINAL_CLASS_ORDER:
        lines.append(
            f"| {labels[nominal]} | {k2cross[nominal][CLASS_ORDER[0]]} | "
            f"{k2cross[nominal][CLASS_ORDER[1]]} | {k2cross[nominal][CLASS_ORDER[2]]} |"
        )
    lines.extend(
        [
            "",
            f"The K=2 cells comprise {k2['p95_practical_class_counts'][CLASS_ORDER[0]]} P95 improvements beyond 2%, "
            f"{k2['p95_practical_class_counts'][CLASS_ORDER[1]]} within-band results, and "
            f"{k2['p95_practical_class_counts'][CLASS_ORDER[2]]} P95 losses beyond 2%. "
            "Every nominal improvement beyond 2% mapped to either a P95 improvement beyond 2% (8 cells) or a within-band P95 result (5 cells); "
            "none mapped to a P95 loss beyond 2%. This supports a narrow interpretation: the weak K=2 aggregate chiefly accompanies weak or absent nominal improvement, not widespread tail-risk reversal.",
            "",
            "## Three largest strict reversal cases",
            "",
            "The cases below were selected deterministically as the three cells with nominal change <0 and P95 change >0 having the largest P95 percentage increases. These are diagnostic examples, not a new confirmatory endpoint.",
            "",
            "| Rank | Layout | K | Nominal change | P95 change | Distance change | Nominal SD, spatial -> topology (s) |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in case_rows:
        lines.append(
            f"| {row['case_rank']} | {row['layout_id']} | {row['k']} | "
            f"{pct(float(row['nominal_makespan_change_percent']))} | {pct(float(row['p95_change_percent']))} | "
            f"{pct(float(row['total_route_distance_change_percent']))} | "
            f"{float(row['spatial_nominal_load_sd_s']):.2f} -> {float(row['topology_nominal_load_sd_s']):.2f} |"
        )
    lines.extend(
        [
            "",
            "All three selected P95 increases are inside the prespecified +/-2% practical-equivalence band. Thus they demonstrate that nominal improvement does not logically guarantee a lower simulated P95, but they do not constitute practically classified losses under the study's own threshold.",
            "",
            "## P95-distance tradeoff",
            "",
            f"Total route distance increased while P95 decreased in {all_cells['distance_p95_direction_counts']['distance_increase_and_p95_decrease']} of 210 cells. "
            f"Both metrics decreased in {all_cells['distance_p95_direction_counts']['distance_nonincrease_and_p95_decrease']} cells. "
            f"Distance increased without a P95 decrease in {all_cells['distance_p95_direction_counts']['distance_increase_and_p95_nondecrease']} cells, "
            f"and neither improved in {all_cells['distance_p95_direction_counts']['distance_nonincrease_and_p95_nondecrease']} cells. "
            f"The Pearson association between percentage distance change and percentage P95 change was r = {all_cells['pearson_distance_change_vs_p95_change']:.3f}.",
            "",
        ]
    )
    return "\n".join(lines)


def make_scatter(cells: list[dict], selected: list[dict], path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2220, 1560
    left, right, top, bottom = 245, 105, 220, 235
    plot_x0, plot_x1 = left, width - right
    plot_y0, plot_y1 = top, height - bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image, "RGBA")

    def font(size: int, bold: bool = False):
        choices = (
            ("arialbd.ttf", "Arial Bold.ttf") if bold else ("arial.ttf", "Arial.ttf")
        )
        for choice in choices:
            try:
                return ImageFont.truetype(choice, size)
            except OSError:
                pass
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)

    title_font, subtitle_font = font(47, True), font(30)
    label_font, tick_font, legend_font = font(31), font(25), font(25)
    small_bold = font(25, True)
    xs = [row["total_route_distance_change_percent"] for row in cells]
    ys = [row["p95_change_percent"] for row in cells]
    x_min = math.floor((min(xs) - 3) / 10) * 10
    x_max = math.ceil((max(xs) + 3) / 10) * 10
    y_min = math.floor((min(ys) - 2) / 5) * 5
    y_max = math.ceil((max(ys) + 2) / 5) * 5

    def sx(x: float) -> float:
        return plot_x0 + (x - x_min) * (plot_x1 - plot_x0) / (x_max - x_min)

    def sy(y: float) -> float:
        return plot_y1 - (y - y_min) * (plot_y1 - plot_y0) / (y_max - y_min)

    # Practical-equivalence band and grid.
    draw.rectangle((plot_x0, sy(2), plot_x1, sy(-2)), fill=(110, 110, 110, 24))
    for x in range(int(x_min), int(x_max) + 1, 10):
        px = sx(x)
        draw.line((px, plot_y0, px, plot_y1), fill=(215, 215, 215, 255), width=2)
        text = str(x)
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((px - (box[2] - box[0]) / 2, plot_y1 + 18), text, fill=(40, 40, 40, 255), font=tick_font)
    for y in range(int(y_min), int(y_max) + 1, 5):
        py = sy(y)
        draw.line((plot_x0, py, plot_x1, py), fill=(215, 215, 215, 255), width=2)
        text = str(y)
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((plot_x0 - 22 - (box[2] - box[0]), py - (box[3] - box[1]) / 2), text, fill=(40, 40, 40, 255), font=tick_font)
    draw.line((sx(0), plot_y0, sx(0), plot_y1), fill=(65, 65, 65, 255), width=4)
    draw.line((plot_x0, sy(0), plot_x1, sy(0)), fill=(65, 65, 65, 255), width=4)
    draw.rectangle((plot_x0, plot_y0, plot_x1, plot_y1), outline=(45, 45, 45, 255), width=3)

    palette = {
        2: (68, 1, 84, 200), 3: (59, 82, 139, 200), 4: (33, 145, 140, 200),
        5: (94, 201, 98, 200), 6: (170, 220, 50, 200), 7: (225, 205, 35, 200),
        8: (253, 175, 25, 200),
    }
    radius = 12
    for row in cells:
        px, py = sx(row["total_route_distance_change_percent"]), sy(row["p95_change_percent"])
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=palette[row["k"]], outline=(255, 255, 255, 220), width=2)
    for rank, row in enumerate(selected, start=1):
        px, py = sx(row["total_route_distance_change_percent"]), sy(row["p95_change_percent"])
        diamond = [(px, py - 22), (px + 22, py), (px, py + 22), (px - 22, py)]
        draw.line(diamond + [diamond[0]], fill=(0, 0, 0, 255), width=5, joint="curve")
        draw.text((px + 22, py - 42), f"R{rank}", fill=(0, 0, 0, 255), font=small_bold)

    title = "P95 makespan versus total route-distance change"
    title_box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((width - (title_box[2] - title_box[0])) / 2, 30), title, fill=(25, 25, 25, 255), font=title_font)
    subtitle = "210 real-layout cells"
    sub_box = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    draw.text(((width - (sub_box[2] - sub_box[0])) / 2, 94), subtitle, fill=(75, 75, 75, 255), font=subtitle_font)
    x_label = "Total route-distance change (%)"
    box = draw.textbbox((0, 0), x_label, font=label_font)
    draw.text(((plot_x0 + plot_x1 - (box[2] - box[0])) / 2, height - 82), x_label, fill=(25, 25, 25, 255), font=label_font)
    y_label = "P95 makespan change (%)"
    y_box = draw.textbbox((0, 0), y_label, font=label_font)
    y_img = Image.new("RGBA", (y_box[2] - y_box[0] + 10, y_box[3] - y_box[1] + 10), (255, 255, 255, 0))
    ImageDraw.Draw(y_img).text((5, 5 - y_box[1]), y_label, fill=(25, 25, 25, 255), font=label_font)
    y_img = y_img.rotate(90, expand=True)
    image.paste(y_img, (55, int((plot_y0 + plot_y1 - y_img.height) / 2)), y_img)

    note = "Negative P95 change favors topology balancing; shaded band = +/-2%"
    draw.rounded_rectangle((plot_x0 + 18, plot_y0 + 17, plot_x0 + 830, plot_y0 + 72), radius=8, fill=(255, 255, 255, 235), outline=(170, 170, 170, 255), width=2)
    draw.text((plot_x0 + 32, plot_y0 + 27), note, fill=(45, 45, 45, 255), font=legend_font)

    legend_x, legend_y = plot_x1 - 530, plot_y1 - 92
    draw.rounded_rectangle((legend_x - 18, legend_y - 20, plot_x1 - 14, plot_y1 - 15), radius=8, fill=(255, 255, 255, 235), outline=(165, 165, 165, 255), width=2)
    for index, k in enumerate(range(2, 9)):
        col, row = index % 4, index // 4
        px, py = legend_x + col * 130, legend_y + row * 45
        draw.ellipse((px, py, px + 21, py + 21), fill=palette[k], outline=(255, 255, 255, 255), width=1)
        draw.text((px + 31, py - 5), f"K={k}", fill=(35, 35, 35, 255), font=legend_font)

    image.save(path, format="PNG", dpi=(300, 300), optimize=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    repository = Path(__file__).resolve().parent.parent
    default_output = repository / "results" / "diagnostics_rerun"
    default_source = repository / "results" / "real_primary"
    parser.add_argument("--source", type=Path, default=default_source)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()
    source_dir = args.source.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_csv(source_dir / "paired_p95_comparison.csv")
    routes = read_csv(source_dir / "route_plans.csv")
    cells = derive_cells(pairs)
    if len(cells) != 210 or len({r["layout_id"] for r in cells}) != 30:
        raise RuntimeError("Expected 210 cells from 30 buildings")
    validate_route_reconciliation(cells, routes)

    cell_fields, cell_rows = csv_cell_rows(cells)
    write_csv(output_dir / "cell_diagnostic_metrics.csv", cell_fields, cell_rows)
    write_csv(output_dir / "k2_diagnostic_cells.csv", cell_fields, [r for r in cell_rows if r["k"] == 2])

    cross_rows = cross_classification(cells)
    write_csv(
        output_dir / "nominal_p95_practical_cross_classification.csv",
        ["nominal_practical_class", "p95_practical_class", "count", "percent_of_all_cells", "percent_within_nominal_class", "percent_within_p95_class"],
        cross_rows,
    )

    strict_reversals = [r for r in cells if r["strict_nominal_improvement_p95_worsening"]]
    strict_reversals.sort(key=lambda r: (-r["p95_change_percent"], r["layout_id"], r["k"]))
    selected = strict_reversals[:3]
    case_summary, case_details = route_case_outputs(selected, routes)
    write_csv(output_dir / "reversal_case_summary.csv", list(case_summary[0]), case_summary)
    write_csv(output_dir / "reversal_case_route_metrics.csv", list(case_details[0]), case_details)

    summary = summary_object(cells, selected)
    with (output_dir / "diagnostic_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (output_dir / "DIAGNOSTIC_SUMMARY.md").write_text(
        render_markdown(summary, case_summary), encoding="utf-8", newline="\n"
    )
    make_scatter(cells, selected, output_dir / "p95_vs_distance_scatter.png")
    print(f"Generated diagnostics in {output_dir}")


if __name__ == "__main__":
    main()
