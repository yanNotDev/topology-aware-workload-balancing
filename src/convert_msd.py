"""Screen, select, and convert MSD graph JSONs using the study rules.

This program never imports or runs either planner. It produces CSV
inputs plus a complete screening log before comparative outcomes are opened.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


PROTOCOL_VERSION = "real-layout-v1"
SERVICE_SUBTYPES = frozenset(
    {
        "ROOM",
        "BATHROOM",
        "KITCHEN",
        "LIVING_DINING",
        "BEDROOM",
        "STOREROOM",
        "LIVING_ROOM",
        "DINING",
        "KITCHEN_DINING",
    }
)
TRANSIT_SUBTYPES = frozenset(
    {"CORRIDOR", "CORRIDORS_AND_HALLS", "ELEVATOR", "STAIRCASE"}
)
REMOVED_SUBTYPES = frozenset({"BALCONY", "VOID", "SHAFT", "TERRACE"})
ALLOWED_CONNECTIVITY = frozenset({"door", "passage", "entrance"})
MIN_EDGE_LENGTH_M = 1e-6
STRATA = (("16-24", 16, 24), ("25-39", 25, 39), ("40-100", 40, 100))
SOURCE_REFERENCE = (
    "Jabi, W. (2025). Modified Swiss Dwellings JSON Dataset (Version 1) "
    "[Data set]. Zenodo. https://doi.org/10.5281/zenodo.17294451; derived "
    "from Modified Swiss Dwellings."
)
SOURCE_URL = "https://doi.org/10.5281/zenodo.17294451"
LICENSE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"
SCALE_METHOD = (
    "Metric centroids and room areas supplied by MSD JSON; every edge is the "
    "straight-line centroid-to-centroid distance because connector coordinates "
    "are absent (centroid-network approximation)."
)


@dataclass
class Candidate:
    graph_path: Path
    graph_sha256: str
    layout_id: str
    site_id: str
    building_id: str
    floor_id: str
    plan_id: str
    service_rooms: int
    transit_nodes: int
    retained_edges: int
    removed_nodes: int
    pruned_unreachable_transit_nodes: int
    depot_source_id: str
    depot_incident_entrances: int
    depot_total_degree: int
    stratum: str
    selection_hash: str
    eligibility: str
    exclusion_reason: str
    screening_detail: str
    selection_status: str = "not_evaluated"


@dataclass
class Materialized:
    candidate: Candidate
    layout_row: dict[str, object]
    node_rows: list[dict[str, object]]
    edge_rows: list[dict[str, object]]
    depot_candidate_rows: list[dict[str, object]]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selection_hash(layout_id: str) -> str:
    return _sha256_bytes(f"{PROTOCOL_VERSION}|{layout_id}".encode("utf-8"))


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    rendered = str(value).strip()
    return rendered if rendered else None


def _stable_id(value: Any, field: str) -> str:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"missing_or_invalid_{field}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"missing_or_invalid_{field}")
        return str(int(value))
    rendered = str(value).strip()
    if not rendered:
        raise ValueError(f"missing_or_invalid_{field}")
    return rendered


def _finite(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"missing_or_invalid_{field}") from exc
    if not math.isfinite(result):
        raise ValueError(f"missing_or_invalid_{field}")
    return result


def _subtype(attributes: dict[str, Any]) -> str | None:
    value = _text(attributes.get("entity_subtype"))
    return value.upper() if value else None


def _geometry_points(attributes: dict[str, Any]) -> list[tuple[float, float]]:
    raw = attributes.get("geometry")
    if not isinstance(raw, list) or not raw:
        raise ValueError("missing_polygon_geometry")
    if isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], list):
        raw = raw[0]
    points: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, list) or len(point) < 2:
            raise ValueError("invalid_polygon_geometry")
        candidate = (_finite(point[0], "polygon_x"), _finite(point[1], "polygon_y"))
        if not points or candidate != points[-1]:
            points.append(candidate)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3 or len(set(points)) < 3:
        raise ValueError("degenerate_polygon_geometry")
    twice_area = abs(
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
    )
    if twice_area <= 1e-10:
        raise ValueError("degenerate_polygon_geometry")
    return points


def _orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> int:
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    tolerance = 1e-10 * max(1.0, abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]), abs(c[0]), abs(c[1]))
    if abs(cross) <= tolerance:
        return 0
    return 1 if cross > 0 else -1


def _on_segment(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> bool:
    tolerance = 1e-9
    return (
        min(a[0], b[0]) - tolerance <= p[0] <= max(a[0], b[0]) + tolerance
        and min(a[1], b[1]) - tolerance <= p[1] <= max(a[1], b[1]) + tolerance
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    return (
        (o1 == 0 and _on_segment(a, b, c))
        or (o2 == 0 and _on_segment(a, b, d))
        or (o3 == 0 and _on_segment(c, d, a))
        or (o4 == 0 and _on_segment(c, d, b))
    )


def _validate_simple_polygon(points: list[tuple[float, float]]) -> None:
    n = len(points)
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        if a == b:
            raise ValueError("degenerate_polygon_edge")
        for j in range(i + 1, n):
            if j == i or j == (i + 1) % n or (j + 1) % n == i:
                continue
            c, d = points[j], points[(j + 1) % n]
            if _segments_intersect(a, b, c, d):
                raise ValueError("self_intersecting_polygon")


def _stratum(room_count: int) -> str:
    for label, minimum, maximum in STRATA:
        if minimum <= room_count <= maximum:
            return label
    return "outside_16_100"


def _reachable(start: str, nodes: set[str], edges: list[tuple[str, str]]) -> set[str]:
    adjacency = {node: [] for node in nodes}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    reached = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in reached:
                reached.add(neighbor)
                stack.append(neighbor)
    return reached


def _failure(
    path: Path,
    graph_hash: str,
    properties: dict[str, Any] | None,
    reason: str,
    detail: str = "",
    *,
    room_count: int = 0,
    transit_count: int = 0,
    retained_edges: int = 0,
    removed_nodes: int = 0,
    pruned_unreachable_transit_nodes: int = 0,
) -> Candidate:
    properties = properties or {}
    floor = _text(properties.get("floor_id")) or path.stem.removesuffix("_graph")
    layout_id = f"msd-floor-{floor}"
    return Candidate(
        graph_path=path,
        graph_sha256=graph_hash,
        layout_id=layout_id,
        site_id=_text(properties.get("site_id")) or "",
        building_id=_text(properties.get("building_id")) or "",
        floor_id=floor,
        plan_id=_text(properties.get("plan_id")) or "",
        service_rooms=room_count,
        transit_nodes=transit_count,
        retained_edges=retained_edges,
        removed_nodes=removed_nodes,
        pruned_unreachable_transit_nodes=pruned_unreachable_transit_nodes,
        depot_source_id="",
        depot_incident_entrances=0,
        depot_total_degree=0,
        stratum=_stratum(room_count),
        selection_hash=_selection_hash(layout_id),
        eligibility="excluded",
        exclusion_reason=reason,
        screening_detail=detail,
        selection_status="excluded",
    )


def analyze_graph(path: Path, *, materialize: bool = False) -> Candidate | Materialized:
    payload = path.read_bytes()
    graph_hash = _sha256_bytes(payload)
    properties: dict[str, Any] | None = None
    try:
        graph = json.loads(payload)
        if not isinstance(graph, dict):
            raise ValueError("root_not_object")
        properties = graph.get("properties")
        vertices = graph.get("vertices")
        edges = graph.get("edges")
        if not isinstance(properties, dict):
            raise ValueError("properties_not_object")
        if not isinstance(vertices, dict):
            raise ValueError("vertices_not_object")
        if not isinstance(edges, dict):
            raise ValueError("edges_not_object")
        site_id = _stable_id(properties.get("site_id"), "site_id")
        building_id = _stable_id(properties.get("building_id"), "building_id")
        floor_id = _stable_id(properties.get("floor_id"), "floor_id")
        plan_id = _stable_id(properties.get("plan_id"), "plan_id")
    except (json.JSONDecodeError, ValueError) as exc:
        return _failure(path, graph_hash, properties, "schema_or_json_error", str(exc))

    layout_id = f"msd-floor-{floor_id}"
    retained: dict[str, dict[str, Any]] = {}
    kinds: dict[str, str] = {}
    subtypes: dict[str, str] = {}
    geometry_hashes: dict[str, str] = {}
    removed_nodes = 0
    unknown_subtypes: set[str] = set()
    try:
        for source_id, attributes in vertices.items():
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("invalid_source_vertex_id")
            if not isinstance(attributes, dict):
                raise ValueError(f"vertex_not_object:{source_id}")
            subtype = _subtype(attributes)
            if subtype is None or subtype in REMOVED_SUBTYPES:
                removed_nodes += 1
                continue
            if subtype in SERVICE_SUBTYPES:
                kind = "room"
            elif subtype in TRANSIT_SUBTYPES:
                kind = "corridor"
            else:
                unknown_subtypes.add(subtype)
                continue
            x = _finite(attributes.get("x"), f"x:{source_id}")
            y = _finite(attributes.get("y"), f"y:{source_id}")
            if kind == "room":
                area = _finite(attributes.get("area"), f"area:{source_id}")
                if area <= 0:
                    raise ValueError(f"nonpositive_room_area:{source_id}")
                points = _geometry_points(attributes)
                _validate_simple_polygon(points)
                geometry_hashes[source_id] = _sha256_bytes(
                    json.dumps(points, separators=(",", ":")).encode("utf-8")
                )
            else:
                area = 0.0
                raw_geometry = attributes.get("geometry", [])
                geometry_hashes[source_id] = _sha256_bytes(
                    json.dumps(raw_geometry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
                )
            retained[source_id] = {
                **attributes,
                "_x": x,
                "_y": y,
                "_area": area,
            }
            kinds[source_id] = kind
            subtypes[source_id] = subtype
    except (TypeError, ValueError) as exc:
        return _failure(path, graph_hash, properties, "invalid_vertex_or_polygon", str(exc))
    if unknown_subtypes:
        return _failure(
            path,
            graph_hash,
            properties,
            "unmapped_semantic_subtype",
            "|".join(sorted(unknown_subtypes)),
        )

    service_ids = {node for node, kind in kinds.items() if kind == "room"}
    transit_ids = {node for node, kind in kinds.items() if kind == "corridor"}
    room_count, transit_count = len(service_ids), len(transit_ids)
    if room_count < 16:
        return _failure(
            path,
            graph_hash,
            properties,
            "fewer_than_16_service_rooms",
            room_count=room_count,
            transit_count=transit_count,
            removed_nodes=removed_nodes,
        )
    if room_count > 100:
        return _failure(
            path,
            graph_hash,
            properties,
            "more_than_100_service_rooms",
            room_count=room_count,
            transit_count=transit_count,
            removed_nodes=removed_nodes,
        )

    degree = Counter()
    entrance_degree = Counter()
    retained_edge_records: list[tuple[str, str, str, str, float]] = []
    retained_pairs: set[tuple[str, str]] = set()
    try:
        for edge_id, attributes in edges.items():
            if not isinstance(edge_id, str) or not isinstance(attributes, dict):
                raise ValueError("invalid_source_edge_record")
            u, v = attributes.get("source"), attributes.get("target")
            if not isinstance(u, str) or not isinstance(v, str) or u not in vertices or v not in vertices:
                raise ValueError(f"unknown_edge_endpoint:{edge_id}")
            if u == v:
                raise ValueError(f"self_loop:{edge_id}")
            connectivity = (_text(attributes.get("connectivity")) or "").lower()
            if connectivity not in ALLOWED_CONNECTIVITY:
                raise ValueError(f"unknown_connectivity:{edge_id}:{connectivity}")
            degree[u] += 1
            degree[v] += 1
            if connectivity == "entrance":
                entrance_degree[u] += 1
                entrance_degree[v] += 1
            if u not in retained or v not in retained:
                continue
            pair = tuple(sorted((u, v)))
            if pair in retained_pairs:
                raise ValueError(f"duplicate_retained_edge:{u}:{v}")
            retained_pairs.add(pair)
            length = math.hypot(
                retained[u]["_x"] - retained[v]["_x"],
                retained[u]["_y"] - retained[v]["_y"],
            )
            if not math.isfinite(length) or length <= MIN_EDGE_LENGTH_M:
                raise ValueError(f"zero_or_near_zero_centroid_edge:{u}:{v}")
            retained_edge_records.append((edge_id, u, v, connectivity, length))
    except ValueError as exc:
        return _failure(
            path,
            graph_hash,
            properties,
            "invalid_edge_graph",
            str(exc),
            room_count=room_count,
            transit_count=transit_count,
            retained_edges=len(retained_edge_records),
            removed_nodes=removed_nodes,
        )

    depot_candidates = [
        node
        for node in transit_ids
        if (_text(retained[node].get("unit_usage")) or "").upper() == "PUBLIC"
        and entrance_degree[node] >= 1
    ]
    if not depot_candidates:
        return _failure(
            path,
            graph_hash,
            properties,
            "no_public_transit_node_incident_to_entrance",
            room_count=room_count,
            transit_count=transit_count,
            retained_edges=len(retained_edge_records),
            removed_nodes=removed_nodes,
        )
    ranked_depots = sorted(
        depot_candidates,
        key=lambda node: (
            -entrance_degree[node],
            -degree[node],
            retained[node]["_x"],
            retained[node]["_y"],
            node,
        ),
    )
    depot = ranked_depots[0]
    reached = _reachable(
        depot,
        set(retained),
        [(u, v) for _, u, v, _, _ in retained_edge_records],
    )
    unreachable_service = sorted(service_ids - reached)
    if unreachable_service:
        return _failure(
            path,
            graph_hash,
            properties,
            "service_rooms_disconnected_from_depot",
            f"unreachable={len(unreachable_service)}",
            room_count=room_count,
            transit_count=transit_count,
            retained_edges=len(retained_edge_records),
            removed_nodes=removed_nodes,
        )

    # Transit-only components that cannot participate in any depot-to-service
    # route are irrelevant to both planners.  Remove them deterministically so
    # every released graph is exactly the depot-connected component.
    unreachable_transit = transit_ids - reached
    pruned_unreachable_transit_nodes = len(unreachable_transit)
    if unreachable_transit:
        retained = {node: attributes for node, attributes in retained.items() if node in reached}
        kinds = {node: kind for node, kind in kinds.items() if node in reached}
        subtypes = {node: subtype for node, subtype in subtypes.items() if node in reached}
        geometry_hashes = {
            node: geometry_hash for node, geometry_hash in geometry_hashes.items() if node in reached
        }
        transit_ids &= reached
        retained_edge_records = [
            edge for edge in retained_edge_records if edge[1] in reached and edge[2] in reached
        ]
        ranked_depots = [node for node in ranked_depots if node in reached]
        transit_count = len(transit_ids)

    candidate = Candidate(
        graph_path=path,
        graph_sha256=graph_hash,
        layout_id=layout_id,
        site_id=site_id,
        building_id=building_id,
        floor_id=floor_id,
        plan_id=plan_id,
        service_rooms=room_count,
        transit_nodes=transit_count,
        retained_edges=len(retained_edge_records),
        removed_nodes=removed_nodes,
        pruned_unreachable_transit_nodes=pruned_unreachable_transit_nodes,
        depot_source_id=depot,
        depot_incident_entrances=entrance_degree[depot],
        depot_total_degree=degree[depot],
        stratum=_stratum(room_count),
        selection_hash=_selection_hash(layout_id),
        eligibility="eligible",
        exclusion_reason="",
        screening_detail="",
    )
    if not materialize:
        return candidate

    layout_row = {
        "layout_id": layout_id,
        "display_name": f"MSD floor {floor_id}",
        "description": (
            f"An anonymized residential floor graph from MSD with {room_count} eligible service spaces; "
            "movement edges use centroid-to-centroid metric distances."
        ),
        "depot_id": depot,
        "floor_count": 1,
        "building_type": "residential",
        "source_reference": SOURCE_REFERENCE,
        "source_url": SOURCE_URL,
        "rights_basis": "open_license",
        "license_or_permission": LICENSE,
        "scale_method": SCALE_METHOD,
        "eligibility_note": (
            f"Met {PROTOCOL_VERSION} eligibility; room-count stratum {candidate.stratum}."
        ),
        "source_site_id": site_id,
        "source_building_id": building_id,
        "source_floor_id": floor_id,
        "source_plan_id": plan_id,
        "source_graph_sha256": graph_hash,
        "selection_hash": candidate.selection_hash,
    }
    node_rows = []
    for source_id in sorted(retained):
        attributes = retained[source_id]
        kind = "depot" if source_id == depot else kinds[source_id]
        node_rows.append(
            {
                "layout_id": layout_id,
                "node_id": source_id,
                "kind": kind,
                "x_m": attributes["_x"],
                "y_m": attributes["_y"],
                "area_m2": attributes["_area"] if kind == "room" else 0.0,
                "source_entity_subtype": subtypes[source_id],
                "source_unit_usage": _text(attributes.get("unit_usage")) or "",
                "source_area_id": _text(attributes.get("area_id")) or "",
                "source_geometry_sha256": geometry_hashes[source_id],
                "source_graph_file": path.name,
            }
        )
    edge_rows = [
        {
            "layout_id": layout_id,
            "u": u,
            "v": v,
            "length_m": length,
            "source_edge_id": edge_id,
            "connectivity": connectivity,
            "weight_method": "centroid_to_centroid_metric_approximation",
        }
        for edge_id, u, v, connectivity, length in sorted(retained_edge_records)
    ]
    corridor_nodes = sorted(
        (source_id for source_id in transit_ids if source_id != depot),
        key=lambda source_id: (
            retained[source_id]["_x"],
            retained[source_id]["_y"],
            source_id,
        ),
    )
    canonical_transit = {
        source_id: f"CORRIDOR_{rank:04d}"
        for rank, source_id in enumerate(corridor_nodes, 1)
    }
    canonical_transit[depot] = "DEPOT"
    depot_candidate_rows = [
        {
            "layout_id": layout_id,
            "depot_rank": rank,
            "is_primary_depot": source_id == depot,
            "source_vertex_id": source_id,
            "primary_layout_canonical_id": canonical_transit[source_id],
            "source_entity_subtype": subtypes[source_id],
            "x_m": retained[source_id]["_x"],
            "y_m": retained[source_id]["_y"],
            "incident_entrance_edges": entrance_degree[source_id],
            "total_source_degree": degree[source_id],
            "ranking_rule": (
                "descending incident entrances; descending total degree; ascending x; ascending y; source vertex ID"
            ),
        }
        for rank, source_id in enumerate(ranked_depots, 1)
    ]
    return Materialized(candidate, layout_row, node_rows, edge_rows, depot_candidate_rows)


def select_candidates(candidates: list[Candidate], target_per_stratum: int = 10) -> list[Candidate]:
    eligible = [candidate for candidate in candidates if candidate.eligibility == "eligible"]
    duplicate_layouts = {
        layout_id
        for layout_id, count in Counter(candidate.layout_id for candidate in eligible).items()
        if count > 1
    }
    if duplicate_layouts:
        for candidate in eligible:
            if candidate.layout_id in duplicate_layouts:
                candidate.eligibility = "excluded"
                candidate.exclusion_reason = "duplicate_layout_id"
                candidate.selection_status = "excluded"
        eligible = [candidate for candidate in eligible if candidate.layout_id not in duplicate_layouts]

    by_building: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in eligible:
        by_building[candidate.building_id].append(candidate)
    building_representatives: list[Candidate] = []
    for building_candidates in by_building.values():
        ordered = sorted(building_candidates, key=lambda item: (item.selection_hash, item.layout_id))
        building_representatives.append(ordered[0])
        for candidate in ordered[1:]:
            candidate.selection_status = "eligible_not_selected_same_building"

    by_site: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in building_representatives:
        by_site[candidate.site_id].append(candidate)
    site_representatives: list[Candidate] = []
    for site_candidates in by_site.values():
        ordered = sorted(site_candidates, key=lambda item: (item.selection_hash, item.layout_id))
        site_representatives.append(ordered[0])
        for candidate in ordered[1:]:
            candidate.selection_status = "eligible_not_selected_same_site"

    selected: list[Candidate] = []
    for label, _, _ in STRATA:
        members = sorted(
            (candidate for candidate in site_representatives if candidate.stratum == label),
            key=lambda item: (item.selection_hash, item.layout_id),
        )
        for candidate in members[:target_per_stratum]:
            candidate.selection_status = "selected_stratum_target"
            selected.append(candidate)
        for candidate in members[target_per_stratum:]:
            candidate.selection_status = "eligible_not_selected_stratum_cap"

    target_total = target_per_stratum * len(STRATA)
    deficit = target_total - len(selected)
    if deficit > 0:
        selected_ids = {candidate.layout_id for candidate in selected}
        remainder = sorted(
            (
                candidate
                for candidate in site_representatives
                if candidate.layout_id not in selected_ids
            ),
            key=lambda item: (item.selection_hash, item.layout_id),
        )
        for candidate in remainder[:deficit]:
            candidate.selection_status = "selected_deficit_fill"
            selected.append(candidate)
    return sorted(selected, key=lambda item: (item.selection_hash, item.layout_id))


def _write_csv(path: Path, rows: Iterable[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def convert(
    graphs_dir: Path,
    output: Path,
    *,
    source_archive: Path | None = None,
    target_per_stratum: int = 10,
) -> dict[str, object]:
    graph_paths = sorted(graphs_dir.resolve().glob("*_graph.json"), key=lambda path: path.name)
    if not graph_paths:
        raise FileNotFoundError(f"No *_graph.json files found in {graphs_dir}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    candidates: list[Candidate] = []
    for path in graph_paths:
        result = analyze_graph(path)
        assert isinstance(result, Candidate)
        candidates.append(result)
    selected = select_candidates(candidates, target_per_stratum=target_per_stratum)
    if not selected:
        raise RuntimeError("No layouts met the eligibility and selection rules")
    if len({candidate.building_id for candidate in selected}) != len(selected):
        raise AssertionError("Selected floor IDs do not map one-to-one to unique buildings")
    if len({candidate.site_id for candidate in selected}) != len(selected):
        raise AssertionError("Selected floor IDs do not map one-to-one to unique sites")

    materialized: list[Materialized] = []
    for candidate in selected:
        result = analyze_graph(candidate.graph_path, materialize=True)
        if not isinstance(result, Materialized):
            raise RuntimeError(
                f"Selected layout failed on deterministic second pass: {candidate.layout_id}"
            )
        if result.candidate.graph_sha256 != candidate.graph_sha256:
            raise RuntimeError(f"Source graph changed during conversion: {candidate.layout_id}")
        # Preserve the outcome-blind selection decision assigned on the first
        # pass; the materialization pass constructs a fresh Candidate object.
        result.candidate.selection_status = candidate.selection_status
        materialized.append(result)

    layout_rows = [item.layout_row for item in materialized]
    node_rows = [row for item in materialized for row in item.node_rows]
    edge_rows = [row for item in materialized for row in item.edge_rows]
    depot_candidate_rows = [
        row for item in materialized for row in item.depot_candidate_rows
    ]
    _write_csv(output / "layouts.csv", layout_rows, list(layout_rows[0]))
    _write_csv(output / "nodes.csv", node_rows, list(node_rows[0]))
    _write_csv(output / "edges.csv", edge_rows, list(edge_rows[0]))
    _write_csv(
        output / "depot_candidates.csv",
        depot_candidate_rows,
        list(depot_candidate_rows[0]),
    )

    screening_fields = [field for field in Candidate.__dataclass_fields__ if field != "graph_path"]
    screening_rows = []
    for candidate in sorted(candidates, key=lambda item: (item.layout_id, item.graph_path.name)):
        row = {field: getattr(candidate, field) for field in screening_fields}
        row["source_graph_file"] = candidate.graph_path.name
        screening_rows.append(row)
    _write_csv(
        output / "screening_log.csv",
        screening_rows,
        ["source_graph_file", *screening_fields],
    )

    selected_source_rows = [
        {
            "layout_id": item.candidate.layout_id,
            "source_graph_file": item.candidate.graph_path.name,
            "source_graph_bytes": item.candidate.graph_path.stat().st_size,
            "source_graph_sha256": item.candidate.graph_sha256,
            "selection_hash": item.candidate.selection_hash,
            "selection_status": item.candidate.selection_status,
            "room_count_stratum": item.candidate.stratum,
        }
        for item in materialized
    ]
    _write_csv(
        output / "selected_graph_sources.csv",
        selected_source_rows,
        list(selected_source_rows[0]),
    )

    eligible = [candidate for candidate in candidates if candidate.eligibility == "eligible"]
    selected_counts = Counter(candidate.stratum for candidate in selected)
    exclusion_counts = Counter(
        candidate.exclusion_reason
        for candidate in candidates
        if candidate.eligibility == "excluded"
    )
    selection_summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "selection_opened_no_planner_outputs": True,
        "archive_candidates": len(candidates),
        "eligible_floors_before_one_per_building": len(eligible),
        "eligible_buildings": len({candidate.building_id for candidate in eligible}),
        "eligible_sites": len({candidate.site_id for candidate in eligible}),
        "selected_layouts": len(selected),
        "selected_by_room_count_stratum": dict(sorted(selected_counts.items())),
        "selected_pruned_unreachable_transit_nodes": sum(
            candidate.pruned_unreachable_transit_nodes for candidate in selected
        ),
        "exclusions_by_primary_reason": dict(sorted(exclusion_counts.items())),
        "service_subtypes": sorted(SERVICE_SUBTYPES),
        "transit_subtypes": sorted(TRANSIT_SUBTYPES),
        "removed_subtypes": sorted(REMOVED_SUBTYPES),
        "depot_rule": (
            "PUBLIC transit node incident to at least one entrance edge; rank by descending incident entrance count, "
            "descending total source degree, ascending x, y, source vertex ID"
        ),
        "edge_weight_rule": "Euclidean source-centroid distance in meters",
        "minimum_retained_edge_length_m": MIN_EDGE_LENGTH_M,
        "source_archive": source_archive.name if source_archive else None,
        "source_archive_bytes": source_archive.stat().st_size if source_archive else None,
        "source_archive_sha256": _sha256_file(source_archive) if source_archive else None,
    }
    (output / "selection_summary.json").write_text(
        json.dumps(selection_summary, indent=2) + "\n", encoding="utf-8"
    )

    return selection_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--target-per-stratum", type=int, default=10)
    args = parser.parse_args()
    if args.target_per_stratum <= 0:
        parser.error("--target-per-stratum must be positive")
    summary = convert(
        args.graphs_dir,
        args.output,
        source_archive=args.source_archive,
        target_per_stratum=args.target_per_stratum,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
