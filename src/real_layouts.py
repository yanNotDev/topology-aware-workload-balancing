"""Load provenance-documented, single-floor building graphs from CSV files.

The loader is an adapter only.  It constructs the ``Node``, ``Edge``, and
``Layout`` classes supplied by the base ``simulation.py`` so that the two
planners and the stochastic model can run without modification.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Iterable


LAYOUT_COLUMNS = (
    "layout_id",
    "display_name",
    "description",
    "depot_id",
    "floor_count",
    "building_type",
    "source_reference",
    "source_url",
    "rights_basis",
    "license_or_permission",
    "scale_method",
    "eligibility_note",
)
OPTIONAL_LAYOUT_COLUMNS = (
    "source_site_id",
    "source_building_id",
    "source_floor_id",
    "source_plan_id",
    "source_graph_sha256",
    "selection_hash",
)
NODE_COLUMNS = ("layout_id", "node_id", "kind", "x_m", "y_m", "area_m2")
EDGE_COLUMNS = ("layout_id", "u", "v", "length_m")
RIGHTS_BASES = frozenset({"public_domain", "open_license", "written_permission"})
NODE_KINDS = frozenset({"depot", "corridor", "room"})
PORTABLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class LayoutProvenance:
    layout_id: str
    display_name: str
    description: str
    depot_id: str
    floor_count: int
    building_type: str
    source_reference: str
    source_url: str
    rights_basis: str
    license_or_permission: str
    scale_method: str
    eligibility_note: str
    source_site_id: str = ""
    source_building_id: str = ""
    source_floor_id: str = ""
    source_plan_id: str = ""
    source_graph_sha256: str = ""
    selection_hash: str = ""


@dataclass(frozen=True)
class LoadedLayout:
    layout: object
    provenance: LayoutProvenance
    node_id_mapping: tuple["NodeIdMapping", ...]


@dataclass(frozen=True)
class NodeIdMapping:
    source_node_id: str
    canonical_node_id: str
    kind: str
    canonical_rank_within_kind: int


class InputValidationError(ValueError):
    """Raised when a CSV dataset is incomplete or internally inconsistent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_simulation_module(simulation_dir: Path) -> ModuleType:
    """Load a specific, unchanged ``simulation.py`` by absolute path."""
    source = simulation_dir.resolve() / "simulation.py"
    if not source.is_file():
        raise FileNotFoundError(f"simulation.py not found in {simulation_dir}")
    module_name = f"base_simulation_{sha256_file(source)[:16]}"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    required = {
        "Node",
        "Edge",
        "Layout",
        "make_spatial_plan",
        "make_topology_balanced_plan",
        "draw_monte_carlo_inputs",
        "evaluate_plan",
    }
    missing = sorted(name for name in required if not hasattr(module, name))
    if missing:
        raise ImportError(f"simulation.py lacks required API: {', '.join(missing)}")
    return module


def _read_csv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise InputValidationError(f"Required file is missing: {path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise InputValidationError(f"{path.name} has no header")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise InputValidationError(f"{path.name} has duplicate column names")
        missing = sorted(set(required) - set(reader.fieldnames))
        if missing:
            raise InputValidationError(
                f"{path.name} is missing columns: {', '.join(missing)}"
            )
        rows: list[dict[str, str]] = []
        for line_number, raw in enumerate(reader, start=2):
            if raw is None or all((value or "").strip() == "" for value in raw.values()):
                continue
            row = {key: (value or "").strip() for key, value in raw.items()}
            row["__line__"] = str(line_number)
            rows.append(row)
    return rows


def _required_text(row: dict[str, str], field: str, filename: str) -> str:
    value = row[field]
    if not value:
        raise InputValidationError(
            f"{filename} line {row['__line__']}: {field} must not be blank"
        )
    return value


def _finite_float(
    row: dict[str, str], field: str, filename: str, *, blank_as_zero: bool = False
) -> float:
    raw = row[field]
    if blank_as_zero and raw == "":
        raw = "0"
    try:
        value = float(raw)
    except ValueError as exc:
        raise InputValidationError(
            f"{filename} line {row['__line__']}: {field} is not numeric"
        ) from exc
    if not math.isfinite(value):
        raise InputValidationError(
            f"{filename} line {row['__line__']}: {field} must be finite"
        )
    return value


def _check_id(value: str, field: str, filename: str, line: str) -> str:
    if not PORTABLE_ID.fullmatch(value):
        raise InputValidationError(
            f"{filename} line {line}: {field} must match {PORTABLE_ID.pattern}"
        )
    return value


def _reachable_nodes(depot_id: str, node_ids: set[str], edges: list[tuple[str, str]]) -> set[str]:
    adjacency = {node_id: [] for node_id in node_ids}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    reached = {depot_id}
    stack = [depot_id]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if neighbor not in reached:
                reached.add(neighbor)
                stack.append(neighbor)
    return reached


def load_real_layouts(input_dir: Path, simulation: ModuleType) -> list[LoadedLayout]:
    """Validate three consolidated CSVs and return simulation-native layouts.

    Only single-floor layouts are accepted because the unchanged spatial
    baseline clusters two-dimensional coordinates.  Edge weights and all
    coordinates must be in meters; room areas must be in square meters.
    """
    input_dir = input_dir.resolve()
    layout_rows = _read_csv(input_dir / "layouts.csv", LAYOUT_COLUMNS)
    node_rows = _read_csv(input_dir / "nodes.csv", NODE_COLUMNS)
    edge_rows = _read_csv(input_dir / "edges.csv", EDGE_COLUMNS)
    if not layout_rows:
        raise InputValidationError("layouts.csv contains no layouts")

    provenance_by_id: dict[str, LayoutProvenance] = {}
    for row in layout_rows:
        layout_id = _check_id(
            _required_text(row, "layout_id", "layouts.csv"),
            "layout_id",
            "layouts.csv",
            row["__line__"],
        )
        if layout_id in provenance_by_id:
            raise InputValidationError(f"Duplicate layout_id: {layout_id}")
        try:
            floor_count = int(_required_text(row, "floor_count", "layouts.csv"))
        except ValueError as exc:
            raise InputValidationError(
                f"layouts.csv line {row['__line__']}: floor_count must be an integer"
            ) from exc
        if floor_count != 1:
            raise InputValidationError(
                f"{layout_id}: floor_count must be 1 for the unchanged two-dimensional baseline"
            )
        rights_basis = _required_text(row, "rights_basis", "layouts.csv")
        if rights_basis not in RIGHTS_BASES:
            raise InputValidationError(
                f"{layout_id}: rights_basis must be one of {sorted(RIGHTS_BASES)}"
            )
        provenance_by_id[layout_id] = LayoutProvenance(
            layout_id=layout_id,
            display_name=_required_text(row, "display_name", "layouts.csv"),
            description=_required_text(row, "description", "layouts.csv"),
            depot_id=_check_id(
                _required_text(row, "depot_id", "layouts.csv"),
                "depot_id",
                "layouts.csv",
                row["__line__"],
            ),
            floor_count=floor_count,
            building_type=_required_text(row, "building_type", "layouts.csv"),
            source_reference=_required_text(row, "source_reference", "layouts.csv"),
            source_url=_required_text(row, "source_url", "layouts.csv"),
            rights_basis=rights_basis,
            license_or_permission=_required_text(
                row, "license_or_permission", "layouts.csv"
            ),
            scale_method=_required_text(row, "scale_method", "layouts.csv"),
            eligibility_note=_required_text(row, "eligibility_note", "layouts.csv"),
            source_site_id=row.get("source_site_id", ""),
            source_building_id=row.get("source_building_id", ""),
            source_floor_id=row.get("source_floor_id", ""),
            source_plan_id=row.get("source_plan_id", ""),
            source_graph_sha256=row.get("source_graph_sha256", ""),
            selection_hash=row.get("selection_hash", ""),
        )

    known = set(provenance_by_id)
    nodes_by_layout: dict[str, list[object]] = {layout_id: [] for layout_id in known}
    node_ids_by_layout: dict[str, set[str]] = {layout_id: set() for layout_id in known}
    node_coords: dict[tuple[str, str], tuple[float, float]] = {}
    node_kinds: dict[tuple[str, str], str] = {}
    for row in node_rows:
        layout_id = _required_text(row, "layout_id", "nodes.csv")
        if layout_id not in known:
            raise InputValidationError(
                f"nodes.csv line {row['__line__']}: unknown layout_id {layout_id!r}"
            )
        node_id = _check_id(
            _required_text(row, "node_id", "nodes.csv"),
            "node_id",
            "nodes.csv",
            row["__line__"],
        )
        if node_id in node_ids_by_layout[layout_id]:
            raise InputValidationError(f"{layout_id}: duplicate node_id {node_id}")
        kind = _required_text(row, "kind", "nodes.csv").lower()
        if kind not in NODE_KINDS:
            raise InputValidationError(
                f"nodes.csv line {row['__line__']}: kind must be one of {sorted(NODE_KINDS)}"
            )
        x_m = _finite_float(row, "x_m", "nodes.csv")
        y_m = _finite_float(row, "y_m", "nodes.csv")
        area_m2 = _finite_float(row, "area_m2", "nodes.csv", blank_as_zero=True)
        if kind == "room" and area_m2 <= 0:
            raise InputValidationError(f"{layout_id}/{node_id}: room area_m2 must be positive")
        if kind != "room" and area_m2 != 0:
            raise InputValidationError(
                f"{layout_id}/{node_id}: non-room area_m2 must be zero or blank"
            )
        node_ids_by_layout[layout_id].add(node_id)
        node_coords[(layout_id, node_id)] = (x_m, y_m)
        node_kinds[(layout_id, node_id)] = kind
        nodes_by_layout[layout_id].append(
            simulation.Node(node_id, x_m, y_m, kind, area_m2)
        )

    edges_by_layout: dict[str, list[object]] = {layout_id: [] for layout_id in known}
    endpoints_by_layout: dict[str, list[tuple[str, str]]] = {
        layout_id: [] for layout_id in known
    }
    seen_edges: dict[str, set[tuple[str, str]]] = {layout_id: set() for layout_id in known}
    for row in edge_rows:
        layout_id = _required_text(row, "layout_id", "edges.csv")
        if layout_id not in known:
            raise InputValidationError(
                f"edges.csv line {row['__line__']}: unknown layout_id {layout_id!r}"
            )
        u = _check_id(
            _required_text(row, "u", "edges.csv"), "u", "edges.csv", row["__line__"]
        )
        v = _check_id(
            _required_text(row, "v", "edges.csv"), "v", "edges.csv", row["__line__"]
        )
        if u not in node_ids_by_layout[layout_id] or v not in node_ids_by_layout[layout_id]:
            raise InputValidationError(
                f"edges.csv line {row['__line__']}: unknown endpoint in {layout_id}"
            )
        length_m = _finite_float(row, "length_m", "edges.csv")
        if u == v or length_m <= 0:
            raise InputValidationError(
                f"edges.csv line {row['__line__']}: edges must join distinct nodes with positive length"
            )
        key = tuple(sorted((u, v)))
        if key in seen_edges[layout_id]:
            raise InputValidationError(f"{layout_id}: duplicate undirected edge {u}-{v}")
        seen_edges[layout_id].add(key)
        ux, uy = node_coords[(layout_id, u)]
        vx, vy = node_coords[(layout_id, v)]
        straight_line = math.hypot(ux - vx, uy - vy)
        tolerance = max(0.05, 0.01 * straight_line)
        if length_m + tolerance < straight_line:
            raise InputValidationError(
                f"{layout_id}/{u}-{v}: length_m is shorter than its mapped straight-line distance"
            )
        edges_by_layout[layout_id].append(simulation.Edge(u, v, length_m))
        endpoints_by_layout[layout_id].append((u, v))

    loaded: list[LoadedLayout] = []
    for layout_id, provenance in provenance_by_id.items():
        node_ids = node_ids_by_layout[layout_id]
        if provenance.depot_id not in node_ids:
            raise InputValidationError(f"{layout_id}: depot_id is absent from nodes.csv")
        depot_nodes = {
            node_id
            for node_id in node_ids
            if node_kinds[(layout_id, node_id)] == "depot"
        }
        if depot_nodes != {provenance.depot_id}:
            raise InputValidationError(
                f"{layout_id}: exactly depot_id={provenance.depot_id!r} must have kind=depot"
            )
        room_count = sum(
            node_kinds[(layout_id, node_id)] == "room" for node_id in node_ids
        )
        if room_count < 2:
            raise InputValidationError(f"{layout_id}: at least two rooms are required")
        reached = _reachable_nodes(
            provenance.depot_id, node_ids, endpoints_by_layout[layout_id]
        )
        unreachable_rooms = sorted(
            node_id
            for node_id in node_ids - reached
            if node_kinds[(layout_id, node_id)] == "room"
        )
        if unreachable_rooms:
            missing = ", ".join(unreachable_rooms)
            raise InputValidationError(
                f"{layout_id}: service rooms are disconnected from the depot ({missing})"
            )
        # Canonical internal identifiers prevent CSV row order or source labels
        # from influencing k-means initialization or identifier-based tie breaks.
        # Original identifiers remain available in a mapping written by the runner.
        source_nodes = nodes_by_layout[layout_id]
        depot_node = next(node for node in source_nodes if node.id == provenance.depot_id)
        corridor_nodes = sorted(
            (node for node in source_nodes if node.kind == "corridor"),
            key=lambda node: (node.x_m, node.y_m, node.id),
        )
        room_nodes = sorted(
            (node for node in source_nodes if node.kind == "room"),
            key=lambda node: (node.x_m, node.y_m, node.area_m2, node.id),
        )
        canonical_by_source = {depot_node.id: "DEPOT"}
        canonical_by_source.update(
            {node.id: f"CORRIDOR_{rank:04d}" for rank, node in enumerate(corridor_nodes, 1)}
        )
        canonical_by_source.update(
            {node.id: f"ROOM_{rank:04d}" for rank, node in enumerate(room_nodes, 1)}
        )
        canonical_nodes = [
            simulation.Node(
                canonical_by_source[node.id],
                node.x_m,
                node.y_m,
                node.kind,
                node.area_m2,
            )
            for node in [depot_node, *corridor_nodes, *room_nodes]
        ]
        canonical_edges = sorted(
            (
                simulation.Edge(
                    canonical_by_source[edge.u],
                    canonical_by_source[edge.v],
                    edge.length_m,
                )
                for edge in edges_by_layout[layout_id]
            ),
            key=lambda edge: (
                min(edge.u, edge.v),
                max(edge.u, edge.v),
                edge.length_m,
            ),
        )
        mappings = [NodeIdMapping(depot_node.id, "DEPOT", "depot", 1)]
        mappings.extend(
            NodeIdMapping(node.id, canonical_by_source[node.id], "corridor", rank)
            for rank, node in enumerate(corridor_nodes, 1)
        )
        mappings.extend(
            NodeIdMapping(node.id, canonical_by_source[node.id], "room", rank)
            for rank, node in enumerate(room_nodes, 1)
        )
        layout = simulation.Layout(
            layout_id,
            provenance.description,
            canonical_nodes,
            canonical_edges,
            "DEPOT",
        )
        loaded.append(
            LoadedLayout(
                layout=layout,
                provenance=provenance,
                node_id_mapping=tuple(mappings),
            )
        )
    return loaded
