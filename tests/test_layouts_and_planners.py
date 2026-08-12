from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import simulation
from cycle_guard import make_topology_balanced_plan_cycle_guarded
from graph_metric_kmedoids import make_graph_metric_kmedoids_plan, pam
from real_layouts import load_real_layouts


class LayoutAndPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_real_layouts(ROOT / "data" / "real_layouts", simulation)

    def test_real_layout_benchmark(self) -> None:
        self.assertEqual(len(self.records), 30)
        self.assertEqual(sum(len(record.layout.room_ids) for record in self.records), 968)
        self.assertEqual(sum(len(record.layout.nodes) for record in self.records), 1241)
        self.assertEqual(sum(len(record.layout.edges) for record in self.records), 1286)

    def test_graph_pam_plans(self) -> None:
        for record in (self.records[0], self.records[-1]):
            for k in (2, 5, 8):
                plan = make_graph_metric_kmedoids_plan(record.layout, k, simulation)
                simulation.validate_plan(record.layout, plan)
                solution = pam(record.layout.metric[1:, 1:], record.layout.room_ids, k)
                self.assertEqual(len(solution.medoid_ids), k)

    def test_guard_reproduces_two_documented_cycles(self) -> None:
        by_name = {record.layout.name: record.layout for record in self.records}
        cases = (
            ("msd-floor-11740", 8, "alternate_depot"),
            ("msd-floor-649", 7, "area_only"),
        )
        for layout_id, k, workload in cases:
            base = by_name[layout_id]
            if workload == "area_only":
                mean_area = sum(base.node(r).area_m2 for r in base.room_ids) / len(base.room_ids)
                mean_primary = (
                    simulation.ROOM_TIME_INTERCEPT_S
                    + simulation.ROOM_TIME_PER_M2_S * mean_area
                )
                old = (simulation.ROOM_TIME_INTERCEPT_S, simulation.ROOM_TIME_PER_M2_S)
                simulation.ROOM_TIME_INTERCEPT_S = 0.0
                simulation.ROOM_TIME_PER_M2_S = mean_primary / mean_area
                active = simulation.Layout(
                    base.name, base.description, list(base.nodes), list(base.edges), base.depot_id
                )
            elif workload == "alternate_depot":
                import csv

                with (ROOT / "data" / "real_layouts" / "depot_candidates.csv").open(
                    encoding="utf-8-sig", newline=""
                ) as stream:
                    depot_id = next(
                        row["primary_layout_canonical_id"]
                        for row in csv.DictReader(stream)
                        if row["layout_id"] == layout_id and int(row["depot_rank"]) == 2
                    )
                old = None
                active = simulation.Layout(
                    base.name, base.description, list(base.nodes), list(base.edges), depot_id
                )
            else:
                old = None
                active = base
            events: list[dict[str, object]] = []
            try:
                plan = make_topology_balanced_plan_cycle_guarded(
                    simulation, active, k, event_sink=events
                )
                simulation.validate_plan(active, plan)
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["cycle_length"], 2)
            finally:
                if old is not None:
                    simulation.ROOM_TIME_INTERCEPT_S, simulation.ROOM_TIME_PER_M2_S = old


if __name__ == "__main__":
    unittest.main()
