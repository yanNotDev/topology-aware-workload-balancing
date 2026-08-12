from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import simulation


class CoreSimulationTests(unittest.TestCase):
    def test_exact_small_instance(self) -> None:
        layout = simulation.make_six_room_validation_layout()
        for k, expected_count, expected_optimum in (
            (2, 3600, 338.0),
            (3, 7200, 226.7),
        ):
            exact, count = simulation.exact_nominal_plan(layout, k)
            heuristic = simulation.make_topology_balanced_plan(layout, k)
            self.assertEqual(count, expected_count)
            simulation.validate_plan(layout, exact)
            simulation.validate_plan(layout, heuristic)
            exact_value = max(
                simulation.route_nominal_time(layout, route) for route in exact.routes
            )
            heuristic_value = max(
                simulation.route_nominal_time(layout, route) for route in heuristic.routes
            )
            self.assertAlmostEqual(exact_value, expected_optimum)
            self.assertAlmostEqual(heuristic_value, exact_value)

    def test_layouts_plans_and_draws(self) -> None:
        layouts = simulation.make_layouts()
        self.assertEqual([len(layout.room_ids) for layout in layouts], [30, 32, 32])
        for layout in layouts:
            first = simulation.draw_monte_carlo_inputs(layout, 100, 424242)
            second = simulation.draw_monte_carlo_inputs(layout, 100, 424242)
            self.assertTrue(np.array_equal(first.service_seconds, second.service_seconds))
            for k in (2, 5, 8):
                for plan in (
                    simulation.make_spatial_plan(layout, k),
                    simulation.make_topology_balanced_plan(layout, k),
                ):
                    simulation.validate_plan(layout, plan)
                    values = simulation.evaluate_plan(layout, plan, first)
                    self.assertEqual(values.shape, (100,))
                    self.assertTrue(np.all(np.isfinite(values)))


if __name__ == "__main__":
    unittest.main()

