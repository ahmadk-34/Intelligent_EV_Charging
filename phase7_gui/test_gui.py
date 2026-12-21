"""Deterministic GUI data-contract fixtures; no learned fit or held-out scenario."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_gui as gui
from ev_charging.environment.vehicle import Vehicle


def vehicle(name, arrival, departure, start=0.0, target=0.9):
    return Vehicle(vehicle_id=name, capacity_kwh=40, initial_soc=start,
                   target_soc=target, arrival_step=arrival,
                   departure_step=departure, max_power_kw=11, episode_intervals=96)


class ReplayTests(unittest.TestCase):

    def test_invalid_seed_and_size(self):
        for size, scene in [(4, "nominal108"), (True, "nominal108"), (2, "99999")]:
            with self.assertRaises(ValueError):
                gui.development_inputs(size, scene)

    def test_empty(self):
        cfg, _, tariff = gui.development_inputs(2, "nominal108")
        row = gui.simulate(cfg, (), tariff, "LST")
        self.assertEqual(row["summary"]["offered"], 0)
        self.assertIsNone(row["summary"]["all_offer_completion_rate"])
        self.assertEqual(row["summary"]["electricity_cost"], 0)
        self.assertTrue(all(x["feasible"] == 1 for x in row["intervals"]))

    def test_contended_station_and_rejection(self):
        cfg, _, tariff = gui.development_inputs(2, "nominal108")
        offers = tuple(vehicle(x, 0, 4) for x in ("first", "second", "third"))
        a = gui.simulate(cfg, offers, tariff, "Immediate")
        b = gui.simulate(cfg, offers, tariff, "LST")
        self.assertEqual(a["summary"]["rejected"], 1)
        self.assertEqual(b["summary"]["rejected"], 1)
        self.assertEqual(a["intervals"][0]["feasible"], 6)
        self.assertLessEqual(a["intervals"][0]["requested"], cfg.grid_capacity_kw)
        self.assertEqual(a["summary"]["capacity_violations"], 0)

    def test_early_finish_keeps_slot(self):
        cfg, _, tariff = gui.development_inputs(1, "nominal108")
        a = gui.simulate(cfg, (vehicle("early", 0, 4, 0.89, 0.9),), tariff, "Immediate")
        self.assertGreater(a["intervals"][0]["gain"], 0.0)
        self.assertLess(a["intervals"][0]["average"], a["intervals"][0]["instantaneous"])
        self.assertEqual(a["intervals"][1]["slots"][0]["id"], "early")
        self.assertEqual(a["intervals"][1]["commands"], [0.0])

    def test_last_interval(self):
        cfg, _, tariff = gui.development_inputs(1, "nominal108")
        a = gui.simulate(cfg, (vehicle("late", 95, 96),), tariff, "Immediate")
        self.assertTrue(a["intervals"][-1]["slots"][0]["departed"])
        self.assertGreater(a["intervals"][-1]["gain"], 0.0)
        self.assertEqual(a["summary"]["departed"], 1)
        self.assertEqual(a["intervals"][-1]["totals"]["reward"], a["summary"]["cumulative_reward"])

    def test_repeat_and_actions(self):
        cfg, offers, tariff = gui.development_inputs(3, "nominal109")
        a = gui.simulate(cfg, offers, tariff, "Random")
        self.assertEqual(a, gui.simulate(cfg, offers, tariff, "Random"))
        self.assertTrue(all(r["action"] in r["feasible_ids"] for r in a["intervals"]))
        self.assertEqual(len(a["intervals"]), 96)

    def test_missing_model_lock(self):
        # Missing lock must fail clearly; a tampered lock fails its digest.
        from unittest.mock import patch
        with patch.object(gui, "ROOT", Path("/nonexistent-phase7-test")):
            with self.assertRaises(FileNotFoundError):
                gui.verified_catalogue()

    def test_exact_seed_in_catalogue(self):
        catalogue = gui.read_json(gui.HERE / "catalogue.json")
        seed = catalogue["models"][0]["evaluation_seed"]
        # Decimal strings preserve the exact 64-bit identity in browser JSON.
        self.assertEqual(int(json.loads(json.dumps({"seed": str(seed)}))["seed"]), seed)
        self.assertGreater(seed, 2 ** 53)

    def test_html_embedding(self):
        data = {"text": "</script><example>", "values": [1, 2, 3]}
        html = gui.render(data)
        fragment = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(fragment), data)
        self.assertNotIn("<example>", fragment)


if __name__ == "__main__":
    unittest.main(verbosity=2)
