"""Reconcile portable demonstration files with independent station replay."""

import csv
import json
import re
import unittest
from dataclasses import asdict
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from ev_charging.demonstrate import VerificationInputs, export, generate
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.recording import Recording, run_episode, summarize
from test_recording import example, offer


def rows(path: Path) -> list[dict[str, str]]:
    """Parse one UTF-8 CSV with its header as keys."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ExportTests(unittest.TestCase):
    """Validate temporary bundles without writing to the repository."""

    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def test_generated_export_reconciles(self) -> None:
        day = generate(self.path, chargers=6)
        self.check_export(self.path, day)
        meta = json.loads((self.path / "metadata.json").read_text())
        self.assertEqual(meta["config"]["random_seed"], 42)
        self.assertEqual(meta["action_seed"], 7)
        self.assertEqual(meta["arrival_model"]["demand_multiplier"], 1)

    def test_custom_tariff_metadata_with_generated_offers(self) -> None:
        """A supplied arrival model must not imply a particular tariff."""
        cfg = example().config
        model = ArrivalModel()
        env = ChargingStationEnv(cfg, model.generate(cfg), (0.42, 0.42))
        day = run_episode(env, VerificationInputs(7))
        export(day, self.path, action_seed=7, model=model)
        meta = json.loads((self.path / "metadata.json").read_text())
        self.assertEqual(meta["tariff_periods_cu_per_kwh"], [
            {"start_minute": 0, "end_minute": 30, "value": 0.42}
        ])
        self.assertIn("00:00–00:30 · 0.42",
                      (self.path / "report.html").read_text())

    def check_export(self, path: Path, day: Recording) -> None:
        """Reconcile machine-readable values against the original meters."""
        m = day.metrics
        cfg = day.config
        meta = json.loads((path / "metadata.json").read_text())
        self.assertEqual(meta["config"], json.loads(json.dumps(asdict(cfg))))
        summary = json.loads((path / "summary.json").read_text())
        self.assertEqual(summary, summarize(day))
        for key, value in asdict(m).items():
            self.assertEqual(value, summary[key])
        stations = rows(path / "intervals.csv")
        chargers = rows(path / "charger_intervals.csv")
        service = rows(path / "sessions.csv")
        self.assertEqual(len(stations), cfg.intervals_per_episode)
        self.assertEqual(len(chargers), len(stations) * cfg.num_chargers)
        self.assertEqual(len(service), m.admitted + m.rejected)
        self.assertEqual(m.admitted, m.departed)
        self.assertEqual(sum(r["outcome"] == "Completed" for r in service),
                         m.completed)
        self.assertEqual(sum(r["outcome"] == "Rejected" for r in service),
                         m.rejected)
        for key in ("grid_energy_kwh", "battery_gain_kwh", "loss_kwh"):
            for data in (stations, chargers):
                self.assertAlmostEqual(fsum(float(r[key]) for r in data),
                                       getattr(m, key), delta=1e-9)
        for key, expected in (
            ("electricity_cost_cu", m.electricity_cost),
            ("departure_shortage_kwh", m.unmet_kwh),
            ("shortage_penalty_cu", cfg.shortage_penalty * m.unmet_kwh),
            ("reward_cu", m.cumulative_reward),
        ):
            self.assertAlmostEqual(fsum(float(r[key]) for r in stations),
                                   expected, delta=1e-9)
        self.assertAlmostEqual(m.grid_energy_kwh,
                               m.battery_gain_kwh + m.loss_kwh)
        self.assertAlmostEqual(m.cumulative_reward, -m.electricity_cost
                               - cfg.shortage_penalty * m.unmet_kwh)
        self.assertAlmostEqual(m.admitted_requested_kwh,
                               m.battery_gain_kwh + m.unmet_kwh)
        self.assertAlmostEqual(
            fsum(float(r["requested_kwh"]) for r in service),
            m.admitted_requested_kwh + m.rejected_requested_kwh,
        )
        for row, session in zip(service, day.sessions, strict=True):
            for key, value in asdict(session).items():
                expected = "N/A" if value is None else str(value)
                self.assertEqual(row[key], expected)
            self.assertEqual(row["admitted"], str(session.slot is not None))
        for t, row in enumerate(stations):
            trace = day.intervals[t]
            self.assertEqual(int(row["step"]), t)
            self.assertEqual(float(row["start_minute"]), t * cfg.step_minutes)
            self.assertEqual(float(row["end_minute"]), (t+1)*cfg.step_minutes)
            self.assertEqual(float(row["price_cu_per_kwh"]),
                             meta["prices_cu_per_kwh"][t])
            self.assertEqual(int(row["action_index"]), trace.action_index)
            action = tuple(json.loads(row["action_kw"]))
            self.assertEqual(action, trace.action_kw)
            self.assertEqual(float(row["cumulative_reward_cu"]),
                             trace.totals.cumulative_reward)
            self.assertEqual(float(row["cumulative_cost_cu"]),
                             trace.totals.electricity_cost)
            for key in ("requested_kw", "instantaneous_kw", "average_kw"):
                self.assertLessEqual(float(row[key]), cfg.grid_capacity_kw)
            self.assertEqual(float(row["requested_kw"]), trace.requested_kw)
            for key in ("grid_energy_kwh", "battery_gain_kwh", "loss_kwh",
                        "instantaneous_kw", "average_kw",
                        "departure_shortage_kwh"):
                self.assertEqual(float(row[key]), getattr(trace.info, key))
            for slot, reading in enumerate(trace.info.slots):
                c = chargers[t * cfg.num_chargers + slot]
                self.assertEqual((int(c["step"]), int(c["slot"])), (t, slot))
                self.assertEqual(c["vehicle_id"], reading.vehicle_id or "N/A")
                self.assertEqual(float(c["requested_kw"]),
                                 reading.requested_power_kw)
                for key, value in asdict(reading.charge).items():
                    self.assertEqual(float(c[key]), value)
        for key, peak in (("average_kw", m.peak_average_kw),
                          ("instantaneous_kw", m.peak_instantaneous_kw)):
            self.assertEqual(max(float(r[key]) for r in stations), peak)
        self.check_html(path, summary, service)

    def check_html(
        self, path: Path, summary: dict, service: list[dict[str, str]],
    ) -> None:
        """Match all displayed summary values and parse inline chart markup."""
        html = (path / "report.html").read_text()
        self.assertNotRegex(html, r"(?i)<script|<link|https?://|url\(")
        charts = re.findall(r"<svg .*?</svg>", html, re.S)
        self.assertEqual(len(charts), 6)
        for svg in charts:
            self.assertEqual(ElementTree.fromstring(svg).tag, "svg")
        pattern = r'<dd data-metric="([^"]+)">([^<]+)</dd>'
        cells = dict(re.findall(pattern, html))
        self.assertEqual(set(cells), set(summary))
        for key, value in summary.items():
            if value is None:
                expected = "N/A"
            elif key.endswith(("_rate", "_fulfillment")):
                expected = f"{value:.1%}"
            elif type(value) is int:
                expected = str(value)
            else:
                expected = f"{value:,.3f}"
            self.assertEqual(cells[key], expected)
        for row in service:
            self.assertIn(f'<th>{row["vehicle_id"]}</th>', html)
        self.assertNotIn(">FAIL<", html)

    def test_boundaries_and_rejections_in_files(self) -> None:
        ids = iter((4, 6))
        day = run_episode(example(), lambda state, public: next(ids))
        export(day, self.path)
        self.check_export(self.path, day)
        first, second = rows(self.path / "intervals.csv")
        self.assertEqual(json.loads(first["admitted_start"]),
                         [[0, "Z"], [1, "B"]])
        self.assertEqual(json.loads(first["rejected_start"]), ["X"])
        self.assertEqual(json.loads(first["departed_end"]), ["Z", "B"])
        self.assertEqual(json.loads(second["admitted_start"]),
                         [[0, "D"], [1, "A"]])
        self.assertEqual(json.loads(second["rejected_start"]), ["Y"])
        self.assertEqual(json.loads(second["departed_end"]), ["D", "A"])
        old, _, new, _ = rows(self.path / "charger_intervals.csv")
        self.assertEqual(old["vehicle_id"], "Z")
        self.assertEqual(old["next_vehicle_id"], new["vehicle_id"])
        self.assertEqual(old["departure_outcome"], "Completed")
        self.assertEqual(float(old["battery_gain_kwh"]), 1)
        self.assertEqual(float(old["demand_after_kwh"]), 0)
        self.assertEqual(float(new["demand_before_kwh"]), 4)
        self.assertEqual(new["departure_outcome"], "Incomplete")
        self.assertEqual(new["next_vehicle_id"], "N/A")
        html = (self.path / "report.html").read_text()
        self.assertEqual(html.count('<td class="Rejected">N/A</td>'), 2)

    def test_empty_day_exports_nulls_and_headers(self) -> None:
        day = generate(self.path, chargers=1, demand_multiplier=0)
        self.check_export(self.path, day)
        summary = json.loads((self.path / "summary.json").read_text())
        for key in ("all_offer_completion_rate", "admitted_completion_rate",
                    "rejection_rate", "cost_per_battery_kwh",
                    "effective_grid_price", "all_offer_fulfillment",
                    "admitted_fulfillment"):
            self.assertIsNone(summary[key])
        self.assertTrue((self.path / "sessions.csv").read_text().startswith(
            "vehicle_id,slot,arrival_step,"
        ))
        self.assertIn("No vehicles were offered",
                      (self.path / "report.html").read_text())

    def test_repeatability_and_output_protection(self) -> None:
        first, second = self.path / "first", self.path / "second"
        for path in (first, second):
            generate(path, chargers=2, demand_multiplier=3, action_seed=19)
        for file in first.iterdir():
            self.assertEqual(file.read_bytes(),
                             (second / file.name).read_bytes())
        with self.assertRaises(ValueError):
            generate(first, chargers=1)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                generate(self.path / "bad", chargers=2,
                         demand_multiplier=invalid)
        self.assertFalse((self.path / "bad").exists())

    def test_manual_ids_are_escaped_and_isolated(self) -> None:
        env = example()
        vehicle = offer("A<&>", 0, 3)
        station = ChargingStationEnv(env.config, (vehicle,), (0.3, 0.6))
        day = run_episode(station, VerificationInputs(7))
        export(day, self.path, action_seed=7)
        html = (self.path / "report.html").read_text()
        self.assertIn("A&lt;&amp;&gt;", html)
        self.assertEqual(rows(self.path / "sessions.csv")[0]["vehicle_id"],
                         "A<&>")
