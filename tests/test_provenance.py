"""Step 5.2 tests for dependency-closure provenance."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ev_charging import provenance as pv

ENTRY = "experiments.run_comparison"
PROTOCOL_SHA256 = "3aca3bf26a46495c332cb8101b759c9f3a0a11eb2be9b9253327cad00b614ce7"
FEATURES = "ev_charging.agents.features"


class ClosureTests(unittest.TestCase):
    """Only modules actually reachable from an entry point are recorded."""

    def test_closure_contains_entry_and_real_dependencies(self) -> None:
        found = pv.closure((FEATURES,))
        self.assertEqual(set(found), {
            FEATURES, "ev_charging.config", "ev_charging",
            "ev_charging.agents", "ev_charging.environment",
            "ev_charging.environment.station", "ev_charging.environment.vehicle",
        })
        for name, path in found.items():
            self.assertTrue(path.is_file(), name)

    def test_closure_follows_relative_imports(self) -> None:
        found = pv.closure(("ev_charging.environment.station",))
        self.assertIn("ev_charging.environment.vehicle", found)
        self.assertIn("ev_charging.config", found)

    def test_closure_excludes_unreachable_project_modules(self) -> None:
        found = pv.closure((FEATURES,))
        self.assertNotIn("ev_charging.agents.q_learning", found)
        self.assertNotIn("ev_charging.training", found)
        self.assertNotIn("ev_charging.optimization.flow", found)

    def test_closure_ignores_standard_library_and_is_sorted(self) -> None:
        found = pv.closure((FEATURES,))
        self.assertTrue(all(n.split(".")[0] in pv.PROJECT_PACKAGES
                            for n in found))
        self.assertEqual(list(found), sorted(found))
        self.assertNotIn("math", found)
        self.assertNotIn("dataclasses", found)

    def test_closure_rejects_empty_and_unknown_entries(self) -> None:
        with self.assertRaises(ValueError):
            pv.closure(())
        with self.assertRaises(ValueError):
            pv.closure(("ev_charging.not_a_module",))
        with self.assertRaises(ValueError):
            pv.closure(("numpy",))

    def test_phase_four_entry_closure_is_a_strict_subset(self) -> None:
        found = pv.closure((ENTRY,))
        package = {p for p in Path("src/ev_charging").rglob("*.py")}
        self.assertLess(len(found), len(package) + 10)
        self.assertIn(ENTRY, found)
        self.assertIn("ev_charging.agents.model", found)
        # The Step 5.1 and 5.2 modules are not reachable from Phase 4.
        self.assertNotIn(FEATURES, found)
        self.assertNotIn("ev_charging.agents.network", found)


class RecordTests(unittest.TestCase):
    """A manifest pins dependencies, declared files and the environment."""

    def test_record_shape_and_json_round_trip(self) -> None:
        rec = pv.record((FEATURES,), configs=("configs/README.md",))
        data = json.loads(json.dumps(rec.to_dict()))
        self.assertEqual(data["schema"], pv.SCHEMA)
        self.assertEqual(data["entries"], [FEATURES])
        self.assertIn(FEATURES, data["modules"])
        self.assertIn("configs/README.md", data["configs"])
        self.assertEqual(len(data["modules"][FEATURES]), 64)
        self.assertEqual(data["implementation"], "CPython")
        self.assertTrue(data["python"].startswith("3.12"))

    def test_record_captures_the_git_revision_for_replay(self) -> None:
        git = pv.record((FEATURES,)).git
        self.assertEqual(set(git), {"revision", "branch", "dirty"})
        if git["revision"] is not None:
            self.assertEqual(len(git["revision"]), 40)
            self.assertIsInstance(git["dirty"], bool)

    def test_record_is_stable_across_calls(self) -> None:
        a = pv.record((FEATURES,)).to_dict()
        b = pv.record((FEATURES,)).to_dict()
        self.assertEqual(a["modules"], b["modules"])

    def test_declared_package_versions_are_recorded(self) -> None:
        rec = pv.record((FEATURES,), packages={"example": "1.0"})
        self.assertEqual(rec.packages, {"example": "1.0"})


    def test_role_seeds_are_stable_and_distinct(self) -> None:
        seeds = pv.phase5_seeds(42, 0)
        self.assertEqual(seeds, pv.phase5_seeds(42, 0))
        self.assertEqual(set(seeds), {
            "initialization", "exploration", "ties", "replay", "evaluation",
        })
        self.assertEqual(len(set(seeds.values())), 5)
        self.assertTrue(all(2**62 <= s < 2**63 for s in seeds.values()))
        for other in (pv.phase5_seeds(42, 1), pv.phase5_seeds(43, 0)):
            self.assertTrue(set(seeds.values()).isdisjoint(other.values()))
        for bad in (-1, True, 1.0):
            with self.assertRaises(ValueError):
                pv.phase5_seeds(42, bad)


class DriftTests(unittest.TestCase):
    """The central distinction: unrelated additions versus real changes."""

    def setUp(self) -> None:
        self.recorded = json.loads(json.dumps(
            pv.record((ENTRY,), configs=("docs/COMPARISON_PROTOCOL.md",),
                      ).to_dict()
        ))

    def test_clean_tree_has_no_drift(self) -> None:
        drift = pv.compare(self.recorded)
        self.assertTrue(drift.ok, drift.describe())
        self.assertEqual(drift.describe(), "No dependency drift")
        pv.verify(self.recorded)

    def _fixture(self) -> tuple[Path, dict]:
        """Create a private package tree, including an imported initializer."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        package = root / "ev_charging" / "agents"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").write_text("")
        (package / "__init__.py").write_text("from . import helper\n")
        (package / "helper.py").write_text("VALUE = 1\n")
        (package / "features.py").write_text("from . import tabular\n")
        (package / "tabular.py").write_text("VALUE = 2\n")
        return root, pv.record((FEATURES,), roots=(root,)).to_dict()

    def test_unrelated_added_module_does_not_invalidate(self) -> None:
        root, recorded = self._fixture()
        (root / "ev_charging" / "probe.py").write_text("VALUE = 1\n")
        drift = pv.compare(recorded, roots=(root,))
        self.assertTrue(drift.ok, drift.describe())
        self.assertEqual(drift.added, ())

    def test_edited_dependency_is_detected(self) -> None:
        root, recorded = self._fixture()
        target = root / "ev_charging" / "agents" / "tabular.py"
        target.write_text("VALUE = 3\n")
        drift = pv.compare(recorded, roots=(root,))
        self.assertIn("ev_charging.agents.tabular", drift.changed)
        with self.assertRaises(ValueError):
            pv.verify(recorded, roots=(root,))

    def test_package_initializers_and_their_imports_are_pinned(self) -> None:
        root, recorded = self._fixture()
        self.assertIn("ev_charging.agents.helper", recorded["modules"])
        (root / "ev_charging" / "agents" / "__init__.py").write_text("")
        self.assertIn("ev_charging.agents",
                      pv.compare(recorded, roots=(root,)).changed)

    def test_package_versions_and_absence_block_replay(self) -> None:
        recorded = dict(self.recorded, packages={"example": "1.0"})
        with patch.object(pv.metadata, "version", return_value="1.0"):
            pv.verify(recorded)
        with patch.object(pv.metadata, "version", return_value="2.0"):
            with self.assertRaisesRegex(ValueError, "example"):
                pv.verify(recorded)
        missing = pv.metadata.PackageNotFoundError("example")
        with patch.object(pv.metadata, "version", side_effect=missing):
            with self.assertRaisesRegex(ValueError, "missing.*example"):
                pv.verify(recorded)

    def test_machine_and_system_drift_block_replay(self) -> None:
        for field in ("platform_machine", "platform_system"):
            with self.assertRaisesRegex(ValueError, field):
                pv.verify(dict(self.recorded, **{field: "different"}))

    def test_git_metadata_is_informational(self) -> None:
        changed = dict(self.recorded, git={"revision": "different"})
        drift = pv.compare(changed)
        self.assertTrue(drift.ok)
        self.assertIn("revision", drift.describe())

    def test_new_dependency_is_detected_as_newly_required(self) -> None:
        recorded = dict(self.recorded)
        trimmed = dict(recorded["modules"])
        removed = trimmed.pop("ev_charging.agents.tabular")
        self.assertTrue(removed)
        recorded["modules"] = trimmed
        drift = pv.compare(recorded)
        self.assertEqual(drift.added, ("ev_charging.agents.tabular",))
        self.assertFalse(drift.ok)
        self.assertIn("newly required", drift.describe())

    def test_missing_dependency_is_detected(self) -> None:
        recorded = dict(self.recorded)
        recorded["modules"] = dict(recorded["modules"])
        recorded["modules"]["ev_charging.gone"] = "0" * 64
        drift = pv.compare(recorded)
        self.assertIn("ev_charging.gone", drift.missing)
        self.assertFalse(drift.ok)

    def test_declared_config_change_is_detected(self) -> None:
        recorded = dict(self.recorded)
        recorded["configs"] = {"docs/COMPARISON_PROTOCOL.md": "0" * 64}
        drift = pv.compare(recorded)
        self.assertIn("config:docs/COMPARISON_PROTOCOL.md", drift.changed)
        recorded["configs"] = {"docs/does_not_exist.md": "0" * 64}
        self.assertIn("config:docs/does_not_exist.md",
                      pv.compare(recorded).missing)

    def test_declared_input_change_is_detected(self) -> None:
        with TemporaryDirectory() as folder:
            data = Path(folder) / "input.json"
            data.write_text("{}")
            recorded = json.loads(json.dumps(
                pv.record((FEATURES,), inputs=(data,)).to_dict()))
            self.assertTrue(pv.compare(recorded).ok)
            data.write_text('{"changed": true}')
            self.assertIn(f"input:{data}", pv.compare(recorded).changed)

    def test_environment_change_is_detected(self) -> None:
        recorded = dict(self.recorded, python="3.11.0")
        drift = pv.compare(recorded)
        self.assertTrue(any("python" in e for e in drift.environment))
        self.assertFalse(drift.ok)
        with self.assertRaises(ValueError):
            pv.verify(recorded)

    def test_unsupported_schema_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            pv.compare(dict(self.recorded, schema="provenance/0"))
        with self.assertRaises(ValueError):
            pv.compare({k: v for k, v in self.recorded.items()
                        if k != "schema"})


class HistoricalReplayTests(unittest.TestCase):
    """Phase 4 evidence stays verifiable through its own committed tools."""

    def test_phase_four_artifacts_are_preserved(self) -> None:
        for name in ("run_comparison.py", "analyze_comparison.py",
                     "comparison_stats.py", "comparison_report.py"):
            self.assertTrue(Path("experiments", name).is_file(), name)
        self.assertTrue(Path("docs/COMPARISON_PROTOCOL.md").is_file())
        self.assertTrue(Path("configs/comparison_models.json").is_file())

    def test_local_frozen_coverage_when_available(self) -> None:
        """Recount keys from the locked fits without loading scenarios."""
        study = Path("results/demonstrations/tabular_step46")
        if not study.is_dir():
            self.skipTest("Local Phase 4 evidence is absent")
        lock = json.loads(Path("configs/comparison_models.json").read_text())
        states = set()
        pairs = []
        for fit, digest in lock.items():
            path = study / f"fit_{int(fit):03}" / "policy_2000.json"
            self.assertEqual(pv.digest(path), digest)
            rows = json.loads(path.read_text())["entries"]
            states.update(tuple(sorted(key.items())) for key, _, _, count
                          in rows if count > 0)
            pairs.append(len(rows))
        self.assertEqual((len(lock), len(states)), (10, 642))
        self.assertEqual((min(pairs), max(pairs)), (1579, 1627))
        self.assertEqual(round(100 * len(states) / (24 * 117), 2), 22.86)

    def test_protocol_digest_is_unchanged(self) -> None:
        """The Phase 4 manifests pin this file; Step 5.2 must not touch it."""
        current = pv.digest(Path("docs/COMPARISON_PROTOCOL.md"))
        self.assertEqual(current, PROTOCOL_SHA256)
        # Cross-check against the recorded run when the ignored results
        # tree is present, so the constant cannot drift unnoticed.
        manifest = Path("results/demonstrations/tabular_step47_verified"
                        "/manifest.json")
        if manifest.is_file():
            recorded = json.loads(manifest.read_text())
            self.assertEqual(
                recorded["sources"]["docs/COMPARISON_PROTOCOL.md"], current,
            )


if __name__ == "__main__":
    unittest.main()
