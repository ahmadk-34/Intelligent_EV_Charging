"""Optional Step 5.4B checks and dependency-free isolation tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from ev_charging import provenance
from tests import check_torch_environment as probe


class IsolationTests(unittest.TestCase):
    """Enforce the optional dependency boundary in either environment."""

    def test_optional_pin_matches_lock(self) -> None:
        project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
        self.assertEqual(project["dependencies"], [])
        pins = [line.split()[0] for line in probe.LOCK.read_text().splitlines()
                if line.startswith("torch==")]
        self.assertEqual(len(pins), 1)
        # The published optional dependency pins the public Torch version;
        # the platform lock must additionally preserve the exact wheel build.
        public_pin = project["optional-dependencies"]["torch"]
        mac_pins = [line.split()[0] for line in
                    Path("requirements-torch-macos-arm64.txt")
                    .read_text().splitlines() if line.startswith("torch==")]
        self.assertEqual(public_pin, mac_pins)
        if probe.LOCK.name == "requirements-torch-linux-x86_64.txt":
            self.assertEqual(pins, [public_pin[0] + "+cpu"])
        else:
            self.assertEqual(public_pin, pins)

    def test_missing_dependency_message(self) -> None:
        with patch.object(probe, "torch", None):
            with self.assertRaisesRegex(RuntimeError, "venv-torch"):
                probe.require_torch()

    def test_core_imports_without_site_packages(self) -> None:
        # The -S subprocess cannot see installed third-party packages.
        subprocess.run([sys.executable, "-B", "-S", "-c", """
import importlib
import pkgutil
import sys
sys.path.insert(0, "src")
import ev_charging
for module in pkgutil.walk_packages(ev_charging.__path__, "ev_charging."):
    importlib.import_module(module.name)
if "torch" in sys.modules:
    raise RuntimeError("Core imported PyTorch")
"""], check=True)


@unittest.skipIf(probe.torch is None, "optional PyTorch is absent")
class TensorTests(unittest.TestCase):
    """Exercise numerical checks without running the timing study."""

    def test_tensor_arithmetic(self) -> None:
        self.assertEqual(probe.arithmetic(),
                         {"torch.float32": 0.0, "torch.float64": 1.0})

    def test_reject_nonfinite_and_wrong_shape(self) -> None:
        torch = probe.torch
        with self.assertRaises(ArithmeticError):
            probe.check(torch.tensor(float("nan")), 0, "cpu", torch.float32)
        with self.assertRaises(AssertionError):
            probe.check(torch.tensor([1.0]), 1, "cpu", torch.float32)

    def test_accumulate_clear_and_stop(self) -> None:
        self.assertEqual(probe.scalar_graph(), {
            "value": 17, "gradients": [14, 28, 14], "stopped_path_gradient": 17,
        })

    def test_matrix_and_nonlinear_derivatives(self) -> None:
        for dtype in (probe.torch.float32, probe.torch.float64):
            result = probe.matrix_graph("cpu", dtype)
            self.assertEqual(result["sum"].item(), 24)
            self.assertEqual(result["drelu"].tolist(), [0, 0, 1])
            self.assertAlmostEqual(result["dtanh"][1].item(), 1)

    def test_optimizer_steps(self) -> None:
        result = probe.optimizers("cpu", probe.torch.float64)
        self.assertAlmostEqual(result["SGD"], 1.2, places=12)
        self.assertAlmostEqual(result["Adam"], 1.0999999995, places=12)

    def test_reproducible_process_and_restore(self) -> None:
        # Keep global RNG, thread and deterministic settings in a child.
        result = subprocess.run(
            [sys.executable, "-B", "-m", "tests.check_torch_environment"],
            check=True, capture_output=True, text=True,
        )
        report = json.loads(result.stdout)
        self.assertEqual(report["threads"], [1, 1])
        self.assertTrue(report["deterministic"])
        self.assertEqual(report["seed"], probe.SEED)
        self.assertTrue(report["exact"]["restored"])
        self.assertTrue(all(report["exact"].values()))
        provenance.verify(report["provenance"])

    def test_drift_in_direct_and_transitive_packages(self) -> None:
        for name in ("torch", "filelock"):
            record = probe.verified_manifest("tests.check_torch_environment")
            record["packages"][name] = "0.invalid"
            with self.assertRaisesRegex(ValueError, name):
                provenance.verify(record)

    def test_mps_agreement(self) -> None:
        if not probe.torch.backends.mps.is_available():
            self.skipTest("MPS unavailable")
        report = probe.mps_smoke()
        self.assertTrue(report["built"])
        self.assertLessEqual(report["max_abs_difference"], probe.FLOAT32)


if __name__ == "__main__":
    unittest.main()
