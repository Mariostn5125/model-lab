"""Smoke-test the public entry points without external dependencies."""

from pathlib import Path
import subprocess
import sys
import unittest


class CliSmokeTest(unittest.TestCase):
    def test_cli(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for entry in (
            [sys.executable, "-m", "modellab"],
            [str(root / "bin" / "modellab")],
        ):
            for command in (None, "scout", "fit", "run", "report"):
                with self.subTest(entry=entry, command=command, mode="help"):
                    args = [] if command is None else [command]
                    result = subprocess.run(
                        [*entry, *args, "--help"], cwd=root,
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage: modellab", result.stdout)
                    if command is None:
                        for name in ("scout", "fit", "run", "report"):
                            self.assertIn(name, result.stdout)
                if command is not None:
                    with self.subTest(entry=entry, command=command, mode="stub"):
                        result = subprocess.run(
                            [*entry, command], cwd=root,
                            capture_output=True, text=True, check=False,
                        )
                        self.assertEqual(result.returncode, 2)
                        self.assertIn("required" if command in ("scout", "fit", "run") else "not implemented yet", result.stderr)
            for args in ([], ["unknown"], ["fit", "--unknown"]):
                with self.subTest(entry=entry, args=args, mode="invalid"):
                    result = subprocess.run(
                        [*entry, *args], cwd=root,
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("usage: modellab", result.stderr)
