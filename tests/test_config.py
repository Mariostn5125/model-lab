"""Hardware TOML tests; no device discovery or external data is used."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from modellab.config import load_profile, load_profiles
from modellab.domain import HardwareProfile, ValidationError


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "hardware.toml"


class ProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        # Keep even temporary test files inside the repository.
        self.temp = TemporaryDirectory(prefix="profile-test-", dir=ROOT / "tests")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.template = FIXTURE.read_text(encoding="utf-8")

    def write_profile(self, text: str, name: str = "profile.toml") -> Path:
        path = self.directory / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_all_five_profiles(self) -> None:
        profiles = load_profiles(ROOT / "profiles")
        expected = {
            "rtx4080super-16g": [16],
            "rtx3080-20g": [20],
            "v100-32g-pcie": [32],
            "rtx2060-6g": [6],
            "mixed-v100-rtx4080super": [32, 16],
        }
        self.assertEqual([profile.id for profile in profiles], sorted(expected))
        for profile in profiles:
            with self.subTest(profile=profile.id):
                self.assertEqual(profile.schema_version, 1)
                self.assertGreater(profile.host_ram_budget_bytes, 0)
                self.assertEqual([gpu.usable_vram_bytes for gpu in profile.gpus],
                                 [size * 2**30 for size in expected[profile.id]])
                self.assertEqual(HardwareProfile.from_json(profile.to_json()), profile)
                for gpu in profile.gpus:
                    self.assertGreater(gpu.reserved_margin_bytes, 0)
                    self.assertGreater(gpu.workload_budget_bytes, 0)
                    if "V100" in gpu.model:
                        self.assertEqual(gpu.architecture_constraints, ["sm_70"])
                        self.assertEqual(gpu.cuda_target, "12.9")
        mixed = next(profile for profile in profiles if profile.id.startswith("mixed-"))
        self.assertEqual([gpu.id for gpu in mixed.gpus], ["gpu-0", "gpu-1"])
        self.assertEqual([gpu.model for gpu in mixed.gpus],
                         ["Tesla V100 32 GB PCIe", "RTX 4080 SUPER 16 GB"])

    def test_load_synthetic_fixture(self) -> None:
        profile = load_profile(str(FIXTURE))
        self.assertEqual(profile.id, "synthetic-profile")
        self.assertEqual(profile.gpus[0].workload_budget_bytes, 3584)

    def test_duplicate_gpu_ids(self) -> None:
        gpu_table = self.template[self.template.index("[[gpus]]"):]
        path = self.write_profile(self.template + "\n" + gpu_table)
        with self.assertRaisesRegex(ValidationError, "GPU ids.*duplicate identifiers"):
            load_profile(path)

    def test_missing_host_budget(self) -> None:
        path = self.write_profile(self.template.replace("host_ram_budget_bytes = 8192\n", ""))
        with self.assertRaisesRegex(ValidationError, "missing fields: host_ram_budget_bytes"):
            load_profile(path)

    def test_negative_and_noninteger_sizes(self) -> None:
        for field, initial in (("host_ram_budget_bytes", 8192),
                               ("usable_vram_bytes", 4096),
                               ("reserved_margin_bytes", 512)):
            for invalid in ("-1", "1.5", "true", '"4096"'):
                with self.subTest(field=field, value=invalid):
                    path = self.write_profile(self.template.replace(
                        f"{field} = {initial}", f"{field} = {invalid}"))
                    with self.assertRaisesRegex(ValidationError, f"{field}.*nonnegative integer"):
                        load_profile(path)

    def test_zero_budgets_and_excessive_margin(self) -> None:
        for old, new, field in (
            ("host_ram_budget_bytes = 8192", "host_ram_budget_bytes = 0", "host_ram_budget_bytes"),
            ("usable_vram_bytes = 4096", "usable_vram_bytes = 0", "usable_vram_bytes"),
            ("reserved_margin_bytes = 512", "reserved_margin_bytes = 4096", "reserved_margin_bytes"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValidationError, field):
                    load_profile(self.write_profile(self.template.replace(old, new)))

    def test_unsupported_schema_version(self) -> None:
        path = self.write_profile(self.template.replace("schema_version = 1", "schema_version = 2"))
        with self.assertRaisesRegex(ValidationError, "unsupported schema version"):
            load_profile(path)

    def test_unknown_fields_and_malformed_toml(self) -> None:
        for text, message in (
            ("unexpected = 1\n" + self.template, "unknown fields: unexpected"),
            (self.template + "\nunknown_gpu_field = 1", "unknown fields: unknown_gpu_field"),
            ("[invalid", "profile.toml"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValidationError, message):
                    load_profile(self.write_profile(text))

    def test_duplicate_profile_ids(self) -> None:
        self.write_profile(self.template, "one.toml")
        self.write_profile(self.template, "two.toml")
        with self.assertRaisesRegex(ValidationError, "duplicate hardware profile id"):
            load_profiles(self.directory)

    def test_directory_order_and_missing_paths(self) -> None:
        self.write_profile(self.template.replace("synthetic-profile", "second"), "b.toml")
        self.write_profile(self.template.replace("synthetic-profile", "first"), "a.toml")
        self.write_profile("ignored", "notes.txt")
        self.assertEqual([profile.id for profile in load_profiles(self.directory)], ["first", "second"])
        with self.assertRaises(FileNotFoundError):
            load_profile(self.directory / "absent.toml")
        with self.assertRaises(NotADirectoryError):
            load_profiles(self.directory / "absent")
