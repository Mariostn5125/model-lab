"""Mutation tests for the JSON/TOML loaders and fit completeness rules."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modellab import config, domain
from modellab.placement import Decision, HostAllowance, MTPSettings
from tests.fuzz.support import FuzzTest, iterations
from tests.test_domain import FIXTURE, RECORD_TYPES
from tests.test_placement import allowances, fit, inventory, profile

ROOT = Path(__file__).resolve().parents[2]
PROFILE = (FIXTURE.parent / "hardware.toml").read_bytes()


def mutate_object(data, random):
    parent = random.choice([data, *(item for item in data.values() if isinstance(item, dict))])
    if not parent:
        parent = data
    key = random.choice(sorted(parent))
    if random.randrange(3) == 0:
        del parent[key]
    else:
        parent[key] = random.choice([None, True, [], {}, "雪 café", 2**400, -1, float("nan"), float("inf")])


class DataFuzz(FuzzTest):
    def test_seeded_mutations_of_public_domain_json(self):
        random = Random(88021)
        sample = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for cls in RECORD_TYPES:
            for index in range(iterations()):
                value = deepcopy(sample[cls.__name__])
                mutate_object(value, random)
                with self.case(record=cls.__name__, mutation=index):
                    try:
                        record = cls.from_json(json.dumps(value))
                    except domain.ValidationError:
                        continue
                    self.assertEqual(cls.from_json(record.to_json()), record)

    def test_domain_rejects_bad_json_with_declared_error(self):
        for label, blob in (
            ("deep", "[" * 1500 + "0" + "]" * 1500),
            ("digits", '{"schema_version":' + "9" * 5000 + "}"),
            ("utf8", b'{"id":"\xff"}'),
            ("nan", '{"schema_version":NaN}'),
            ("inf", '{"schema_version":Infinity}'),
        ):
            with self.case(blob=label), self.assertRaises(domain.ValidationError):
                domain.HardwareProfile.from_json(blob)

    def test_domain_json_size_is_bounded_before_parsing(self):
        with patch.object(domain, "MAX_RECORD_JSON_SIZE", 32, create=True):
            with self.assertRaisesRegex(domain.ValidationError, "size limit"):
                domain.HardwareProfile.from_json(" " * 33)

    def test_profile_mutations(self):
        random = Random(44019)
        replacements = [b"", b"false", b"[]", b"{}", b'"synthetic unicode \xc3\xa9"', b"0", b"-1",
                        b"1" + b"0" * 85, b"nan", b"inf"]
        with TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "hardware.toml"
            for index in range(iterations()):
                lines = PROFILE.splitlines()
                position = random.choice([i for i, line in enumerate(lines) if b" = " in line])
                if random.randrange(3) == 0:
                    del lines[position]
                else:
                    name, _, _ = lines[position].partition(b" = ")
                    lines[position] = name + b" = " + random.choice(replacements)
                path.write_bytes(b"\n".join(lines))
                with self.case(mutation=index):
                    try:
                        hardware = config.load_profile(path)
                    except domain.ValidationError:
                        continue
                    self.assertGreater(hardware.host_ram_budget_bytes, 0)
                    self.assertTrue(all(gpu.workload_budget_bytes > 0 for gpu in hardware.gpus))

    def test_profile_invalid_bytes_deep_toml_and_big_int_have_declared_error(self):
        with TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "hardware.toml"
            for label, data in (
                ("utf8", b'id = "synthetic-\xff"'),
                ("deep", b"extra = " + b"[" * 1500 + b"0" + b"]" * 1500),
                ("digits", b"host_ram_budget_bytes = " + b"9" * 5000),
            ):
                path.write_bytes(data)
                with self.case(blob=label), self.assertRaises(domain.ValidationError):
                    config.load_profile(path)

    def test_profile_read_uses_a_bounded_size(self):
        with TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "hardware.toml"
            path.write_bytes(PROFILE)
            with patch.object(config, "MAX_PROFILE_BYTES", 64, create=True):
                with self.assertRaisesRegex(domain.ValidationError, "size limit"):
                    config.load_profile(path)

    def test_incomplete_fit_never_passes(self):
        random = Random(92817)
        model, quantization = inventory()
        mutations = (
            (model, {"host_allowance": HostAllowance(0, None, 0)}),
            (model, {"device_allowances": {}}),
            (model, {"mtp": MTPSettings(enabled=True, speculative_tokens=1)}),
            (replace(model, layers=[replace(model.layers[0], key_dimension=None), model.layers[1]]), {}),
            (replace(model, context_limit_tokens=0), {}),
        )
        self.assertIs(fit(model, quantization, profile()).decision, Decision.FITS)
        for index in range(iterations()):
            candidate, options = random.choice(mutations)
            with self.case(mutation=index):
                assessment = fit(candidate, quantization, profile(first=3000 + random.randrange(100)), **options)
                self.assertIs(assessment.decision, Decision.INCOMPLETE)

    def test_fit_does_not_pass_when_matching_storage_and_tensor_rows_are_missing(self):
        model, quantization = inventory()
        partial = replace(model, tensors=model.tensors[:-1])
        storage = replace(quantization, tensors=quantization.tensors[:-1])
        assessment = fit(partial, storage, profile(), device_allowances=allowances())
        self.assertIs(assessment.decision, Decision.INCOMPLETE)
