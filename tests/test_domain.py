"""Offline contract tests using only synthetic metadata and aggregate results."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import unittest

from modellab.domain import (
    CacheType, Engine, EngineFamily, GPU, HardwareProfile, Layer, LayerKind,
    Metric, Model, Quantization, Record, Result, ResultStatus, Run, RunStatus,
    Tensor, ValidationError,
)


RECORD_TYPES = (Model, Quantization, Engine, HardwareProfile, Run, Result)
FIXTURE = Path(__file__).parent / "fixtures" / "domain_records.json"


class DomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixtures = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_round_trip_every_record(self) -> None:
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                original = self.fixtures[cls.__name__]
                record = cls.from_json(json.dumps(original))
                restored = cls.from_json(record.to_json())
                self.assertEqual(restored, record)
                self.assertEqual(json.loads(restored.to_json()), original)
                self.assertEqual(restored.id, original["id"])
                self.assertEqual(restored.schema_version, 1)
                self.assertEqual(restored.to_json(), record.to_json())

    def test_nested_objects_are_typed(self) -> None:
        model = Model.from_dict(self.fixtures["Model"])
        profile = HardwareProfile.from_dict(self.fixtures["HardwareProfile"])
        engine = Engine.from_dict(self.fixtures["Engine"])
        run = Run.from_dict(self.fixtures["Run"])
        result = Result.from_dict(self.fixtures["Result"])
        self.assertIsInstance(model.tensors[0], Tensor)
        self.assertIsInstance(model.layers[0], Layer)
        self.assertIs(model.layers[0].kind, LayerKind.FULL_ATTENTION)
        self.assertIsInstance(profile.gpus[0], GPU)
        self.assertIs(engine.family, EngineFamily.LLAMA_CPP)
        self.assertIs(engine.cache_types[0], CacheType.F16)
        self.assertIs(run.status, RunStatus.COMPLETE)
        self.assertIsInstance(result.metrics["decode"], Metric)
        self.assertIs(result.status, ResultStatus.COMPLETE)

    def test_missing_fields_are_rejected_for_every_record(self) -> None:
        for cls in RECORD_TYPES:
            original = self.fixtures[cls.__name__]
            for name in original:
                with self.subTest(record=cls.__name__, field=name):
                    data = deepcopy(original)
                    del data[name]
                    with self.assertRaisesRegex(ValidationError, f"missing fields: {name}"):
                        cls.from_json(json.dumps(data))

    def test_unsupported_versions_and_invalid_ids(self) -> None:
        for cls in RECORD_TYPES:
            for version in (0, 2, 999):
                with self.subTest(record=cls.__name__, version=version):
                    data = deepcopy(self.fixtures[cls.__name__])
                    data["schema_version"] = version
                    with self.assertRaisesRegex(ValidationError, "unsupported schema version"):
                        cls.from_dict(data)
            record = cls.from_dict(self.fixtures[cls.__name__])
            for value in ("", " ", None, 1):
                with self.subTest(record=cls.__name__, id=value):
                    with self.assertRaisesRegex(ValidationError, "id.*nonempty string"):
                        replace(record, id=value)
            for version in (-1, True, 1.0, "1"):
                with self.subTest(record=cls.__name__, version=version):
                    with self.assertRaisesRegex(ValidationError, "schema_version.*nonnegative integer"):
                        replace(record, schema_version=version)

    def test_negative_counts_sizes_and_times(self) -> None:
        cases = (
            (Model, "total_parameters"), (Model, "mtp_head_count"),
            (Quantization, "published_tensor_bytes"),
            (Quantization, "published_file_bytes"),
            (HardwareProfile, "host_ram_budget_bytes"),
            (Run, "created_at_ns"), (Run, "started_at_ns"),
            (Run, "ended_at_ns"), (Run, "repeat_count"),
            (Result, "sample_count"),
        )
        for cls, name in cases:
            with self.subTest(record=cls.__name__, field=name):
                record = cls.from_dict(self.fixtures[cls.__name__])
                with self.assertRaisesRegex(ValidationError, f"{name}.*nonnegative integer"):
                    replace(record, **{name: -1})
                data = deepcopy(self.fixtures[cls.__name__])
                data[name] = -1
                with self.assertRaisesRegex(ValidationError, f"{name}.*nonnegative integer"):
                    cls.from_json(json.dumps(data))

    def test_nested_validation_and_clear_field_errors(self) -> None:
        cases = (
            ("Model", ("tensors", 0, "shape", 0), -1, "shape"),
            ("Model", ("layers", 0, "recurrent_state_bytes"), -1, "recurrent_state_bytes"),
            ("Model", ("layers", 0, "kind"), "unknown", "kind"),
            ("Quantization", ("tensors", 0, "block_bytes"), -1, "block_bytes"),
            ("Quantization", ("tensors", 0, "overhead_bytes"), -1, "overhead_bytes"),
            ("HardwareProfile", ("gpus", 0, "usable_vram_bytes"), -1, "usable_vram_bytes"),
            ("HardwareProfile", ("gpus", 0, "reserved_margin_bytes"), -1, "reserved_margin_bytes"),
            ("Run", ("settings", "context_tokens"), -1, "context_tokens"),
            ("Run", ("settings", "mtp_enabled"), "false", "mtp_enabled"),
            ("Result", ("fit", "host", "peak_bytes"), -1, "peak_bytes"),
            ("Result", ("fit", "gpus", "gpu-0", "components_bytes", "cache"), -1, "cache"),
        )
        classes = {cls.__name__: cls for cls in RECORD_TYPES}
        for name, path, value, message in cases:
            with self.subTest(record=name, path=path):
                data = deepcopy(self.fixtures[name])
                target = data
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaisesRegex(ValidationError, message):
                    classes[name].from_dict(data)
        data = deepcopy(self.fixtures["HardwareProfile"])
        del data["gpus"][0]["reserved_margin_bytes"]
        with self.assertRaisesRegex(ValidationError, r"gpus\[0\].*missing fields: reserved_margin_bytes"):
            HardwareProfile.from_dict(data)

    def test_strict_json_objects_and_unknown_fields(self) -> None:
        for text in ("[]", "null", "42", "{"):
            with self.subTest(text=text):
                with self.assertRaises(ValidationError):
                    Model.from_json(text)
        with self.assertRaisesRegex(ValidationError, "duplicate JSON field"):
            Model.from_json('{"schema_version": 1, "schema_version": 2}')
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                data = deepcopy(self.fixtures[cls.__name__])
                data["typo"] = 1
                with self.assertRaisesRegex(ValidationError, "unknown fields: typo"):
                    cls.from_dict(data)

    def test_integer_precision_and_type_rejection(self) -> None:
        run = Run.from_dict(self.fixtures["Run"])
        result = Result.from_dict(self.fixtures["Result"])
        restored = Result.from_json(result.to_json())
        self.assertEqual(restored.metrics["elapsed"].value, 1234567890123456789)
        self.assertIs(type(restored.metrics["elapsed"].value), int)
        for value in (True, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValidationError, "created_at_ns"):
                    replace(run, created_at_ns=value)
        for unit in ("bytes", "ns", "count"):
            for value in (1.5, True, -1):
                with self.subTest(unit=unit, value=value):
                    with self.assertRaises(ValidationError):
                        Metric(unit=unit, value=value, uncertainty=None)
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValidationError, "finite"):
                    Metric(unit="score", value=value, uncertainty=None)
                with self.assertRaisesRegex(ValidationError, "non-finite"):
                    Metric.from_json(json.dumps({"unit": "score", "value": value, "uncertainty": None}))

    def test_failed_and_unsupported_metrics_are_null_with_reason(self) -> None:
        original = Result.from_dict(self.fixtures["Result"])
        for status in (ResultStatus.FAILED, ResultStatus.UNSUPPORTED):
            with self.subTest(status=status):
                with self.assertRaisesRegex(ValidationError, "reason_code"):
                    replace(original, status=status)
                with self.assertRaisesRegex(ValidationError, "must be null"):
                    replace(original, status=status, reason_code="synthetic_failure")
                result = replace(
                    original, status=status, reason_code="synthetic_failure",
                    sample_count=0, fit=None,
                    metrics={"decode": Metric(unit="tokens/s", value=None, uncertainty=None)},
                )
                self.assertEqual(Result.from_json(result.to_json()), result)

    def test_nullable_fields_and_lifecycle_order(self) -> None:
        run = Run.from_dict(self.fixtures["Run"])
        planned = replace(run, status=RunStatus.PLANNED, started_at_ns=None, ended_at_ns=None)
        self.assertEqual(Run.from_json(planned.to_json()), planned)
        with self.assertRaisesRegex(ValidationError, "chronological"):
            replace(run, ended_at_ns=0)
        engine = Engine.from_dict(self.fixtures["Engine"])
        remote = replace(engine, binary_digest=None, server_fingerprint="synthetic-server-v1")
        self.assertEqual(Engine.from_json(remote.to_json()), remote)
        with self.assertRaisesRegex(ValidationError, "binary_digest or server_fingerprint"):
            replace(engine, binary_digest=None)

    def test_duplicate_gpu_ids_and_budget_boundaries(self) -> None:
        profile = HardwareProfile.from_dict(self.fixtures["HardwareProfile"])
        gpu = profile.gpus[0]
        self.assertEqual(gpu.workload_budget_bytes, 15 * 2**30)
        with self.assertRaisesRegex(ValidationError, "duplicate identifiers"):
            replace(profile, gpus=[gpu, gpu])
        with self.assertRaisesRegex(ValidationError, "at least one GPU"):
            replace(profile, gpus=[])
        for margin in (gpu.usable_vram_bytes, gpu.usable_vram_bytes + 1):
            with self.subTest(margin=margin):
                with self.assertRaisesRegex(ValidationError, "reserved_margin_bytes"):
                    replace(gpu, reserved_margin_bytes=margin)
        self.assertEqual(replace(gpu, reserved_margin_bytes=0).workload_budget_bytes, gpu.usable_vram_bytes)

    def test_serialization_revalidates_mutable_containers(self) -> None:
        profile = HardwareProfile.from_dict(self.fixtures["HardwareProfile"])
        profile.gpus.append(profile.gpus[0])
        with self.assertRaisesRegex(ValidationError, "duplicate identifiers"):
            profile.to_json()

    def test_inconsistent_metadata_is_rejected(self) -> None:
        model = Model.from_dict(self.fixtures["Model"])
        quantization = Quantization.from_dict(self.fixtures["Quantization"])
        cases: list[tuple[Record, dict[str, object], str]] = [
            (model, {"active_parameters": model.total_parameters + 1}, "active_parameters"),
            (model, {"layers": [model.layers[0], model.layers[0]]}, "duplicate identifiers"),
            (model, {"tensors": [replace(model.tensors[0], tied_to="missing")]}, "tied_to"),
            (quantization, {"published_tensor_bytes": 2, "published_file_bytes": 1}, "published_tensor_bytes"),
        ]
        for record, changes, message in cases:
            with self.subTest(record=type(record).__name__, changes=changes):
                with self.assertRaisesRegex(ValidationError, message):
                    replace(record, **changes)
