"""Synthetic placement budgets; all byte expectations are hand-computed."""

from dataclasses import replace
import json
import unittest

from modellab.domain import GPU, HardwareProfile, LayerKind, Model, Quantization, ValidationError
from modellab.placement import (
    Decision, DeviceAllowance, FitReport, HostAllowance, MTPSettings, PlacementPlan, estimate_fit, incomplete_fit,
)
from tests.test_fit import storage, tensor
from tests.test_kv import attention


def inventory(*, heads: bool = False) -> tuple[Model, Quantization]:
    tensors = [tensor("token_embd.weight", [8], "embedding"),
               tensor("blk.0.attn_q.weight", [16], "attention"),
               tensor("blk.0.ffn_gate_exps.weight", [32], "expert"),
               tensor("blk.1.attn_q.weight", [24], "attention"),
               tensor("blk.1.ffn_gate_exps.weight", [48], "expert"),
               tensor("output.weight", [8], "output")]
    if heads:
        tensors.append(tensor("mtp.head.weight", [10], "mtp"))
    model = Model(schema_version=1, id="synthetic-model", architecture="synthetic-moe",
                  revision="synthetic-v1", metadata_digest="synthetic-metadata",
                  tensors=tensors, total_parameters=146 if heads else 136, active_parameters=56,
                  layers=[replace(attention(i, heads=1, key=32, value=32), expert_count=2, active_experts=1) for i in range(2)],
                  context_limit_tokens=4096, mtp_head_count=1 if heads else 0)
    quantization = Quantization(schema_version=1, id="synthetic-quantization", model_id=model.id,
                                artifact_digest="synthetic-artifact", revision="synthetic-v1",
                                tensors=[storage(item.name, alignment=1) for item in tensors],
                                published_file_bytes=None, published_tensor_bytes=None)
    return model, quantization


def profile(first: int = 1000, second: int = 500, host: int = 500) -> HardwareProfile:
    return HardwareProfile(schema_version=1, id="synthetic-profile", host_ram_budget_bytes=host,
                           os_requirements=[], backend_requirements=[], interconnect="synthetic",
                           placement_policy="explicit_per_device", gpus=[
                               GPU(id="gpu-0", model="Synthetic GPU A", usable_vram_bytes=first, reserved_margin_bytes=10,
                                   architecture_constraints=[], cuda_target=None),
                               GPU(id="gpu-1", model="Synthetic GPU B", usable_vram_bytes=second, reserved_margin_bytes=20,
                                   architecture_constraints=[], cuda_target=None),
                           ])


def allowances(staging: int = 0) -> dict[str, DeviceAllowance]:
    return {device: DeviceAllowance(20, 5, staging, 0) for device in ("gpu-0", "gpu-1")}


def fit(model: Model, quantization: Quantization, hardware: HardwareProfile, **kwargs) -> FitReport:
    settings = {"context_tokens": 2, "device_allowances": allowances(), "host_allowance": HostAllowance(0, 7, 0)}
    return estimate_fit(model, quantization, hardware, **{**settings, **kwargs})


class PlacementTests(unittest.TestCase):
    def test_single_gpu_assigns_every_tensor_once(self) -> None:
        model, quantization = inventory()
        before = (model.to_json(), quantization.to_json())
        result = fit(model, quantization, profile())
        self.assertEqual(len(result.assignments), 6)
        self.assertEqual({item.name for item in result.assignments}, {item.name for item in model.tensors})
        self.assertTrue(all(item.device == "gpu-0" for item in result.assignments))
        self.assertEqual(sum(item.resident_bytes for item in result.assignments), 272)
        gpu = result.devices["gpu-0"]
        self.assertEqual(gpu.persistent_bytes, 789)
        self.assertEqual(gpu.peak_bytes, 809)
        self.assertEqual(gpu.required_bytes, 819)
        self.assertEqual(gpu.remaining_bytes, 181)
        self.assertEqual(result.devices["gpu-1"].required_bytes, 20)
        self.assertEqual(result.devices["host"].peak_bytes, 7)
        self.assertEqual(result.decision, Decision.FITS)
        self.assertEqual((model.to_json(), quantization.to_json()), before)
        self.assertEqual(json.loads(result.to_json())["calibration"], "uncalibrated")

    def test_uneven_split_does_not_pool_vram(self) -> None:
        model, quantization = inventory()
        plan = PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "gpu-1"})
        result = fit(model, quantization, profile(2000, 400), plan=plan)
        self.assertEqual(result.devices["gpu-0"].required_bytes, 419)
        self.assertEqual(result.devices["gpu-1"].required_bytes, 445)
        self.assertEqual(result.devices["gpu-1"].remaining_bytes, -45)
        self.assertEqual(result.decision, Decision.DOES_NOT_FIT)
        self.assertEqual([result.devices[d].components_bytes["kv_bytes"] for d in ("gpu-0", "gpu-1")], [256, 256])
        self.assertEqual(sum(item.resident_bytes for item in result.assignments), 272)

    def test_exact_budget_and_one_byte_over_per_gpu(self) -> None:
        model, quantization = inventory()
        plan = PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "gpu-1"})
        exact = fit(model, quantization, profile(419, 445), plan=plan)
        self.assertEqual(exact.decision, Decision.FITS)
        self.assertEqual(exact.devices["gpu-0"].remaining_bytes, 0)
        self.assertEqual(exact.devices["gpu-1"].remaining_bytes, 0)
        over = fit(model, quantization, profile(418, 445), plan=plan)
        self.assertEqual(over.decision, Decision.DOES_NOT_FIT)
        self.assertEqual(over.devices["gpu-0"].remaining_bytes, -1)

    def test_expert_offload_host_peak_and_no_kv_offload(self) -> None:
        model, quantization = inventory()
        plan = PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "gpu-1"}, "all")
        result = fit(model, quantization, profile(host=237), plan=plan, device_allowances=allowances(11),
                     host_allowance=HostAllowance(30, 7, 40))
        assignments = {item.name: item for item in result.assignments}
        self.assertEqual(assignments["blk.0.ffn_gate_exps.weight"].device, "host")
        self.assertEqual(assignments["blk.1.ffn_gate_exps.weight"].device, "host")
        self.assertEqual(sum(item.resident_bytes for item in result.assignments), 272)
        host = result.devices["host"]
        self.assertEqual(host.components_bytes["weights_bytes"], 160)
        self.assertEqual(host.components_bytes["kv_bytes"], 0)
        self.assertEqual(host.persistent_bytes, 197)
        self.assertEqual(host.peak_bytes, 237)
        self.assertEqual(host.remaining_bytes, 0)
        self.assertEqual(result.decision, Decision.FITS)
        self.assertEqual(result.devices["gpu-0"].required_bytes, 366)
        self.assertEqual(result.devices["gpu-1"].required_bytes, 360)
        over = fit(model, quantization, profile(host=236), plan=plan, device_allowances=allowances(11),
                   host_allowance=HostAllowance(30, 7, 40))
        self.assertEqual(over.devices["host"].remaining_bytes, -1)
        self.assertEqual(over.decision, Decision.DOES_NOT_FIT)

    def test_offload_range_only_moves_routed_experts(self) -> None:
        model, quantization = inventory()
        extras = [tensor("blk.1.ffn_up_shexp.weight", [4], "shared_expert"),
                  tensor("blk.1.ffn_gate_inp.weight", [4], "router")]
        model = replace(model, tensors=[*model.tensors, *extras])
        quantization = replace(quantization, tensors=[*quantization.tensors, *(storage(t.name, alignment=1) for t in extras)])
        result = fit(model, quantization, profile(10000), plan=PlacementPlan(offload_experts="1"))
        assignments = {item.name: item.device for item in result.assignments}
        self.assertEqual(assignments["blk.0.ffn_gate_exps.weight"], "gpu-0")
        self.assertEqual(assignments["blk.1.ffn_gate_exps.weight"], "host")
        self.assertTrue(all(assignments[item.name] == "gpu-0" for item in extras))
        self.assertEqual(result.devices["host"].components_bytes["weights_bytes"], 96)
        self.assertEqual(result.devices["gpu-0"].components_bytes["kv_bytes"], 512)

    def test_explicit_host_layer_carries_its_kv(self) -> None:
        model, quantization = inventory()
        result = fit(model, quantization, profile(host=1000),
                     plan=PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "host"}))
        self.assertEqual(result.devices["host"].components_bytes["weights_bytes"], 144)
        self.assertEqual(result.devices["host"].components_bytes["kv_bytes"], 256)
        self.assertEqual(result.devices["gpu-0"].components_bytes["kv_bytes"], 256)

    def test_storage_role_moves_weights_without_moving_kv_or_requiring_expert_staging(self) -> None:
        model, quantization = inventory()
        plan = PlacementPlan(offload_experts="all", storage_roles=("expert",))
        result = estimate_fit(model, quantization, profile(), context_tokens=2, plan=plan,
                              device_allowances={"gpu-0": DeviceAllowance(20, 5)},
                              host_allowance=HostAllowance(engine_state_bytes=7))
        self.assertEqual(result.decision, Decision.FITS)
        self.assertEqual(result.devices["storage"].components_bytes["weights_bytes"], 160)
        self.assertEqual(result.devices["host"].peak_bytes, 7)
        parts = result.devices["gpu-0"].components_bytes
        self.assertEqual((parts["weights_bytes"], parts["kv_bytes"], parts["staging_bytes"]), (112, 512, 0))
        self.assertEqual(sum(row.storage_bytes for row in result.assignments), 160)

        incomplete = replace(model, layers=[model.layers[0], replace(model.layers[1], key_dimension=None)])
        result = fit(incomplete, quantization, profile(), plan=plan)
        self.assertEqual(result.decision, Decision.INCOMPLETE)
        self.assertIsNone(result.devices["gpu-0"].components_bytes["kv_bytes"])
        self.assertEqual(result.devices["storage"].components_bytes["weights_bytes"], 160)

    def test_storage_counts_physical_bytes_even_for_tied_weights(self) -> None:
        model, quantization = inventory()
        model = replace(model, tensors=[replace(item, tied_to="token_embd.weight") if item.name == "output.weight" else item
                                        for item in model.tensors])
        plan = PlacementPlan(share_tied=True, storage_roles=("embedding", "output"))
        result = fit(model, quantization, profile(), plan=plan)
        self.assertEqual(result.devices["storage"].components_bytes["weights_bytes"], 32)
        self.assertEqual(sum(row.resident_bytes for row in result.assignments), 240)
        with self.assertRaisesRegex(ValidationError, "shared across different devices"):
            fit(model, quantization, profile(), plan=replace(plan, storage_roles=("embedding",)))
        with self.assertRaisesRegex(ValidationError, "unknown shard ID"):
            fit(model, quantization, profile(), plan=PlacementPlan(storage_shards=("absent-shard",)))

    def test_mtp_on_counts_inventory_once_and_scales_only_buffers(self) -> None:
        model, quantization = inventory(heads=True)
        settings = MTPSettings(True, 3, head_weight_bytes=999, head_kv_bytes_per_sequence=40, draft_bytes_per_token=8)
        result = fit(model, quantization, profile(10000), concurrency=2, mtp=settings)
        self.assertEqual(result.kv_context_tokens, 5)
        parts = result.devices["gpu-0"].components_bytes
        self.assertEqual(parts["weights_bytes"], 272)
        self.assertEqual(parts["mtp_inventory_weights_bytes"], 20)
        self.assertEqual(parts["mtp_extra_weights_bytes"], 0)
        self.assertEqual(parts["kv_bytes"], 2560)
        self.assertEqual(parts["mtp_head_kv_bytes"], 80)
        self.assertEqual(parts["mtp_draft_bytes"], 48)
        self.assertEqual(result.devices["gpu-0"].required_bytes, 3015)
        self.assertEqual(result.decision, Decision.FITS)

    def test_mtp_off_retains_heads_unless_engine_unloads(self) -> None:
        model, quantization = inventory(heads=True)
        retained = fit(model, quantization, profile(), mtp=MTPSettings(speculative_tokens=8))
        self.assertEqual(retained.kv_context_tokens, 2)
        self.assertEqual(retained.devices["gpu-0"].required_bytes, 839)
        self.assertEqual(retained.devices["gpu-0"].components_bytes["mtp_head_kv_bytes"], 0)
        unloaded = fit(model, quantization, profile(), mtp=MTPSettings(unload_heads_when_disabled=True))
        self.assertEqual(unloaded.devices["gpu-0"].required_bytes, 819)
        head = next(item for item in unloaded.assignments if item.name == "mtp.head.weight")
        self.assertTrue(head.unloaded)
        self.assertEqual(head.resident_bytes, 0)
        self.assertEqual(len(unloaded.assignments), len(model.tensors))

    def test_mtp_external_weights_and_unknown_amounts(self) -> None:
        model, quantization = inventory()
        model = replace(model, mtp_head_count=1)
        retained = fit(model, quantization, profile(), mtp=MTPSettings(head_weight_bytes=20))
        self.assertEqual(retained.devices["gpu-0"].required_bytes, 839)
        unloaded = fit(model, quantization, profile(), mtp=MTPSettings(unload_heads_when_disabled=True))
        self.assertEqual(unloaded.decision, Decision.FITS)
        for settings in (MTPSettings(), MTPSettings(True, 1, head_weight_bytes=20),
                         MTPSettings(True, 1, head_kv_bytes_per_sequence=0, draft_bytes_per_token=0)):
            with self.subTest(settings=settings):
                result = fit(model, quantization, profile(10000), mtp=settings)
                self.assertEqual(result.decision, Decision.INCOMPLETE)
                self.assertIsNone(result.devices["gpu-0"].remaining_bytes)
        supplied = fit(model, quantization, profile(10000),
                       mtp=MTPSettings(True, 1, head_weight_bytes=20, head_kv_bytes_per_sequence=10, draft_bytes_per_token=4))
        self.assertEqual(supplied.decision, Decision.FITS)
        self.assertEqual(supplied.devices["gpu-0"].components_bytes["mtp_extra_weights_bytes"], 20)

    def test_tied_storage_cannot_cross_devices_or_unload_base_storage(self) -> None:
        model, quantization = inventory()
        tensors = [replace(item, shape=[8], tied_to="token_embd.weight") if item.name == "blk.1.attn_q.weight" else item
                   for item in model.tensors]
        tied = replace(model, tensors=tensors)
        with self.assertRaisesRegex(ValidationError, "shared across different devices"):
            fit(tied, quantization, profile(), plan=PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "gpu-1"}, share_tied=True))
        head = tensor("mtp.head.weight", [8], "mtp", tied_to="token_embd.weight")
        with_head = replace(model, tensors=[*model.tensors, head], mtp_head_count=1)
        with_storage = replace(quantization, tensors=[*quantization.tensors, storage(head.name, alignment=1)])
        result = fit(with_head, with_storage, profile(), plan=PlacementPlan(share_tied=True),
                     mtp=MTPSettings(unload_heads_when_disabled=True))
        self.assertEqual(sum(item.resident_bytes for item in result.assignments), 272)
        self.assertEqual(result.devices["gpu-0"].components_bytes["weights_bytes"], 272)

    def test_missing_allowances_geometry_and_latent_never_pass(self) -> None:
        model, quantization = inventory()
        unknown = estimate_fit(model, quantization, profile(), context_tokens=2)
        self.assertEqual(unknown.decision, Decision.INCOMPLETE)
        self.assertIsNone(unknown.devices["gpu-0"].peak_bytes)
        self.assertIsNone(unknown.devices["host"].remaining_bytes)
        self.assertEqual(json.loads(unknown.to_json())["devices"]["gpu-0"]["remaining_bytes"], None)
        for layer in (replace(model.layers[1], key_dimension=None),
                      replace(model.layers[1], kind=LayerKind.LATENT_ATTENTION)):
            with self.subTest(layer=layer):
                partial = replace(model, layers=[model.layers[0], layer])
                result = fit(partial, quantization, profile(), plan=PlacementPlan("per_layer", "gpu-0", {0: "gpu-0", 1: "gpu-1"}))
                self.assertEqual(result.decision, Decision.INCOMPLETE)
                self.assertEqual(result.devices["gpu-0"].decision, Decision.FITS)
                self.assertEqual(result.devices["gpu-1"].decision, Decision.INCOMPLETE)
        offloaded = fit(model, quantization, profile(), plan=PlacementPlan(offload_experts="all"),
                        device_allowances={"gpu-0": DeviceAllowance(0, 0)}, host_allowance=HostAllowance(None, 0))
        self.assertEqual(offloaded.decision, Decision.INCOMPLETE)
        self.assertIsNone(offloaded.devices["host"].components_bytes["pinned_staging_bytes"])

    def test_bad_placement_settings_and_context_limit(self) -> None:
        model, quantization = inventory()
        for plan in (PlacementPlan("per_layer", layer_devices={0: "gpu-0"}),
                     PlacementPlan("per_layer", layer_devices={0: "gpu-0", 1: "missing"}),
                     PlacementPlan(layer_devices={0: "gpu-0"}), PlacementPlan(default_device="host"),
                     PlacementPlan(offload_experts="1-2"), PlacementPlan(offload_experts="2-1")):
            with self.subTest(plan=plan):
                with self.assertRaises(ValidationError):
                    fit(model, quantization, profile(), plan=plan)
        with self.assertRaises(ValidationError):
            fit(model, quantization, profile(), device_allowances={"gpu-0": DeviceAllowance(-1, 0)})
        with self.assertRaises(ValidationError):
            fit(model, quantization, profile(), mtp=MTPSettings(True, 0))
        result = fit(replace(model, context_limit_tokens=1), quantization, profile())
        self.assertEqual(result.decision, Decision.INCOMPLETE)
        self.assertTrue(any("context limit" in reason for reason in result.reasons))
        unresolved = incomplete_fit(profile(), context_tokens=2, concurrency=1, mtp=MTPSettings(), reason="missing_geometry")
        self.assertEqual(unresolved.decision, Decision.INCOMPLETE)
        self.assertTrue(all(item.peak_bytes is None for item in unresolved.devices.values()))
