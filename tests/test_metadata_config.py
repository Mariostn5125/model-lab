"""Synthetic architecture geometry; no model artifacts or evaluation data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from modellab.domain import LayerKind, Model, ValidationError
from modellab.metadata import UnresolvedMetadata, load_config, normalize_config


def dense_config() -> dict[str, object]:
    return {
        "model_type": "llama", "num_hidden_layers": 2, "hidden_size": 8,
        "vocab_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "intermediate_size": 12, "max_position_embeddings": 1024,
    }


def moe_config() -> dict[str, object]:
    return {
        **dense_config(), "model_type": "qwen2_moe", "num_experts": 4,
        "num_experts_per_tok": 2, "moe_intermediate_size": 6,
        "shared_expert_intermediate_size": 4, "sliding_window": 16,
        "use_sliding_window": True, "max_window_layers": 1,
    }


def normalize(config: dict[str, object]) -> Model:
    return normalize_config(config, model_id="synthetic-model", revision="synthetic-v1")


class ConfigMetadataTests(unittest.TestCase):
    def test_dense_tensor_and_layer_map(self) -> None:
        model = normalize(dense_config())
        shapes = {tensor.name: tensor.shape for tensor in model.tensors}
        self.assertEqual(len(shapes), 21)
        self.assertEqual(shapes["model.embed_tokens.weight"], [16, 8])
        self.assertEqual(shapes["model.layers.0.self_attn.q_proj.weight"], [8, 8])
        self.assertEqual(shapes["model.layers.0.self_attn.k_proj.weight"], [4, 8])
        self.assertEqual(shapes["model.layers.0.self_attn.v_proj.weight"], [4, 8])
        self.assertEqual(shapes["model.layers.1.mlp.down_proj.weight"], [8, 12])
        self.assertEqual(shapes["model.norm.weight"], [8])
        self.assertEqual(shapes["lm_head.weight"], [16, 8])
        self.assertEqual(model.total_parameters, 1256)
        self.assertEqual(model.active_parameters, 1256)
        self.assertEqual(model.context_limit_tokens, 1024)
        self.assertEqual(model.mtp_head_count, 0)
        self.assertEqual(len(model.layers), 2)
        for layer in model.layers:
            self.assertIs(layer.kind, LayerKind.FULL_ATTENTION)
            self.assertEqual((layer.kv_heads, layer.key_dimension, layer.value_dimension), (1, 4, 4))
            self.assertEqual((layer.expert_count, layer.active_experts), (0, 0))
            self.assertIsNone(layer.sliding_window_tokens)
        self.assertEqual(Model.from_json(model.to_json()), model)

    def test_moe_experts_shared_weights_and_windows(self) -> None:
        model = normalize(moe_config())
        tensors = {tensor.name: tensor for tensor in model.tensors}
        self.assertEqual(len(tensors), 55)
        self.assertEqual(tensors["model.layers.0.mlp.experts.3.gate_proj.weight"].shape, [6, 8])
        self.assertEqual(tensors["model.layers.0.mlp.experts.3.down_proj.weight"].shape, [8, 6])
        self.assertEqual(tensors["model.layers.0.mlp.shared_expert.up_proj.weight"].shape, [4, 8])
        self.assertEqual(tensors["model.layers.0.mlp.shared_expert_gate.weight"].shape, [1, 8])
        self.assertEqual(tensors["model.layers.0.mlp.gate.weight"].shape, [4, 8])
        self.assertEqual(tensors["model.layers.0.self_attn.k_proj.bias"].shape, [4])
        self.assertNotIn("model.layers.0.self_attn.o_proj.bias", tensors)
        self.assertEqual(model.total_parameters, 2136)
        self.assertEqual(model.active_parameters, 1560)
        self.assertEqual([layer.expert_count for layer in model.layers], [4, 4])
        self.assertEqual([layer.active_experts for layer in model.layers], [2, 2])
        self.assertEqual([layer.kind for layer in model.layers],
                         [LayerKind.SLIDING_ATTENTION, LayerKind.FULL_ATTENTION])
        self.assertEqual([layer.sliding_window_tokens for layer in model.layers], [16, None])
        self.assertEqual(Model.from_json(model.to_json()), model)

    def test_sparse_schedule_and_dense_override(self) -> None:
        for changes in ({"decoder_sparse_step": 2}, {"mlp_only_layers": [0]}):
            with self.subTest(changes=changes):
                model = normalize({**moe_config(), **changes})
                self.assertEqual([layer.expert_count for layer in model.layers], [0, 4])
                self.assertEqual(model.total_parameters, 1712)
                self.assertEqual(model.active_parameters, 1424)
                names = {tensor.name for tensor in model.tensors}
                self.assertIn("model.layers.0.mlp.up_proj.weight", names)
                self.assertNotIn("model.layers.0.mlp.experts.0.up_proj.weight", names)

    def test_explicit_heads_tying_and_biases(self) -> None:
        tied = normalize({**dense_config(), "tie_word_embeddings": True})
        self.assertEqual(tied.total_parameters, 1128)
        self.assertEqual(tied.tensors[-1].tied_to, "model.embed_tokens.weight")
        explicit = normalize({**dense_config(), "head_dim": 3, "attention_bias": True, "mlp_bias": True})
        shapes = {tensor.name: tensor.shape for tensor in explicit.tensors}
        self.assertEqual(shapes["model.layers.0.self_attn.q_proj.weight"], [6, 8])
        self.assertEqual(shapes["model.layers.0.self_attn.o_proj.weight"], [8, 6])
        self.assertEqual(shapes["model.layers.0.self_attn.o_proj.bias"], [8])
        self.assertEqual(shapes["model.layers.0.mlp.down_proj.bias"], [8])

    def test_architecture_aliases_and_digest_stability(self) -> None:
        config = dense_config()
        original = normalize(config)
        self.assertEqual(normalize(dict(reversed(list(config.items())))), original)
        self.assertNotEqual(normalize({**config, "max_position_embeddings": 2048}).metadata_digest,
                            original.metadata_digest)
        del config["model_type"]
        model = normalize({**config, "architectures": ["LlamaForCausalLM"]})
        self.assertEqual(model.architecture, "llama")

    def test_unknown_or_missing_geometry_remains_unresolved(self) -> None:
        cases = [({**dense_config(), "model_type": "synthetic-unknown"}, "unsupported_architecture"),
                 ({**dense_config(), "architectures": ["Qwen2MoeForCausalLM"]}, "conflicting_architecture"),
                 ({**dense_config(), "architectures": ["CustomForCausalLM"]}, "unsupported_architecture"),
                 ({**dense_config(), "hidden_size": 7}, "missing_geometry")]
        for field in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                      "num_key_value_heads", "intermediate_size", "max_position_embeddings", "vocab_size"):
            config = dense_config()
            del config[field]
            cases.append((config, "missing_geometry"))
        for field in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
            config = moe_config()
            del config[field]
            cases.append((config, "missing_geometry"))
        for config, reason in cases:
            with self.subTest(config=config, reason=reason):
                with self.assertRaises(UnresolvedMetadata) as caught:
                    normalize(config)
                self.assertEqual(caught.exception.reason, reason)

    def test_mtp_is_never_silently_discarded(self) -> None:
        for key in ("mtp_head_count", "num_nextn_predict_layers"):
            self.assertEqual(normalize({**dense_config(), key: 0}).mtp_head_count, 0)
            with self.subTest(key=key):
                with self.assertRaisesRegex(UnresolvedMetadata, "unsupported_mtp_layout"):
                    normalize({**moe_config(), key: 2})
        with self.assertRaisesRegex(ValidationError, "MTP head counts disagree"):
            normalize({**dense_config(), "mtp_head_count": 1, "num_nextn_predict_layers": 2})

    def test_invalid_values_and_allocation_limits(self) -> None:
        for field, value in (("num_hidden_layers", 4097), ("hidden_size", -1),
                             ("num_attention_heads", 0), ("num_key_value_heads", 3),
                             ("num_key_value_heads", True), ("head_dim", 1.5),
                             ("tie_word_embeddings", "false")):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    normalize({**dense_config(), field: value})
        for changes in ({"num_experts_per_tok": 5}, {"mlp_only_layers": [2]},
                        {"mlp_only_layers": [0, 0]}, {"decoder_sparse_step": 0},
                        {"attention_bias": False}, {"mlp_bias": True}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    normalize({**moe_config(), **changes})
        with patch("modellab.metadata.architectures.MAX_TENSORS", 10):
            with self.assertRaisesRegex(ValidationError, "tensor count"):
                normalize(dense_config())
        with patch("modellab.metadata.architectures.MAX_PARAMETERS", 100):
            with self.assertRaisesRegex(ValidationError, "overflow"):
                normalize(dense_config())

    def test_windows_require_unambiguous_layer_rules(self) -> None:
        config = {**dense_config(), "layer_types": ["full_attention", "sliding_attention"], "sliding_window": 8}
        self.assertEqual([layer.sliding_window_tokens for layer in normalize(config).layers], [None, 8])
        for changes in ({"layer_types": ["full_attention"]}, {"sliding_window": None},
                        {"layer_types": ["recurrent", "full_attention"]}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    normalize({**config, **changes})
        with self.assertRaisesRegex(UnresolvedMetadata, "missing_geometry"):
            normalize({**dense_config(), "sliding_window": 8})

    def test_load_json_and_reject_bad_inputs(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).parent, prefix="metadata-test-") as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(dense_config()), encoding="utf-8")
            self.assertEqual(load_config(path, model_id="synthetic-model", revision="synthetic-v1"), normalize(dense_config()))
            for raw in (b"{", b"[]", b"null", b"\xff", b'{"hidden_size": 8, "hidden_size": 4}', b'{"x": NaN}'):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaises(ValidationError):
                        load_config(path, model_id="synthetic-model", revision="synthetic-v1")
            path.write_bytes(b" " * 129)
            with patch("modellab.metadata.config.MAX_CONFIG_BYTES", 128):
                with self.assertRaisesRegex(ValidationError, "byte limit"):
                    load_config(path, model_id="synthetic-model", revision="synthetic-v1")
        for value in (float("inf"), float("nan"), object()):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    normalize({**dense_config(), "extra": value})
