"""Synthetic Qwen3-MoE layouts and their exact stored weight bytes."""

from io import BytesIO
import unittest

from modellab.domain import ValidationError
from modellab.fit import account_weights
from modellab.metadata import normalize_config, read_gguf
from tests.test_fit import storage
from tests.test_metadata_gguf import dense_entries, gguf, normalized


def qwen3_config() -> dict[str, object]:
    return {
        "model_type": "qwen3_moe", "num_hidden_layers": 2, "hidden_size": 8,
        "vocab_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "max_position_embeddings": 1024, "moe_intermediate_size": 6,
        "num_experts": 4, "num_experts_per_tok": 2,
    }


def qwen3_entries() -> list[tuple[str, int, object]]:
    # Without an explicit expert width, GGUF feed_forward_length supplies it.
    entries = [(key, tag, 256 if key == "qwen3moe.feed_forward_length" else value)
               for key, tag, value in dense_entries("qwen3moe")]
    return entries + [("qwen3moe.expert_count", 4, 2), ("qwen3moe.expert_used_count", 4, 1)]


class Qwen3MetadataTests(unittest.TestCase):
    def test_bias_free_projection_and_per_head_norm_layout(self) -> None:
        model = normalize_config(qwen3_config(), model_id="synthetic-qwen3", revision="synthetic-v1")
        tensors = {item.name: item for item in model.tensors}
        self.assertEqual(len(tensors), 45)
        self.assertFalse(any("bias" in name or "shared_expert" in name for name in tensors))
        for i in range(2):
            self.assertEqual(tensors[f"model.layers.{i}.self_attn.q_norm.weight"].shape, [4])
            self.assertEqual(tensors[f"model.layers.{i}.self_attn.k_norm.weight"].shape, [4])
            self.assertEqual(tensors[f"model.layers.{i}.mlp.experts.3.down_proj.weight"].shape, [8, 6])
            self.assertEqual(model.layers[i].expert_count, 4)
            self.assertEqual(model.layers[i].active_experts, 2)
        self.assertEqual(model.total_parameters, 1912)
        self.assertEqual(model.active_parameters, 1336)
        weights = account_weights(model.tensors, [storage(item.name) for item in model.tensors])
        self.assertEqual(weights.total.stored_bytes, 3824)
        self.assertEqual(weights.by_role["norm"].stored_bytes, 112)
        self.assertEqual(weights.by_role["attention"].stored_bytes, 768)
        self.assertEqual(weights.by_role["expert"].stored_bytes, 2304)  # ALL four resident experts.
        self.assertEqual(weights.by_role["router"].stored_bytes, 128)

    def test_shared_expert_requires_explicit_configuration(self) -> None:
        model = normalize_config({**qwen3_config(), "shared_expert_intermediate_size": 4},
                                 model_id="synthetic-qwen3", revision="synthetic-v1")
        self.assertEqual(model.total_parameters, 2120)
        self.assertEqual(model.active_parameters, 1544)
        tensors = {item.name: item for item in model.tensors}
        self.assertEqual(tensors["model.layers.0.mlp.shared_expert.up_proj.weight"].shape, [4, 8])
        self.assertEqual(tensors["model.layers.0.mlp.shared_expert_gate.weight"].shape, [1, 8])

    def test_alias_explicit_head_dimension_and_invalid_biases(self) -> None:
        config = qwen3_config()
        del config["model_type"]
        config.update(architectures=["Qwen3MoeForCausalLM"], head_dim=3)
        model = normalize_config(config, model_id="synthetic-qwen3", revision="synthetic-v1")
        self.assertEqual(model.architecture, "qwen3_moe")
        self.assertTrue(all(item.shape == [3] for item in model.tensors if "_norm.weight" in item.name))
        for key in ("attention_bias", "mlp_bias"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValidationError, "bias-free"):
                    normalize_config({**qwen3_config(), key: True}, model_id="synthetic-qwen3", revision="synthetic-v1")

    def test_gguf_qwen3_mixed_bf16_k_quant_and_norms(self) -> None:
        fixture = gguf(qwen3_entries(), [
            ("token_embd.weight", (32, 2), 30, 0),
            ("blk.0.attn_q_norm.weight", (8,), 0, 128),
            ("blk.0.attn_k_norm.weight", (8,), 0, 160),
            ("blk.0.ffn_down_exps.weight", (256, 32, 2), 12, 192),
            ("output_norm.weight", (32,), 30, 9408),
        ])
        model, quantization = normalized(fixture.data)
        self.assertEqual(model.architecture, "qwen3_moe")
        self.assertEqual(model.layers[0].expert_count, 2)
        self.assertEqual(model.total_parameters, 16496)
        self.assertEqual(model.active_parameters, 8304)
        result = account_weights(model.tensors, quantization.tensors)
        self.assertEqual(result.total.stored_bytes, 9472)
        self.assertEqual(result.total.padding_bytes, 0)
        self.assertEqual(result.by_role["expert"].stored_bytes, 9216)
        parsed = read_gguf(BytesIO(fixture.data))
        self.assertEqual(sum(item.stored_bytes for item in parsed.tensors), result.total.stored_bytes)

    def test_gguf_expert_width_bias_or_norm_shape_mismatch_fails(self) -> None:
        embedding = ("token_embd.weight", (32, 2), 30, 0)
        cases = (
            (qwen3_entries() + [("qwen3moe.expert_feed_forward_length", 4, 128)],
             [embedding, ("blk.0.ffn_down_exps.weight", (256, 32, 2), 12, 128)], "feed-forward geometry"),
            (qwen3_entries(), [embedding, ("blk.0.attn_q.bias", (32,), 0, 128)], "bias-free"),
            (qwen3_entries(), [embedding, ("blk.0.attn_q_norm.weight", (32,), 0, 128)], "norm shape"),
        )
        for entries, tensors, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValidationError, message):
                    normalized(gguf(entries, tensors).data)
