"""Hand-calculated synthetic KV/state fixtures, without engine or GPU access."""

from dataclasses import replace
import unittest

from modellab.domain import CacheType, Layer, LayerKind, ValidationError
from modellab.fit import UnsupportedCacheError, account_kv


def attention(index: int = 0, *, heads: int = 2, key: int = 64, value: int = 32,
              window: int | None = None) -> Layer:
    return Layer(index=index, kind=LayerKind.FULL_ATTENTION if window is None else LayerKind.SLIDING_ATTENTION,
                 kv_heads=heads, key_dimension=key, value_dimension=value,
                 sliding_window_tokens=window, latent_dimension=None,
                 recurrent_state_bytes=None, expert_count=0, active_experts=0)


def recurrent(index: int = 0, state: int | None = 123) -> Layer:
    return Layer(index=index, kind=LayerKind.RECURRENT, kv_heads=None,
                 key_dimension=None, value_dimension=None, sliding_window_tokens=None,
                 latent_dimension=None, recurrent_state_bytes=state, expert_count=0, active_experts=0)


class KVTests(unittest.TestCase):
    def test_f16_q8_q4_exact_bytes_with_distinct_key_and_value_geometry(self) -> None:
        # 3 tokens * 2 KV heads. K has 64 values/row; V has 32.
        # f16: 2 bytes/value; q8_0: 34 bytes/32; q4_0: 18 bytes/32.
        for kind, key_bytes, value_bytes, total in (
            (CacheType.F16, 768, 384, 1152),
            (CacheType.Q8_0, 408, 204, 612),
            (CacheType.Q4_0, 216, 108, 324),
        ):
            with self.subTest(kind=kind):
                result = account_kv([attention()], requested_context_tokens=3,
                                    key_cache_type=kind, value_cache_type=kind)
                layer = result.layers[0]
                self.assertTrue(result.complete)
                self.assertTrue(layer.complete)
                self.assertEqual((layer.key_bytes, layer.value_bytes), (key_bytes, value_bytes))
                self.assertEqual((layer.recurrent_bytes, layer.padding_bytes), (0, 0))
                self.assertEqual(layer.total_bytes, total)
                self.assertEqual(result.total_bytes, total)
                self.assertEqual(result.reasons, [])
                self.assertEqual(layer.allocated_tokens, 3)

    def test_mixed_types_and_concurrency(self) -> None:
        result = account_kv([attention()], requested_context_tokens=3, concurrency=3,
                            key_cache_type="q8_0", value_cache_type="q4_0")
        self.assertIs(result.key_cache_type, CacheType.Q8_0)
        self.assertIs(result.value_cache_type, CacheType.Q4_0)
        self.assertEqual(result.layers[0].key_bytes, 1224)
        self.assertEqual(result.layers[0].value_bytes, 324)
        self.assertEqual(result.total_bytes, 1548)
        reverse = account_kv([attention()], requested_context_tokens=3,
                             key_cache_type="q4_0", value_cache_type="q8_0")
        self.assertEqual(reverse.total_bytes, 420)

    def test_gqa_and_mqa_scale_by_kv_head_count(self) -> None:
        for heads, expected in ((1, 576), (2, 1152), (8, 4608)):
            with self.subTest(heads=heads):
                result = account_kv([attention(heads=heads)], requested_context_tokens=3)
                self.assertEqual(result.total_bytes, expected)

    def test_requested_vs_preallocated_context_and_page_rounding(self) -> None:
        result = account_kv([attention()], requested_context_tokens=5,
                            allocated_context_tokens=10, page_size_tokens=4, concurrency=2)
        self.assertEqual(result.requested_context_tokens, 5)
        self.assertEqual(result.allocated_context_tokens, 10)
        self.assertEqual(result.layers[0].retained_tokens, 10)
        self.assertEqual(result.layers[0].allocated_tokens, 12)
        self.assertEqual(result.layers[0].key_bytes, 6144)
        self.assertEqual(result.layers[0].value_bytes, 3072)
        self.assertEqual(result.total_bytes, 9216)
        self.assertTrue(any("preallocated" in text for text in result.assumptions))
        dynamic = account_kv([attention()], requested_context_tokens=5, page_size_tokens=4)
        self.assertEqual(dynamic.allocated_context_tokens, 5)
        self.assertEqual(dynamic.layers[0].allocated_tokens, 8)
        self.assertEqual(dynamic.total_bytes, 3072)
        self.assertIn("Allocation follows requested context.", dynamic.assumptions)
        for context, slots in ((0, 0), (1, 4), (4, 4), (5, 8), (8, 8), (9, 12)):
            with self.subTest(context=context):
                result = account_kv([attention()], requested_context_tokens=context, page_size_tokens=4)
                self.assertEqual(result.layers[0].allocated_tokens, slots)

    def test_window_reclamation_is_opt_in_and_precedes_page_rounding(self) -> None:
        layer = attention(heads=1, key=32, value=32, window=5)
        full = account_kv([layer], requested_context_tokens=11, allocated_context_tokens=20, page_size_tokens=4)
        reclaimed = account_kv([layer], requested_context_tokens=11, allocated_context_tokens=20,
                               page_size_tokens=4, reclaims_window=True)
        self.assertEqual(full.layers[0].allocated_tokens, 20)
        self.assertEqual(full.total_bytes, 2560)
        self.assertEqual(reclaimed.layers[0].retained_tokens, 5)
        self.assertEqual(reclaimed.layers[0].allocated_tokens, 8)
        self.assertEqual(reclaimed.total_bytes, 1024)
        shorter = account_kv([layer], requested_context_tokens=3, page_size_tokens=4, reclaims_window=True)
        self.assertEqual(shorter.layers[0].retained_tokens, 3)
        self.assertEqual(shorter.total_bytes, 512)
        mixed = account_kv([layer, attention(1, heads=1, key=32, value=32)],
                           requested_context_tokens=11, allocated_context_tokens=20,
                           page_size_tokens=4, concurrency=2, reclaims_window=True)
        self.assertEqual(mixed.total_bytes, 7168)
        self.assertEqual(mixed.layers[1].allocated_tokens, 20)  # Full attention never reclaims.

    def test_recurrent_state_never_scales_with_context_or_cache_type(self) -> None:
        for context in (0, 1, 1000, 2**63 - 1):
            with self.subTest(context=context):
                result = account_kv([recurrent()], requested_context_tokens=context, concurrency=3,
                                    page_size_tokens=64, key_cache_type="q4_0", value_cache_type="q8_0")
                layer = result.layers[0]
                self.assertEqual((layer.key_bytes, layer.value_bytes), (0, 0))
                self.assertEqual(layer.recurrent_bytes, 369)
                self.assertEqual(layer.allocated_tokens, 0)
                self.assertEqual(result.total_bytes, 369)
        aligned = account_kv([recurrent()], requested_context_tokens=10, concurrency=3, alignment_bytes=16)
        self.assertEqual(aligned.layers[0].recurrent_bytes, 369)
        self.assertEqual(aligned.layers[0].padding_bytes, 15)
        self.assertEqual(aligned.total_bytes, 384)

    def test_mixed_attention_and_recurrent_layers(self) -> None:
        layers = [attention(7, heads=1, key=32, value=32, window=3),
                  attention(3, heads=1, key=32, value=32), recurrent(2, 80)]
        before = [layer.to_json() for layer in layers]
        result = account_kv(layers, requested_context_tokens=5, allocated_context_tokens=10,
                            concurrency=2, page_size_tokens=4, reclaims_window=True,
                            key_cache_type="q8_0", value_cache_type="q4_0")
        self.assertEqual([layer.layer_index for layer in result.layers], [2, 3, 7])
        self.assertEqual([layer.total_bytes for layer in result.layers], [160, 1248, 416])
        self.assertEqual(result.total_bytes, 1824)
        self.assertEqual([layer.to_json() for layer in layers], before)
        self.assertEqual(account_kv(list(reversed(layers)), requested_context_tokens=5,
                                    allocated_context_tokens=10, concurrency=2, page_size_tokens=4,
                                    reclaims_window=True, key_cache_type="q8_0", value_cache_type="q4_0"), result)

    def test_alignment_is_separate_for_each_side_and_sequence(self) -> None:
        # Per sequence: K=34 -> 48 bytes, V=18 -> 32 bytes; 3 * (48+32).
        result = account_kv([attention(heads=1, key=32, value=32)], requested_context_tokens=1,
                            key_cache_type="q8_0", value_cache_type="q4_0", alignment_bytes=16, concurrency=3)
        layer = result.layers[0]
        self.assertEqual(layer.key_bytes, 102)
        self.assertEqual(layer.value_bytes, 54)
        self.assertEqual(layer.padding_bytes, 84)
        self.assertEqual(result.total_bytes, 240)

    def test_unknown_geometry_has_no_layer_or_report_number(self) -> None:
        for field in ("kv_heads", "key_dimension", "value_dimension"):
            with self.subTest(field=field):
                unknown = replace(attention(1), **{field: None})
                result = account_kv([attention(), unknown], requested_context_tokens=3)
                self.assertFalse(result.complete)
                self.assertIsNone(result.total_bytes)
                self.assertEqual(result.layers[0].total_bytes, 1152)
                layer = result.layers[1]
                self.assertFalse(layer.complete)
                self.assertIsNone(layer.total_bytes)
                for value in (layer.key_bytes, layer.value_bytes, layer.recurrent_bytes, layer.padding_bytes):
                    self.assertIsNone(value)
                self.assertIn(field, result.reasons[0])
                self.assertIn("missing_geometry", result.reasons[0])
        for layers in ([], [recurrent(state=None)]):
            with self.subTest(layers=layers):
                result = account_kv(layers, requested_context_tokens=3)
                self.assertFalse(result.complete)
                self.assertIsNone(result.total_bytes)
                self.assertTrue(result.reasons)
        # Zero tokens must not turn missing geometry into a confident zero.
        unknown = account_kv([replace(attention(), kv_heads=None)], requested_context_tokens=0)
        self.assertIsNone(unknown.total_bytes)

    def test_missing_window_only_blocks_reclamation(self) -> None:
        layer = replace(attention(heads=1, key=32, value=32), kind=LayerKind.SLIDING_ATTENTION)
        full = account_kv([layer], requested_context_tokens=3)
        self.assertTrue(full.complete)
        self.assertEqual(full.total_bytes, 384)
        reclaimed = account_kv([layer], requested_context_tokens=3, reclaims_window=True)
        self.assertIsNone(reclaimed.total_bytes)
        self.assertIsNone(reclaimed.layers[0].allocated_tokens)
        self.assertIn("sliding_window_tokens", reclaimed.reasons[0])

    def test_latent_attention_is_explicitly_unsupported(self) -> None:
        layer = replace(attention(), kind=LayerKind.LATENT_ATTENTION, latent_dimension=64)
        with self.assertRaises(UnsupportedCacheError) as caught:
            account_kv([layer], requested_context_tokens=10)
        self.assertEqual(caught.exception.reason, "unsupported_latent_attention")
        self.assertIn("layer 0", str(caught.exception))

    def test_cache_types_and_quantization_rows_are_not_guessed(self) -> None:
        for kind in ("bf16", "q4_k", "unknown", None, True):
            for side in ("key_cache_type", "value_cache_type"):
                with self.subTest(kind=kind, side=side):
                    with self.assertRaises(UnsupportedCacheError) as caught:
                        account_kv([attention()], requested_context_tokens=3, **{side: kind})
                    self.assertEqual(caught.exception.reason, "unsupported_cache_type")
        for layer, types, message in (
            (attention(heads=2, key=16), {"key_cache_type": "q8_0"}, "key_dimension"),
            (attention(value=16), {"value_cache_type": "q4_0"}, "value_dimension"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValidationError, message):
                    account_kv([layer], requested_context_tokens=3, **types)
        self.assertEqual(account_kv([attention(heads=1, key=3, value=5)],
                                    requested_context_tokens=1).total_bytes, 16)

    def test_invalid_settings_geometry_and_duplicate_layers(self) -> None:
        defaults = {"requested_context_tokens": 3}
        for field, values in (
            ("requested_context_tokens", (-1, True, 1.5, "3", None)),
            ("allocated_context_tokens", (-1, True, 1.5, "3", 2)),
            ("concurrency", (0, -1, True, 1.5)),
            ("page_size_tokens", (0, -1, True, 1.5)),
            ("alignment_bytes", (0, -1, True, 1.5)),
            ("reclaims_window", (1, "false", None)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValidationError, field):
                        account_kv([attention()], **{**defaults, field: value})
        for field in ("kv_heads", "key_dimension", "value_dimension"):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValidationError, field):
                    account_kv([replace(attention(), **{field: 0})], requested_context_tokens=3)
        with self.assertRaisesRegex(ValidationError, "sliding_window_tokens"):
            account_kv([attention(window=0)], requested_context_tokens=3)
        with self.assertRaisesRegex(ValidationError, "duplicate layer index"):
            account_kv([attention(), recurrent()], requested_context_tokens=3)

    def test_known_zero_is_distinct_from_incomplete(self) -> None:
        result = account_kv([attention(), recurrent(1, 0)], requested_context_tokens=0)
        self.assertTrue(result.complete)
        self.assertEqual(result.total_bytes, 0)
        self.assertEqual(result.reasons, [])
        self.assertTrue(all(layer.complete for layer in result.layers))
        self.assertEqual(account_kv([recurrent(state=512)], requested_context_tokens=0,
                                    concurrency=2).total_bytes, 1024)

    def test_overflow_fails_without_allocating_buffers(self) -> None:
        cases = (
            ([attention()], {"requested_context_tokens": 2**63 - 1, "page_size_tokens": 2}),
            ([attention(heads=1, key=1, value=1)], {"requested_context_tokens": 2**62}),
            ([attention(heads=1, key=32, value=32)], {"requested_context_tokens": 2**56}),
            ([attention(0, heads=1, key=32, value=32), attention(1, heads=1, key=32, value=32)],
             {"requested_context_tokens": 2**55}),
            ([recurrent(state=2**62)], {"requested_context_tokens": 1, "concurrency": 2}),
            ([recurrent(state=2**63 - 1)], {"requested_context_tokens": 1, "alignment_bytes": 2}),
        )
        for layers, settings in cases:
            with self.subTest(settings=settings, layers=layers):
                with self.assertRaisesRegex(ValidationError, "overflow"):
                    account_kv(layers, **settings)

    def test_assumptions_record_layout_policy_and_scope(self) -> None:
        result = account_kv([attention()], requested_context_tokens=3, concurrency=2,
                            page_size_tokens=4, alignment_bytes=16,
                            key_cache_type="q8_0", value_cache_type="q4_0")
        self.assertIsInstance(result.assumptions, list)
        text = " ".join(result.assumptions)
        for expected in ("2 sequences", "multiples of 4", "16 bytes", "q8_0", "q4_0",
                         "not reclaimed", "GGML block overhead", "engine support", "MTP", "workspace"):
            with self.subTest(expected=expected):
                self.assertIn(expected, text)
