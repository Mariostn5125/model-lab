"""Explicit tensor-layout rules for Llama, Qwen2-MoE and Qwen3-MoE.

Shapes use logical [output, input] matrix order. Counts describe unique logical
parameters, not resident bytes or engine tying behavior. Qwen routed parameters
are counted at top-k per token; shared experts and routers remain active.

Architecture defaults: untied embeddings; Llama has no projection/MLP biases;
Qwen2-MoE has Q/K/V biases, a shared-expert gate and no output/MLP biases.
Qwen3-MoE has no projection biases and has Q/K RMSNorm weights of [head_dim],
shared across heads, not [head_count, head_dim]. Shared experts are absent by
default; an explicit shared_expert_intermediate_size enables the same shared
expert and scalar gate layout used by Qwen2-MoE. All rules use two block RMSNorm
weights and a final RMSNorm. Missing KV heads are not
inferred. A missing head_dim is derived only from an exact hidden/head division.
Nonzero MTP counts are recognized but unresolved: these base architectures
do not specify a fork's MTP tensor layout. No imaginary head weights are added.
"""

from dataclasses import dataclass
from math import prod

from modellab.domain import Layer, LayerKind, Model, SCHEMA_VERSION, Tensor, ValidationError


MAX_LAYERS = 4096
MAX_TENSORS = 100_000
MAX_DIMENSION = 2**31 - 1
MAX_PARAMETERS = 2**63 - 1


class UnresolvedMetadata(ValidationError):
    """Geometry cannot safely be normalized; reason is a stable category."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


def integer(config: dict[str, object], key: str, *, minimum: int = 1,
            maximum: int = MAX_DIMENSION) -> int:
    if key not in config or config[key] is None:
        raise UnresolvedMetadata("missing_geometry", f"{key} is required")
    value = config[key]
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValidationError(f"{key}: expected an integer in [{minimum}, {maximum}]")
    return value


def _boolean(config: dict[str, object], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if type(value) is not bool:
        raise ValidationError(f"{key}: expected a boolean")
    return value


def architecture(config: dict[str, object]) -> str:
    aliases = {"LlamaForCausalLM": "llama", "Qwen2MoeForCausalLM": "qwen2_moe",
               "Qwen3MoeForCausalLM": "qwen3_moe"}
    model_type = config.get("model_type")
    declared = config.get("architectures")
    if declared is not None:
        if not isinstance(declared, list) or not declared or any(type(x) is not str for x in declared):
            raise ValidationError("architectures: expected a nonempty string array")
        names = {aliases.get(name) for name in declared}
        if None in names or len(names) != 1:
            raise UnresolvedMetadata("unsupported_architecture", "no rule for declared architectures")
        inferred = next(iter(names))
        if model_type is None:
            model_type = inferred
        elif model_type != inferred:
            raise UnresolvedMetadata("conflicting_architecture", "model_type and architectures disagree")
    if model_type not in ("llama", "qwen2_moe", "qwen3_moe"):
        raise UnresolvedMetadata("unsupported_architecture", "supported model_type values are llama, qwen2_moe and qwen3_moe")
    return model_type


def _layer_kinds(config: dict[str, object], count: int) -> list[tuple[LayerKind, int | None]]:
    explicit = config.get("layer_types")
    enabled = _boolean(config, "use_sliding_window", False)
    window = config.get("sliding_window")
    if window is not None:
        window = integer(config, "sliding_window")
    if explicit is not None:
        if not isinstance(explicit, list) or len(explicit) != count:
            raise ValidationError("layer_types: expected one entry per layer")
        kinds: list[LayerKind] = []
        for value in explicit:
            if value not in ("full_attention", "sliding_attention"):
                raise UnresolvedMetadata("unsupported_layer_type", "only full and sliding attention have rules")
            kinds.append(LayerKind(value))
    elif enabled:
        # Qwen-style lower max_window_layers blocks use sliding attention.
        boundary = integer(config, "max_window_layers", minimum=0, maximum=count)
        kinds = [LayerKind.SLIDING_ATTENTION if i < boundary else LayerKind.FULL_ATTENTION
                 for i in range(count)]
    else:
        if window is not None and "use_sliding_window" not in config:
            raise UnresolvedMetadata("missing_geometry", "sliding_window needs layer_types or use_sliding_window")
        kinds = [LayerKind.FULL_ATTENTION] * count
    if LayerKind.SLIDING_ATTENTION in kinds and window is None:
        raise UnresolvedMetadata("missing_geometry", "sliding layers require sliding_window")
    return [(kind, window if kind == LayerKind.SLIDING_ATTENTION else None) for kind in kinds]


@dataclass
class _Inventory:
    tensors: list[Tensor]
    total: int = 0
    active: int = 0

    def add(self, name: str, shape: list[int], role: str, *, tied_to: str | None = None,
            active: bool = True) -> None:
        if len(self.tensors) >= MAX_TENSORS:
            raise ValidationError("tensor count exceeds normalization limit")
        size = prod(shape)
        if size > MAX_PARAMETERS or self.total + (size if tied_to is None else 0) > MAX_PARAMETERS:
            raise ValidationError("parameter count overflow")
        self.tensors.append(Tensor(name=name, shape=shape, role=role, tied_to=tied_to))
        if tied_to is None:
            self.total += size
            if active:
                self.active += size

    def mlp(self, prefix: str, hidden: int, intermediate: int, role: str,
            *, active: bool = True, bias: bool = False) -> None:
        for projection, shape in (("gate_proj", [intermediate, hidden]),
                                  ("up_proj", [intermediate, hidden]),
                                  ("down_proj", [hidden, intermediate])):
            self.add(f"{prefix}.{projection}.weight", shape, role, active=active)
            if bias:
                self.add(f"{prefix}.{projection}.bias", [shape[0]], role, active=active)


def normalize_architecture(config: dict[str, object], *, model_id: str,
                           revision: str, metadata_digest: str) -> Model:
    family = architecture(config)
    count = integer(config, "num_hidden_layers", maximum=MAX_LAYERS)
    hidden = integer(config, "hidden_size")
    vocab = integer(config, "vocab_size")
    heads = integer(config, "num_attention_heads")
    kv_heads = integer(config, "num_key_value_heads")
    if kv_heads > heads or heads % kv_heads:
        raise ValidationError("num_key_value_heads: must divide num_attention_heads")
    if "head_dim" in config:
        head_dim = integer(config, "head_dim")
    else:
        if hidden % heads:
            raise UnresolvedMetadata("missing_geometry", "head_dim cannot be derived from hidden_size/heads")
        head_dim = hidden // heads
    context = integer(config, "max_position_embeddings")
    mtp_fields = [key for key in ("mtp_head_count", "num_nextn_predict_layers") if key in config]
    mtp_counts = [integer(config, key, minimum=0, maximum=MAX_LAYERS) for key in mtp_fields]
    if len(set(mtp_counts)) > 1:
        raise ValidationError("MTP head counts disagree")
    if any(mtp_counts):
        raise UnresolvedMetadata("unsupported_mtp_layout", "nonzero MTP heads need an explicit fork tensor rule")
    kinds = _layer_kinds(config, count)
    tied = _boolean(config, "tie_word_embeddings", False)
    mlp_bias = _boolean(config, "mlp_bias", False)
    attention_bias = _boolean(config, "attention_bias", family == "qwen2_moe")
    if family == "qwen2_moe" and (mlp_bias or not attention_bias):
        raise UnresolvedMetadata("unsupported_bias_layout", "Qwen2-MoE requires its Q/K/V-only bias layout")
    if family == "qwen3_moe" and (mlp_bias or attention_bias):
        raise UnresolvedMetadata("unsupported_bias_layout", "Qwen3-MoE requires bias-free projections")
    if family == "llama" and any(config.get(key, 0) for key in ("num_experts", "num_experts_per_tok")):
        raise UnresolvedMetadata("unsupported_architecture", "Llama rule is dense only")
    experts = active_experts = moe_width = shared_width = 0
    sparse_step = 1
    dense_layers: list[int] = []
    is_moe = family in ("qwen2_moe", "qwen3_moe")
    if is_moe:
        experts = integer(config, "num_experts", maximum=4096)
        active_experts = integer(config, "num_experts_per_tok", maximum=experts)
        moe_width = integer(config, "moe_intermediate_size")
        if family == "qwen2_moe" or "shared_expert_intermediate_size" in config:
            shared_width = integer(config, "shared_expert_intermediate_size", minimum=0)
        sparse_step = integer({"decoder_sparse_step": config.get("decoder_sparse_step", 1)},
                              "decoder_sparse_step", maximum=MAX_LAYERS)
        raw_dense = config.get("mlp_only_layers", [])
        if not isinstance(raw_dense, list) or any(type(i) is not int or not 0 <= i < count for i in raw_dense):
            raise ValidationError("mlp_only_layers: expected valid layer indices")
        if len(set(raw_dense)) != len(raw_dense):
            raise ValidationError("mlp_only_layers: duplicate layer indices")
        dense_layers = raw_dense
    sparse = [is_moe and i not in dense_layers and (i + 1) % sparse_step == 0
              for i in range(count)]
    dense_width = integer(config, "intermediate_size") if not all(sparse) else 0
    inventory = _Inventory([])
    inventory.add("model.embed_tokens.weight", [vocab, hidden], "embedding")
    layers: list[Layer] = []
    for i, (kind, window) in enumerate(kinds):
        layers.append(Layer(index=i, kind=kind, kv_heads=kv_heads, key_dimension=head_dim,
                            value_dimension=head_dim, sliding_window_tokens=window,
                            latent_dimension=None, recurrent_state_bytes=None,
                            expert_count=experts if sparse[i] else 0,
                            active_experts=active_experts if sparse[i] else 0))
        prefix = f"model.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            inventory.add(f"{prefix}.{norm}.weight", [hidden], "norm")
        for projection, shape in (("q_proj", [heads * head_dim, hidden]),
                                  ("k_proj", [kv_heads * head_dim, hidden]),
                                  ("v_proj", [kv_heads * head_dim, hidden]),
                                  ("o_proj", [hidden, heads * head_dim])):
            inventory.add(f"{prefix}.self_attn.{projection}.weight", shape, "attention")
            if attention_bias and (family == "llama" or projection != "o_proj"):
                inventory.add(f"{prefix}.self_attn.{projection}.bias", [shape[0]], "attention")
        if family == "qwen3_moe":
            for norm in ("q_norm", "k_norm"):
                inventory.add(f"{prefix}.self_attn.{norm}.weight", [head_dim], "norm")
        if sparse[i]:
            inventory.add(f"{prefix}.mlp.gate.weight", [experts, hidden], "router")
            for expert in range(experts):
                inventory.mlp(f"{prefix}.mlp.experts.{expert}", hidden, moe_width, "expert",
                              active=expert < active_experts)
            if shared_width:
                inventory.mlp(f"{prefix}.mlp.shared_expert", hidden, shared_width, "shared_expert")
                inventory.add(f"{prefix}.mlp.shared_expert_gate.weight", [1, hidden], "router")
        else:
            inventory.mlp(f"{prefix}.mlp", hidden, dense_width, "feed_forward", bias=mlp_bias)
    inventory.add("model.norm.weight", [hidden], "norm")
    inventory.add("lm_head.weight", [vocab, hidden], "output",
                  tied_to="model.embed_tokens.weight" if tied else None)
    return Model(schema_version=SCHEMA_VERSION, id=model_id, architecture=family,
                 revision=revision, metadata_digest=metadata_digest, tensors=inventory.tensors,
                 total_parameters=inventory.total, active_parameters=inventory.active,
                 layers=layers, context_limit_tokens=context, mtp_head_count=0)
