# Published GGUF size validation

These five single-file references cover Llama dense and Qwen3-MoE layouts. The
coordinator supplied the first 16 MiB of each artifact and the hosting API's
full file sizes and SHA-256 values. Local validation ran on 2026-12-05. The
upstream retrieval date was unspecified. All sizes below are bytes.

| Fixture ID | Architecture and quantization | Pinned revision | Published artifact SHA-256 | Data offset | Stored tensor bytes | Published file bytes |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `dense-q4-k-m` | Llama dense, Q4_K_M | `bf5b95e96dac0462e2a09145ec66cae9a3f12067` | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` | 7840928 | 4912898304 | 4920739232 |
| `dense-q6-k` | Llama dense, Q6_K | `bf5b95e96dac0462e2a09145ec66cae9a3f12067` | `33981adf6bae52c503fb5c24f72539010632f7ed290a56c1315a8cd50adca587` | 7840928 | 6588170496 | 6596011424 |
| `dense-q8-0` | Llama dense, Q8_0 | `bf5b95e96dac0462e2a09145ec66cae9a3f12067` | `9da71c45c90a821809821244d4971e5e5dfad7eb091f0b8ff0546392393b6283` | 7840928 | 8532934912 | 8540775840 |
| `moe-q4-k-m` | Qwen3-MoE, Q4_K_M | `e4d4bafdfb96a411a163846265362aceb0b9c63a` | `0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5` | 5969408 | 18550716416 | 18556685824 |
| `moe-q8-0` | Qwen3-MoE, Q8_0 | `e4d4bafdfb96a411a163846265362aceb0b9c63a` | `4ad960d180b16f56024f5b704697e5dd5b0837167c2e515ef0569abfc599743c` | 5969408 | 32477962240 | 32483931648 |

## Method

`modellab golden extract` takes a local prefix, a neutral fixture ID, and the
published revision, SHA-256 and full size. The reader bounds metadata by the
available bytes and checks the tensor ranges against the declared full size.
Extraction stops at the end of the tensor directory. The JSON fixtures retain
the listed identity and size fields, alignment, and each tensor's name, shape
in GGUF order, GGML type ID and relative offset. The raw prefixes remain under
`results/private/`. The full-artifact hashes are publisher declarations.

The offline tests rebuild small metadata-only prefixes from the saved directories
and numeric architecture inputs for the normalizer. They exercise both
`normalize_gguf` and `account_weights`, verify the stored size of every tensor,
and reconcile the last tensor's end with the published file size. The tests
check alignment, overlap, inter-tensor padding and any aligned final padding.
All five references use 32-byte alignment with zero inter-tensor and final
padding. The data offset includes the GGUF metadata and its initial alignment
padding. The byte comparison is exact.

The directories use F32 (type 0), Q8_0 (8), Q4_K (12), and Q6_K (14). All four
layouts were already in the GGML table. Qwen3-MoE uses its explicitly declared
routed-expert feed-forward width when available, with the older general width
field serving as a fallback. Normalization checks the observed expert shapes
against the selected width.

The fixtures validate stored weight accounting. Runtime KV, workspace, and
device allocations require separate calibration.
