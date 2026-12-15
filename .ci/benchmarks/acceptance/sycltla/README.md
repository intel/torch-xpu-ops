# `sycltla` — SYCLTLA Acceptance Test Scope

Validates CUTLASS/CuTe SYCL Xe FMHA FlashAttention forward/backward templates (head dims 32..256, causal/custom masks, GQA, variable-length sequences, dropout), XPU SDPA backend dispatch (`test/test_transformers.py -k xpu`), Dynamo/Inductor/AOTInductor compilation, and TorchInductor CUTLASS/SYCL-TLA backend & EVT suites (`test_cutlass_backend.py`, `test_cutlass_evt.py`).

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 12 files / ~50,380 cases | 15.8 min (0.26 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 32 inf + 23 trn = 110 tasks | 105.3 min (1.76 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 12 UT files + 110 E2E tasks | **121.1 min (2.02 h)** |

## How to Test

```bash
# Run full sycltla acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope sycltla \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope sycltla --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `sycltla-flash-attn` | 6 | 50,336 | 15.0 min |
| `sycltla-compile` | 6 | 44 | 0.8 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `sycltla-flash-attn` | `pytorch` | `test/test_transformers.py` | `-k "xpu"` | 45,538 |
| `sycltla-flash-attn` | `pytorch` | `test/xpu/test_transformers.py` | full XPU file | 12 |
| `sycltla-flash-attn` | `pytorch` | `test/nn/test_multihead_attention.py` | classes: `TestMultiheadAttentionNNDeviceTypeXPU` | 12 |
| `sycltla-flash-attn` | `pytorch` | `test/functorch/test_vmap.py` | classes: `TestVmapBatchedGradientDeviceXPU`; `-k "sdpa"` | 5 |
| `sycltla-flash-attn` | `xpu_ops` | `test/xpu/test_flash_varlen_xpu.py` | full XPU file | 10 |
| `sycltla-flash-attn` | `xpu_ops` | `test/xpu/test_transformers_xpu.py` | classes: `TestSDPACudaOnlyXPU`, `TestSDPAXPU`, `TestTransformersXPU`; `-k "flash or sdpa"` | 4,759 |
| `sycltla-compile` | `pytorch` | `test/dynamo/test_sdpa.py` | classes: `TestSDPA` | 7 |
| `sycltla-compile` | `pytorch` | `test/inductor/test_cutlass_backend.py` | full XPU file | 10 |
| `sycltla-compile` | `pytorch` | `test/inductor/test_cutlass_evt.py` | full XPU file | 10 |
| `sycltla-compile` | `pytorch` | `test/inductor/test_torchinductor.py` | classes: `GPUTests`; `-k "sdpa or flash or attention"` | 7 |
| `sycltla-compile` | `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleGpu`; `-k "sdpa or attention"` | 3 |
| `sycltla-compile` | `xpu_ops` | `test/xpu/dynamo/test_ctx_manager_xpu.py` | `-k "sdpa or flash"` | 7 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 9 models | 4 models | 26 |
| `timm_models` | 6 models | 6 models | 24 |
| `huggingface` | 17 models | 13 models | 60 |
| **Total** | **32 models** | **23 models** | **110** |

### `torchbench` (9 inference, 4 training)

`BERT_pytorch` (inf+trn), `cm3leon_generate` (inf-only), `doctr_reco_predictor` (inf-only), `llama` (inf-only), `moondream` (inf-only), `nanogpt` (inf+trn), `sam` (inf-only), `speech_transformer` (inf+trn), `torch_multimodal_clip` (inf+trn)

### `timm_models` (6 inference, 6 training)

`beit_base_patch16_224` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `visformer_small` (inf+trn), `vit_base_patch14_dinov2.lvd142m` (inf+trn), `vit_base_patch16_siglip_256` (inf+trn)

### `huggingface` (17 inference, 13 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GPT2ForSequenceClassification` (inf+trn), `M2M100ForConditionalGeneration` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `MobileBertForMaskedLM` (inf+trn), `MT5ForConditionalGeneration` (inf+trn), `openai/whisper-tiny` (inf-only), `PegasusForCausalLM` (inf+trn), `Qwen/Qwen3.5-0.8B` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn), `TrOCRForCausalLM` (inf+trn), `XGLMForCausalLM` (inf+trn), `XLNetLMHeadModel` (inf+trn), `YituTechConvBert` (inf+trn)
