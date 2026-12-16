# `triton-xpu` — Triton-XPU Acceptance Test Scope

Validates Intel XPU Backend for Triton codegen and TorchInductor lowering, including `@triton.jit` kernels/heuristics/wrappers, static Triton launcher, combo kernels, cooperative/persistent reductions, FP8 dot ops, `grouped_mm` autotuning, FlexAttention/FlexDecoding, compressed sparse Triton kernels, and OpInfo properties.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 32 files / ~5,093 cases | 195.7 min (3.26 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 47 inf + 36 trn = 166 tasks | 141.4 min (2.36 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 32 UT files + 166 E2E tasks | **337.1 min (5.62 h)** |

## How to Test

```bash
# Run full triton-xpu acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope triton-xpu \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope triton-xpu --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `triton-core` | 17 | 1,817 | 72.3 min |
| `triton-inductor` | 15 | 3,276 | 123.4 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `triton-core` | `pytorch` | `test/inductor/test_triton_heuristics.py` | full file | 208 |
| `triton-core` | `pytorch` | `test/inductor/test_triton_kernels.py` | full file | 440 |
| `triton-core` | `pytorch` | `test/inductor/test_triton_syntax.py` | full file | 1 |
| `triton-core` | `pytorch` | `test/inductor/test_triton_wrapper.py` | full file | 3 |
| `triton-core` | `pytorch` | `test/inductor/test_codegen_triton.py` | full file | 97 |
| `triton-core` | `pytorch` | `test/inductor/test_triton_helpers.py` | full file | 63 |
| `triton-core` | `pytorch` | `test/inductor/test_static_triton_launcher.py` | classes: `TestStaticTritonCompileResultXPU`, `TestFastLauncherXPU` | 20 |
| `triton-core` | `pytorch` | `test/inductor/test_kernel_benchmark.py` | full file | 20 |
| `triton-core` | `pytorch` | `test/inductor/test_native_matmul.py` | full file | 44 |
| `triton-core` | `pytorch` | `test/inductor/test_fp8.py` | `-k "TestFP8LoweringXPU or TestFP8TypesXPU or TestScaledMMNativeChoice"` | 283 |
| `triton-core` | `pytorch` | `test/test_linalg.py` | classes: `TestGroupedMMDeviceXPU` | 382 |
| `triton-core` | `pytorch` | `test/inductor/test_max_autotune.py` | classes: `TestMaxAutotune`, `TestPrologueFusion`; `-k "triton or prologue or broadcast or flex or dynamic"` | 141 |
| `triton-core` | `pytorch` | `test/inductor/test_benchmark_fusion.py` | classes: `BenchmarkFusionGpuTest`, `MultiTemplateFusionDecisionGpuTest`, `BenchmarkMultiTemplateFusionGpuTest` | 18 |
| `triton-core` | `pytorch` | `test/inductor/test_combo_kernels.py` | classes: `ComboKernelTests`, `ComboKernelDynamicShapesTests` | 41 |
| `triton-core` | `pytorch` | `test/inductor/test_cooperative_reductions.py` | classes: `CooperativeReductionTests`; `-k "float16"` | 10 |
| `triton-core` | `pytorch` | `test/inductor/test_coordinate_descent_tuner.py` | full file | 41 |
| `triton-core` | `pytorch` | `test/inductor/test_block_ptr_store_dtype.py` | full file | 5 |
| `triton-inductor` | `pytorch` | `test/inductor/test_flex_attention.py` | classes: `TestFlexAttentionXPU`; `-k "(test_builtin_score_mods or test_GQA) and float16 and not seqlen_lt a..."` | 16 |
| `triton-inductor` | `pytorch` | `test/inductor/test_flex_decoding.py` | classes: `TestFlexDecodingXPU`; `-k "(test_builtin_score_mods and float16) or test_padded_dense_causal or ..."` | 64 |
| `triton-inductor` | `pytorch` | `test/inductor/test_online_softmax.py` | full file | 39 |
| `triton-inductor` | `pytorch` | `test/inductor/test_nested_reduction.py` | `-k "float16 or bfloat16 or Persistent"` | 231 |
| `triton-inductor` | `pytorch` | `test/inductor/test_loop_ordering.py` | full file | 130 |
| `triton-inductor` | `pytorch` | `test/inductor/test_torchinductor_strided_blocks.py` | full file | 61 |
| `triton-inductor` | `pytorch` | `test/inductor/test_multi_kernel.py` | full file | 21 |
| `triton-inductor` | `pytorch` | `test/inductor/test_alignment.py` | full file | 21 |
| `triton-inductor` | `pytorch` | `test/inductor/test_torchinductor_opinfo_properties.py` | classes: `TestOpInfoPropertiesXPU`; `-k "float16"` | 756 |
| `triton-inductor` | `pytorch` | `test/inductor/test_torchinductor.py` | classes: `GPUTests`, `TritonCodeGenTests`; `-k "not conv2d_backward_parametrized and not float64 and not complex64 an..."`; deselects 2 tests | 1,390 |
| `triton-inductor` | `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`, `TestInductorNextafterXPU`; `-k "(float16 or nextafter) and not conv and not linalg and not masked_nor..."`; deselects 5 tests | 443 |
| `triton-inductor` | `pytorch` | `test/dynamo/test_fx_graph_runnable.py` | classes: `FxGraphRunnableTritonTestXPU` | 5 |
| `triton-inductor` | `xpu_ops` | `test/xpu/dynamo/test_regional_inductor_xpu.py` | full file | 32 |
| `triton-inductor` | `xpu_ops` | `test/xpu/dynamo/test_wrap_inductor_compiled_regions_xpu.py` | full file | 20 |
| `triton-inductor` | `xpu_ops` | `test/xpu/test_sparse_csr_xpu.py` | classes: `TestSparseCompressedTritonKernelsDeviceXPU`; `-k "float16"` | 47 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 26 models | 19 models | 90 |
| `timm_models` | 8 models | 8 models | 32 |
| `huggingface` | 13 models | 9 models | 44 |
| **Total** | **47 models** | **36 models** | **166** |

### `torchbench` (26 inference, 19 training)

`Background_Matting` (inf+trn), `basic_gnn_edgecnn` (inf+trn), `basic_gnn_gcn` (inf+trn), `BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `drq` (inf+trn), `functorch_dp_cifar10` (inf+trn), `functorch_maml_omniglot` (inf+trn), `LearningToPaint` (inf+trn), `lennard_jones` (inf+trn), `llama` (inf-only), `microbench_unbacked_tolist_sum` (inf+trn), `moondream` (inf-only), `nanogpt` (inf+trn), `opacus_cifar10` (inf-only), `pyhpc_equation_of_state` (inf-only), `pyhpc_isoneutral_mixing` (inf-only), `pyhpc_turbulent_kinetic_energy` (inf-only), `pytorch_unet` (inf+trn), `sam` (inf-only), `soft_actor_critic` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn), `vision_maskrcnn` (inf+trn), `yolov3` (inf+trn)

### `timm_models` (8 inference, 8 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `deit_base_distilled_patch16_224` (inf+trn), `dm_nfnet_f0` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `visformer_small` (inf+trn), `vit_base_patch16_siglip_256` (inf+trn)

### `huggingface` (13 inference, 9 training)

`AllenaiLongformerBase` (inf+trn), `DistillGPT2` (inf+trn), `ElectraForCausalLM` (inf+trn), `GoogleFnet` (inf+trn), `LayoutLMForMaskedLM` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `MT5ForConditionalGeneration` (inf+trn), `openai/whisper-tiny` (inf-only), `PegasusForCausalLM` (inf+trn), `Qwen/Qwen3.5-0.8B` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `XLNetLMHeadModel` (inf+trn), `YituTechConvBert` (inf+trn)
