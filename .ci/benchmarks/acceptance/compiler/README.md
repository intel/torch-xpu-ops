# `compiler` — oneAPI DPC++/SYCL Compiler Acceptance Test Scope

Validates the oneAPI DPC++/SYCL compiler (`icpx`), SYCL runtime (`libsycl`), and Unified Runtime (`libur`), covering AOTInductor packaging and custom ops, C++ JIT/AOT XPU extensions, XPU runtime/allocator (`test/test_xpu.py` + `test/test_xpu_expandable_segments.py`), and native SYCL ATen operator kernels (elementwise ufuncs, reductions, norms, softmax, indexing, sorting/scan, foreach, functorch vmap, quantization, optim, autograd).

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 42 files / ~29,809 cases | 89.7 min (1.50 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 33 inf + 27 trn = 120 tasks | 107.5 min (1.79 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 42 UT files + 120 E2E tasks | **197.2 min (3.29 h)** |

## How to Test

```bash
# Run full compiler acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope compiler \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope compiler --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_logs/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `compiler-sycl-aot` | 6 | 470 | 36.6 min |
| `compiler-sycl-kernels` | 36 | 29,339 | 53.1 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_aot_inductor_package.py` | classes: `TestAOTInductorPackage_xpu`, `TestAOTInductorPackageCpp_xpu` | 33 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleGpu`; `-k "not float64 and not complex64 and not complex128"` | 398 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorTestABICompatibleGpu` | 21 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_cpp_wrapper_custom_ops.py` | full XPU file | 14 |
| `compiler-sycl-aot` | `pytorch` | `test/test_cpp_extensions_jit.py` | classes: `TestCppExtensionJITXPU` | 3 |
| `compiler-sycl-aot` | `xpu_ops` | `test/xpu/test_cpp_extensions_aot_xpu.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_xpu.py` | full XPU file | 174 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_xpu_expandable_segments.py` | full XPU file | 100 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_masked.py` | classes: `TestMaskedXPU` | 142 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_view_ops.py` | classes: `TestViewOpsXPU`, `TestOldViewOpsDeviceTypeXPU` | 281 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_reductions.py` | classes: `TestReductionsDeviceXPU`; `-k "not float64 and not complex64 and not complex128"` | 3,503 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_indexing.py` | classes: `TestIndexingDeviceXPU`, `NumpyTestsDeviceXPU` | 244 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_foreach.py` | classes: `TestForeachDeviceXPU`, `TestForeachMMDeviceXPU`; `-k "float16 or bfloat16"` | 596 |
| `compiler-sycl-kernels` | `pytorch` | `test/functorch/test_ops.py` | classes: `TestOperatorsDeviceXPU`; `-k "grid_sampler"` | 12 |
| `compiler-sycl-kernels` | `pytorch` | `test/nn/test_embedding.py` | classes: `TestEmbeddingNNDeviceTypeXPU` | 118 |
| `compiler-sycl-kernels` | `pytorch` | `test/nn/test_pooling.py` | classes: `TestPoolingNNDeviceXPU`, `TestAvgPoolDeviceXPU` | 162 |
| `compiler-sycl-kernels` | `pytorch` | `test/distributions/test_distributions.py` | classes: `TestDistributionsDeviceXPU`; `-k "not float64"` | 148 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_scatter_gather_ops.py` | classes: `TestScatterGatherDeviceXPU` | 136 |
| `compiler-sycl-kernels` | `pytorch` | `test/test_unary_ufuncs.py` | `-k "xpu and not __refs_ and not float64 and not complex128 and not complex64"` | 11,117 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_ops_xpu.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "(test_compare_cpu or test_out_ or test_noncontiguous_samples or test_..."` | 3,538 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_binary_ufuncs_xpu.py` | `-k "not __refs_ and not float64 and not complex128 and not complex64 and ..."` | 6,877 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_optim_xpu.py` | full XPU file | 872 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_sort_and_select_xpu.py` | full XPU file | 109 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_autograd_xpu.py` | classes: `TestAutogradDeviceTypeXPU`, `TestAutogradStreamSynchronizationXPU` | 83 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_torch_xpu.py` | classes: `TestTorchDeviceTypeXPU`, `TestDevicePrecisionXPU`; `-k "not float64 and not complex64 and not complex128"` | 699 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/quantization/core/test_quantized_op_xpu.py` | full XPU file | 60 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_nestedtensor_xpu.py` | classes: `TestNestedTensorDeviceTypeXPU` | 224 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_layer_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_group_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_rms_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_softmax.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_safe_softmax.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_grid_sample.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_index_and_index_put.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_reduce.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_scan.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_foreach_metadata.py` | full XPU file | 13 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_nll_loss2d_backward_large_offset.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_addcmul_cpu_scalar.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_embedding_renorm_row_width.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_fused_obs_fake_quant_ch_axis_bounds.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_layer_norm_group_norm_align.py` | full XPU file | 10 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 16 models | 13 models | 58 |
| `timm_models` | 8 models | 8 models | 32 |
| `huggingface` | 9 models | 6 models | 30 |
| **Total** | **33 models** | **27 models** | **120** |

### `torchbench` (16 inference, 13 training)

`BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `doctr_det_predictor` (inf-only), `doctr_reco_predictor` (inf-only), `functorch_dp_cifar10` (inf+trn), `LearningToPaint` (inf+trn), `llama` (inf-only), `moondream` (inf-only), `nanogpt` (inf+trn), `opacus_cifar10` (inf-only), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn), `yolov3` (inf+trn), `mobilenet_v2_quantized_qat` (trn-only), `resnet50_quantized_qat` (trn-only)

### `timm_models` (8 inference, 8 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `dm_nfnet_f0` (inf+trn), `mobilenetv3_large_100` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `tf_efficientnet_b0` (inf+trn), `vit_base_patch16_siglip_256` (inf+trn)

### `huggingface` (9 inference, 6 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GPT2ForSequenceClassification` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn), `XLNetLMHeadModel` (inf+trn)
