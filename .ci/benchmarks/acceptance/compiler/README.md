# `compiler` — oneAPI DPC++/SYCL Compiler Acceptance Test Scope

Validates the oneAPI DPC++/SYCL compiler (`icpx`), SYCL runtime (`libsycl`), and Unified Runtime (`libur`), covering AOTInductor packaging and custom ops, C++ JIT/AOT XPU extensions, XPU runtime/allocator/IPC (`test/test_xpu.py`, `test/test_xpu_expandable_segments.py`, `test/test_multiprocessing.py`), native SYCL ATen operator kernels, and all 74 XPU regression + 4 repro suites.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 107 files / ~30,382 cases | 99.7 min (1.66 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 33 inf + 27 trn = 120 tasks | 107.5 min (1.79 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 107 UT files + 120 E2E tasks | **207.2 min (3.45 h)** |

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

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `compiler-sycl-aot` | 6 | 470 | 36.6 min |
| `compiler-sycl-kernels` | 101 | 29,912 | 63.1 min |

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
| `compiler-sycl-kernels` | `pytorch` | `test/test_multiprocessing.py` | `-k "TestMultiprocessingDeviceXPU or TestMultiprocessingAcceleratorXPU or ..."` | 7 |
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
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_adaptive_pool_alignment.py` | full XPU file | 3 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_assert_async.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_avg_pool2d_fwd.py` | full XPU file | 36 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_batch_norm.py` | full XPU file | 7 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_batch_norm_gather_stats.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_bcomplex32.py` | full XPU file | 9 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_bessel.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_binary.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_cat.py` | full XPU file | 14 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_clamp_promotion.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_compare.py` | full XPU file | 6 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_conv_transpose_complex32.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_conversion.py` | full XPU file | 9 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_copy.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_copy_downcast_fp8.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_deform_conv.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_div_mode.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_embedding_backward_large_segments.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_embedding_bag_large_index.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_fake_quantize_per_channel.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_fft_c2c_sycl_kernel.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_fft_out.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_fft_r2c_bf16.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_foreach_list.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_foreach_metadata.py` | full XPU file | 13 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_foreach_scalar.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_foreach_scalarlist.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_grid_sample.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_group_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_im2col.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_index_add_fp64.py` | full XPU file | 4 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_index_and_index_put.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_int4pack.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_layer_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_linalg.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_loops.py` | full XPU file | 5 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_max_pool2d_bwd.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_max_pool3d_fwd_int64.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_max_unpool_index_bounds.py` | full XPU file | 8 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_maximum_minimum_signed_zero.py` | full XPU file | 4 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_nextafter.py` | full XPU file | 3 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_nll_loss2d_backward_large_offset.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_nms.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_operation_on_device_1.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_override_warning.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_pin_memory.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_rand.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_record_stream.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_reduce.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_replication_pad_channel_mismatch.py` | full XPU file | 3 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_resize.py` | full XPU file | 6 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_rms_norm.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_roi_align.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_roll.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_rrelu_with_noise.py` | full XPU file | 3 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_safe_softmax.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_scan.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_scan_dispatch.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_scatter_gather.py` | full XPU file | 7 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_sleep.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_softmax.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_sort.py` | full XPU file | 6 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_tensor_factory.py` | full XPU file | 4 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_torchvision_roi_ops.py` | full XPU file | 147 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_transpose_alignment.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_triangular_solve_sparse.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_tril.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_unary.py` | full XPU file | 12 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_unfold_backward.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_upsample_bilinear_bwd.py` | full XPU file | 2 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_upsample_nearest.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_weight_norm.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_where.py` | full XPU file | 1 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_xpu_ops_header.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/regressions/test_zero_xpu.py` | full XPU file | 10 |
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
