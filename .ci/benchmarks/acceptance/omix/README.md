# `omix` — OMIX (driver + compiler + onemkl + oneccl + pti) Acceptance Test Scope

Overall OMIX bundle acceptance scope formed as the exact deduplicated union of `driver` (`neo ∪ igc ∪ l0`), `compiler`, `onemkl`, `oneccl`, and `pti`.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 8 group(s), XPU-only | 165 files / ~36,412 cases | 202.4 min (3.37 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 45 inf + 37 trn = 164 tasks | 132.7 min (2.21 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 165 UT files + 164 E2E tasks | **335.1 min (5.59 h)** |

## How to Test

```bash
# Run full omix acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope omix \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope omix --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 16 | 851 | 10.2 min |
| `igc-codegen` | 80 | 1,758 | 72.4 min |
| `l0-runtime` | 5 | 180 | 2.2 min |
| `compiler-sycl-aot` | 5 | 72 | 12.6 min |
| `compiler-sycl-kernels` | 23 | 29,520 | 52.7 min |
| `onemkl-dft-lapack-spblas` | 5 | 3,117 | 17.4 min |
| `oneccl-xccl` | 20 | 788 | 31.7 min |
| `pti-profiling` | 11 | 126 | 3.2 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `neo-umd` | `pytorch` | `test/test_xpu.py` | full XPU file | 174 |
| `neo-umd` | `pytorch` | `test/test_xpu_expandable_segments.py` | full XPU file | 100 |
| `neo-umd` | `pytorch` | `test/test_multiprocessing.py` | `-k "TestMultiprocessingDeviceXPU or TestMultiprocessingAcceleratorXPU or ..."` | 7 |
| `neo-umd` | `pytorch` | `test/inductor/test_memory_planning.py` | full XPU file | 23 |
| `neo-umd` | `pytorch` | `test/inductor/test_move_constructors_to_gpu.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/xpu/test_tensor_creation_ops_xpu.py` | classes: `TestTensorCreationXPU`, `TestLikeTensorCreationXPU`, `TestAsArrayXPU` | 429 |
| `neo-umd` | `xpu_ops` | `test/xpu/test_utils_xpu.py` | classes: `TestDeviceUtilsXPU`, `TestDeviceLazyInitXPU`, `TestCheckpointDeviceTypeXPU` | 10 |
| `neo-umd` | `xpu_ops` | `test/xpu/dynamo/test_streams_xpu.py` | full XPU file | 25 |
| `neo-umd` | `xpu_ops` | `test/xpu/dynamo/test_deviceguard_xpu.py` | full XPU file | 3 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_pin_memory.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_record_stream.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_copy.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_copy_downcast_fp8.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_transpose_alignment.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_zero_xpu.py` | full XPU file | 10 |
| `neo-umd` | `xpu_ops` | `test/regressions/test_sleep.py` | full XPU file | 10 |
| `igc-codegen` | `pytorch` | `test/inductor/test_xpu_basic.py` | full XPU file | 5 |
| `igc-codegen` | `pytorch` | `test/inductor/test_cudacodecache.py` | full XPU file | 2 |
| `igc-codegen` | `pytorch` | `test/inductor/test_device_assert.py` | classes: `TestTorchDeviceAssertTriggerAcceleratorXPU` | 2 |
| `igc-codegen` | `pytorch` | `test/inductor/test_static_triton_launcher.py` | classes: `TestStaticTritonCompileResultXPU`, `TestFastLauncherXPU` | 20 |
| `igc-codegen` | `pytorch` | `test/inductor/test_async_compile.py` | full XPU file | 32 |
| `igc-codegen` | `pytorch` | `test/inductor/test_triton_kernels.py` | full XPU file | 440 |
| `igc-codegen` | `pytorch` | `test/inductor/test_native_matmul.py` | `-k "TestNativeMatmulChoices or shape0 or shape5 or TestTritonDotReduction"` | 21 |
| `igc-codegen` | `pytorch` | `test/inductor/test_torchinductor.py` | classes: `TritonCodeGenTests`, `SweepInputsGPUTest`, `PinMemoryTestsXPU` | 151 |
| `igc-codegen` | `pytorch` | `test/inductor/test_flex_decoding.py` | classes: `TestFlexDecodingXPU`; `-k "test_built_in_score_mods or test_GQA_score_mod0 or test_gqa_block_m_f..."` | 9 |
| `igc-codegen` | `pytorch` | `test/inductor/test_max_autotune.py` | classes: `TestPrologueFusion` | 58 |
| `igc-codegen` | `pytorch` | `test/inductor/test_kernel_benchmark.py` | full XPU file | 20 |
| `igc-codegen` | `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleGpu`; `-k "not float64 and not complex64 and not complex128"` | 398 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_adaptive_pool_alignment.py` | full XPU file | 3 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_assert_async.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_avg_pool2d_fwd.py` | full XPU file | 36 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_batch_norm.py` | full XPU file | 7 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_batch_norm_gather_stats.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_bcomplex32.py` | full XPU file | 9 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_bessel.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_binary.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_cat.py` | full XPU file | 14 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_clamp_promotion.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_compare.py` | full XPU file | 6 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_conv_transpose_complex32.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_conversion.py` | full XPU file | 9 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_deform_conv.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_div_mode.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_embedding_backward_large_segments.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_embedding_bag_large_index.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_fake_quantize_per_channel.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_fft_c2c_sycl_kernel.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_fft_out.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_fft_r2c_bf16.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_foreach_list.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_foreach_metadata.py` | full XPU file | 13 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_foreach_scalar.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_foreach_scalarlist.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_grid_sample.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_group_norm.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_im2col.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_index_add_fp64.py` | full XPU file | 4 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_index_and_index_put.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_int4pack.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_layer_norm.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_linalg.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_loops.py` | full XPU file | 5 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_max_pool2d_bwd.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_max_pool3d_fwd_int64.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_max_unpool_index_bounds.py` | full XPU file | 8 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_maximum_minimum_signed_zero.py` | full XPU file | 4 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_nextafter.py` | full XPU file | 3 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_nll_loss2d_backward_large_offset.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_nms.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_operation_on_device_1.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_override_warning.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_rand.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_reduce.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_replication_pad_channel_mismatch.py` | full XPU file | 3 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_resize.py` | full XPU file | 6 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_rms_norm.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_roi_align.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_roll.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_rrelu_with_noise.py` | full XPU file | 3 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_safe_softmax.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_scan.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_scan_dispatch.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_scatter_gather.py` | full XPU file | 7 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_softmax.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_sort.py` | full XPU file | 6 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_tensor_factory.py` | full XPU file | 4 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_torchvision_roi_ops.py` | full XPU file | 147 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_triangular_solve_sparse.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_tril.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_unary.py` | full XPU file | 12 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_unfold_backward.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_upsample_bilinear_bwd.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_upsample_nearest.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_weight_norm.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_where.py` | full XPU file | 1 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_xpu_ops_header.py` | full XPU file | 10 |
| `l0-runtime` | `pytorch` | `test/test_dlpack.py` | classes: `TestTorchDlPackDeviceXPU` | 115 |
| `l0-runtime` | `pytorch` | `test/test_gpu_trace.py` | classes: `TestGpuTraceDeviceXPU` | 11 |
| `l0-runtime` | `pytorch` | `test/inductor/test_user_streams.py` | classes: `TestUserStreamCompile`, `TestAOTIUserStreams` | 43 |
| `l0-runtime` | `xpu_ops` | `test/xpu/dynamo/test_cudagraphs_xpu.py` | full XPU file | 8 |
| `l0-runtime` | `xpu_ops` | `test/xpu/test_cuda_nvml_based_avail_xpu.py` | full XPU file | 3 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_aot_inductor_package.py` | classes: `TestAOTInductorPackage_xpu`, `TestAOTInductorPackageCpp_xpu` | 33 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorTestABICompatibleGpu` | 21 |
| `compiler-sycl-aot` | `pytorch` | `test/inductor/test_cpp_wrapper_custom_ops.py` | full XPU file | 14 |
| `compiler-sycl-aot` | `pytorch` | `test/test_cpp_extensions_jit.py` | classes: `TestCppExtensionJITXPU` | 3 |
| `compiler-sycl-aot` | `xpu_ops` | `test/xpu/test_cpp_extensions_aot_xpu.py` | full XPU file | 1 |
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
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_ops_xpu.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "((test_compare_cpu or test_out_ or test_noncontiguous_samples or test..."` | 4,097 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_binary_ufuncs_xpu.py` | `-k "not __refs_ and not float64 and not complex128 and not complex64 and ..."` | 6,877 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_optim_xpu.py` | full XPU file | 872 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_sort_and_select_xpu.py` | full XPU file | 109 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_autograd_xpu.py` | classes: `TestAutogradDeviceTypeXPU`, `TestAutogradStreamSynchronizationXPU` | 83 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_torch_xpu.py` | classes: `TestTorchDeviceTypeXPU`, `TestDevicePrecisionXPU`; `-k "not float64 and not complex64 and not complex128"` | 699 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/quantization/core/test_quantized_op_xpu.py` | full XPU file | 60 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/xpu/test_nestedtensor_xpu.py` | classes: `TestNestedTensorDeviceTypeXPU` | 224 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_addcmul_cpu_scalar.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_embedding_renorm_row_width.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_fused_obs_fake_quant_ch_axis_bounds.py` | full XPU file | 10 |
| `compiler-sycl-kernels` | `xpu_ops` | `test/repro/test_layer_norm_group_norm_align.py` | full XPU file | 10 |
| `onemkl-dft-lapack-spblas` | `pytorch` | `test/test_sparse_csr.py` | classes: `TestSparseCSRDeviceXPU`, `TestSparseCompressedDeviceXPU`; `-k "float32 or float16 or bfloat16"` | 1,268 |
| `onemkl-dft-lapack-spblas` | `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`; `-k "fft or linalg_lu or solve_triangular or householder or vdot or dot"` | 147 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/test_spectral_ops_xpu.py` | full XPU file | 311 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/test_sparse_csr_xpu.py` | classes: `TestSparseCSRDeviceXPU`, `TestSparseCompressedDeviceXPU`; `-k "float32 or float16 or bfloat16"` | 1,271 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/extended/test_ops_xpu.py` | `-k "fft or stft or istft or linalg_lu or solve_triangular or householder ..."` | 120 |
| `oneccl-xccl` | `pytorch` | `test/distributed/test_c10d_logger.py` | full XPU file | 2 |
| `oneccl-xccl` | `pytorch` | `test/distributed/test_c10d_functional_native.py` | full XPU file | 49 |
| `oneccl-xccl` | `pytorch` | `test/distributed/test_functional_api.py` | full XPU file | 35 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_comm.py` | full XPU file | 59 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_mixed_precision.py` | full XPU file | 28 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_frozen.py` | full XPU file | 5 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_comm.py` | full XPU file | 14 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_comm_hooks.py` | full XPU file | 28 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_exec_order.py` | full XPU file | 8 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_stage.py` | full XPU file | 33 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_schedule_multiproc.py` | full XPU file | 57 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_backward.py` | full XPU file | 13 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_microbatch.py` | full XPU file | 5 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/parallel/test_tp_examples.py` | full XPU file | 22 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/parallel/test_parallelize_api.py` | full XPU file | 31 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/test_math_ops.py` | full XPU file | 218 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/test_matrix_ops.py` | full XPU file | 44 |
| `oneccl-xccl` | `pytorch` | `test/distributed/optim/test_zero_redundancy_optimizer.py` | full XPU file | 40 |
| `oneccl-xccl` | `xpu_ops` | `test/xpu/distributed/test_c10d_ops_xccl.py` | full XPU file | 31 |
| `oneccl-xccl` | `xpu_ops` | `test/xpu/distributed/test_c10d_xccl.py` | full XPU file | 66 |
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_profiler.py` | full XPU file | 8 |
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_scope_profiler.py` | full XPU file | 1 |
| `pti-profiling` | `pytorch` | `test/profiler/test_execution_trace.py` | classes: `TestExecutionTraceXPU` | 9 |
| `pti-profiling` | `pytorch` | `test/profiler/test_memory_profiler.py` | classes: `TestMemoryProfilerTimelineXPU`, `TestMemoryProfilerE2E` | 10 |
| `pti-profiling` | `pytorch` | `test/profiler/test_profiler_tree.py` | classes: `TestProfilerTreeDeviceXPU` | 2 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_issue_reproducers.py` | full XPU file | 5 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_rn50_profiling.py` | full XPU file | 3 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_profiler_correctness.py` | full XPU file | 14 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_cpp_thread_xpu.py` | classes: `CppThreadTestXPU` | 3 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_profiler_use_cases.py` | full XPU file | 4 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_profiler_xpu.py` | full XPU file | 67 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 26 models | 21 models | 94 |
| `timm_models` | 9 models | 9 models | 36 |
| `huggingface` | 10 models | 7 models | 34 |
| **Total** | **45 models** | **37 models** | **164** |

### `torchbench` (26 inference, 21 training)

`Background_Matting` (inf+trn), `basic_gnn_edgecnn` (inf+trn), `BERT_pytorch` (inf+trn), `demucs` (inf+trn), `dlrm` (inf+trn), `doctr_det_predictor` (inf-only), `doctr_reco_predictor` (inf-only), `drq` (inf+trn), `functorch_dp_cifar10` (inf+trn), `LearningToPaint` (inf+trn), `llama` (inf-only), `maml_omniglot` (inf+trn), `microbench_unbacked_tolist_sum` (inf+trn), `moondream` (inf-only), `nanogpt` (inf+trn), `opacus_cifar10` (inf-only), `pyhpc_turbulent_kinetic_energy` (inf-only), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `sam` (inf-only), `soft_actor_critic` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn), `tts_angular` (inf+trn), `yolov3` (inf+trn), `mobilenet_v2_quantized_qat` (trn-only), `resnet50_quantized_qat` (trn-only)

### `timm_models` (9 inference, 9 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `dm_nfnet_f0` (inf+trn), `mobilenetv3_large_100` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `tf_efficientnet_b0` (inf+trn), `vit_base_patch14_dinov2.lvd142m` (inf+trn), `vit_base_patch16_siglip_256` (inf+trn)

### `huggingface` (10 inference, 7 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GoogleFnet` (inf+trn), `GPT2ForSequenceClassification` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn), `XLNetLMHeadModel` (inf+trn)
