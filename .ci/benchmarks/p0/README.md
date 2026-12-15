# `p0` — PyTorch XPU p0 Priority Test Scope (containing all 12 component scopes)

- **Target Cadence & Budget:** < 2.0 h per category/job on 8x Intel Arc Pro B60 GPUs
- **Tier Partition:** `p0`, `p1`, and `p2` are pairwise disjoint across E2E `(suite, mode, dtype, model)` tasks (`full = p0 + p1 + p2`), and `p0/ut.yml` defines the fast-gate XPU UT tier.
- **100% Component Containment:** `p0` strictly contains 100% of the Unit Test cases and E2E models from all 12 component acceptance scopes (`onednn`, `sycltla`, `triton-xpu`, `neo`, `igc`, `l0`, `driver`, `compiler`, `onemkl`, `oneccl`, `pti`, `omix`).

## How to Test

```bash
# Run full p0 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p0 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 6 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p0 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p0 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p0 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `distributed` | `xpu_ops` | 2 | 97 | ~8.4 min (0.14 h) |
| `op_ut` | `xpu_ops` | 39 | 68,566 | ~22.8 min (0.38 h) |
| `basic` | `xpu_ops` | 83 | 733 | ~2.3 min (0.04 h) |
| `upstream_distributed` | `pytorch` | 58 | 1,634 | ~76.0 min (1.27 h) |
| `upstream_inductor` | `pytorch` | 52 | 8,112 | ~51.6 min (0.86 h) |
| `upstream_default` | `pytorch` | 132 | 101,323 | ~38.0 min (0.63 h) |
| **Total** | — | **366** | **180,465** | — |

### `distributed` (2 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/xpu/distributed/test_c10d_xccl.py` | full XPU file | 66 |
| `xpu_ops` | `test/xpu/distributed/test_c10d_ops_xccl.py` | full XPU file | 31 |

### `op_ut` (39 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/xpu/test_spectral_ops_xpu.py` | full XPU file | 311 |
| `xpu_ops` | `test/xpu/test_transformers_xpu.py` | classes: `TestAttnBiasXPU`, `TestSDPACudaOnlyXPU`, `TestSDPAFailureModesXPU` (+3); `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 45,402 |
| `xpu_ops` | `test/xpu/test_sparse_csr_xpu.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 3,469 |
| `xpu_ops` | `test/xpu/test_ops_xpu.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "((test_compare_cpu or test_out_ or test_noncontiguous_samples or test..."` | 4,764 |
| `xpu_ops` | `test/xpu/extended/test_ops_xpu.py` | `-k "(not float64 and not complex64 and not complex128) or ((mm or bmm or ..."` | 1,548 |
| `xpu_ops` | `test/xpu/test_nn_xpu.py` | classes: `TestConstantPadNd`, `TestNN`, `TestNNDeviceTypeXPU`; `-k "(not float64 and not complex64 and not complex128 and not __refs_) or..."` | 11 |
| `xpu_ops` | `test/xpu/dynamo/test_aot_autograd_cache_xpu.py` | full XPU file | 108 |
| `xpu_ops` | `test/xpu/test_binary_ufuncs_xpu.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 6,819 |
| `xpu_ops` | `test/xpu/test_optim_xpu.py` | full XPU file | 872 |
| `xpu_ops` | `test/xpu/test_utils_xpu.py` | full XPU file | 67 |
| `xpu_ops` | `test/xpu/dynamo/test_regional_inductor_xpu.py` | full XPU file | 32 |
| `xpu_ops` | `test/xpu/test_matmul_cuda_xpu.py` | full XPU file | 31 |
| `xpu_ops` | `test/xpu/test_torch_xpu.py` | full XPU file | 1,077 |
| `xpu_ops` | `test/xpu/quantization/core/test_quantized_op_xpu.py` | full XPU file | 60 |
| `xpu_ops` | `test/xpu/test_autograd_xpu.py` | full XPU file | 766 |
| `xpu_ops` | `test/xpu/dynamo/test_compiler_bisector_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/xpu/test_nestedtensor_xpu.py` | full XPU file | 809 |
| `xpu_ops` | `test/xpu/test_tensor_creation_ops_xpu.py` | classes: `TestAsArrayXPU`, `TestLikeTensorCreationXPU`, `TestRandomTensorCreationXPU` (+1) | 451 |
| `xpu_ops` | `test/xpu/dynamo/test_wrap_inductor_compiled_regions_xpu.py` | full XPU file | 20 |
| `xpu_ops` | `test/xpu/test_fx_experimental_xpu.py` | full XPU file | 594 |
| `xpu_ops` | `test/xpu/test_custom_ops_xpu.py` | full XPU file | 350 |
| `xpu_ops` | `test/xpu/dynamo/test_ctx_manager_xpu.py` | full XPU file | 7 |
| `xpu_ops` | `test/xpu/profiler/test_profiler_xpu.py` | full XPU file | 67 |
| `xpu_ops` | `test/xpu/dynamo/test_streams_xpu.py` | full XPU file | 25 |
| `xpu_ops` | `test/xpu/extended/test_linalg_int_mm_xpu.py` | full XPU file | 445 |
| `xpu_ops` | `test/xpu/profiler/test_cpp_thread_xpu.py` | full XPU file | 3 |
| `xpu_ops` | `test/xpu/quantization/core/test_workflow_module_xpu.py` | full XPU file | 41 |
| `xpu_ops` | `test/xpu/export/test_export_opinfo_xpu.py` | full XPU file | 8 |
| `xpu_ops` | `test/xpu/test_proxy_tensor_xpu.py` | full XPU file | 174 |
| `xpu_ops` | `test/xpu/quantization/core/test_workflow_ops_xpu.py` | full XPU file | 29 |
| `xpu_ops` | `test/xpu/test_sort_and_select_xpu.py` | full XPU file | 109 |
| `xpu_ops` | `test/xpu/profiler/test_profiler_use_cases.py` | full XPU file | 4 |
| `xpu_ops` | `test/xpu/dynamo/test_cudagraphs_xpu.py` | full XPU file | 8 |
| `xpu_ops` | `test/xpu/quantization/core/test_quantized_tensor_xpu.py` | full XPU file | 55 |
| `xpu_ops` | `test/xpu/test_cpp_extensions_aot_xpu.py` | full XPU file | 1 |
| `xpu_ops` | `test/xpu/test_numba_integration_xpu.py` | full XPU file | 3 |
| `xpu_ops` | `test/xpu/dynamo/test_deviceguard_xpu.py` | full XPU file | 3 |
| `xpu_ops` | `test/xpu/test_cuda_nvml_based_avail_xpu.py` | full XPU file | 3 |
| `xpu_ops` | `test/xpu/test_flash_varlen_xpu.py` | full XPU file | 10 |

### `basic` (83 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/profiling/test_rn50_profiling.py` | full XPU file | 3 |
| `xpu_ops` | `test/profiling/test_issue_reproducers.py` | full XPU file | 5 |
| `xpu_ops` | `test/profiling/test_profiler_correctness.py` | full XPU file | 14 |
| `xpu_ops` | `test/regressions/test_operation_on_device_1.py` | full XPU file | 1 |
| `xpu_ops` | `test/profiling/test_for_overlapping_kernels.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_adaptive_pool_alignment.py` | full XPU file | 3 |
| `xpu_ops` | `test/regressions/test_assert_async.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_avg_pool2d_fwd.py` | full XPU file | 36 |
| `xpu_ops` | `test/regressions/test_batch_norm.py` | full XPU file | 7 |
| `xpu_ops` | `test/regressions/test_bcomplex32.py` | full XPU file | 9 |
| `xpu_ops` | `test/regressions/test_bessel.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_binary.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_cat.py` | full XPU file | 14 |
| `xpu_ops` | `test/regressions/test_clamp_promotion.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_compare.py` | full XPU file | 6 |
| `xpu_ops` | `test/regressions/test_conv_transpose_complex32.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_conversion.py` | full XPU file | 9 |
| `xpu_ops` | `test/regressions/test_copy.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_copy_downcast_fp8.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_deform_conv.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_div_mode.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_embedding_backward_large_segments.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_embedding_bag_large_index.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_fake_quantize_per_channel.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_fft_c2c_sycl_kernel.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_fft_out.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_fft_r2c_bf16.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_foreach_list.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_foreach_metadata.py` | full XPU file | 13 |
| `xpu_ops` | `test/regressions/test_foreach_scalar.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_foreach_scalarlist.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_grid_sample.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_group_norm.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_index_add_fp64.py` | full XPU file | 4 |
| `xpu_ops` | `test/regressions/test_index_and_index_put.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_int4pack.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_layer_norm.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_linalg.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_loops.py` | full XPU file | 5 |
| `xpu_ops` | `test/regressions/test_max_pool2d_bwd.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_max_pool3d_fwd_int64.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_max_unpool_index_bounds.py` | full XPU file | 8 |
| `xpu_ops` | `test/regressions/test_maximum_minimum_signed_zero.py` | full XPU file | 4 |
| `xpu_ops` | `test/regressions/test_nextafter.py` | full XPU file | 3 |
| `xpu_ops` | `test/regressions/test_nll_loss2d_backward_large_offset.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_nms.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_pin_memory.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_rand.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_record_stream.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_reduce.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_replication_pad_channel_mismatch.py` | full XPU file | 3 |
| `xpu_ops` | `test/regressions/test_resize.py` | full XPU file | 6 |
| `xpu_ops` | `test/regressions/test_rms_norm.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_roi_align.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_rrelu_with_noise.py` | full XPU file | 3 |
| `xpu_ops` | `test/regressions/test_safe_softmax.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_scan.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_scatter_gather.py` | full XPU file | 7 |
| `xpu_ops` | `test/regressions/test_sleep.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_softmax.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_sort.py` | full XPU file | 6 |
| `xpu_ops` | `test/regressions/test_tensor_factory.py` | full XPU file | 4 |
| `xpu_ops` | `test/regressions/test_torchvision_roi_ops.py` | full XPU file | 147 |
| `xpu_ops` | `test/regressions/test_transpose_alignment.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_triangular_solve_sparse.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_tril.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_unary.py` | full XPU file | 12 |
| `xpu_ops` | `test/regressions/test_unfold_backward.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_upsample_bilinear_bwd.py` | full XPU file | 2 |
| `xpu_ops` | `test/regressions/test_upsample_nearest.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_weight_norm.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_where.py` | full XPU file | 1 |
| `xpu_ops` | `test/regressions/test_zero_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/repro/test_addcmul_cpu_scalar.py` | full XPU file | 10 |
| `xpu_ops` | `test/repro/test_embedding_renorm_row_width.py` | full XPU file | 10 |
| `xpu_ops` | `test/repro/test_fused_obs_fake_quant_ch_axis_bounds.py` | full XPU file | 10 |
| `xpu_ops` | `test/repro/test_layer_norm_group_norm_align.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_batch_norm_gather_stats.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_im2col.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_roll.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_scan_dispatch.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_override_warning.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_xpu_ops_header.py` | full XPU file | 10 |

### `upstream_distributed` (58 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/distributed/fsdp/test_fsdp_core.py` | full XPU file | 54 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_comm.py` | classes: `TestFSDPCommContext`, `TestFullyShardAllocFromPG`, `TestFullyShardCollectiveCopies` (+11) | 59 |
| `pytorch` | `test/distributed/optim/test_zero_redundancy_optimizer.py` | full XPU file | 40 |
| `pytorch` | `test/distributed/tensor/test_random_ops.py` | full XPU file | 45 |
| `pytorch` | `test/distributed/test_c10d_functional_native.py` | classes: `ACTCompileTest`, `CompileTest`, `CrossThreadWaitTest` (+4) | 49 |
| `pytorch` | `test/distributed/checkpoint/test_state_dict.py` | full XPU file | 27 |
| `pytorch` | `test/distributed/_composable/test_replicate_with_compiler.py` | full XPU file | 9 |
| `pytorch` | `test/distributed/tensor/test_redistribute.py` | full XPU file | 123 |
| `pytorch` | `test/distributed/tensor/test_dtensor.py` | full XPU file | 111 |
| `pytorch` | `test/distributed/tensor/parallel/test_tp_examples.py` | full XPU file | 22 |
| `pytorch` | `test/distributed/tensor/test_attention.py` | full XPU file | 24 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_compile.py` | full XPU file | 7 |
| `pytorch` | `test/distributed/test_functional_api.py` | classes: `TestAllGatherViewOptimization`, `TestCollectivesWithDistributedBackendXPU`, `TestDistributedBackendCollectivesWithWorldSize4XPU` (+9) | 35 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_frozen.py` | full XPU file | 5 |
| `pytorch` | `test/distributed/pipelining/test_schedule_multiproc.py` | full XPU file | 57 |
| `pytorch` | `test/distributed/tensor/test_math_ops.py` | classes: `DistMathOpsTest`, `DistMathOpsTestWithLocalTensor` | 218 |
| `pytorch` | `test/distributed/pipelining/test_microbatch.py` | classes: `MicrobatchTests`, `MicrobatchTestsDevicesXPU` | 5 |
| `pytorch` | `test/distributed/_tools/test_fsdp2_mem_tracker.py` | full XPU file | 3 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_checkpoint.py` | full XPU file | 17 |
| `pytorch` | `test/distributed/tensor/test_matrix_ops.py` | full XPU file | 44 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_mixed_precision.py` | full XPU file | 28 |
| `pytorch` | `test/distributed/pipelining/test_schedule.py` | full XPU file | 162 |
| `pytorch` | `test/distributed/pipelining/test_stage.py` | full XPU file | 33 |
| `pytorch` | `test/distributed/pipelining/test_dtensor_pp_integration.py` | full XPU file | 11 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_sharded_grad_scaler.py` | full XPU file | 26 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_unshard_params.py` | full XPU file | 15 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_clip_grad_norm_.py` | full XPU file | 1 |
| `pytorch` | `test/distributed/tensor/parallel/test_tp_style.py` | full XPU file | 22 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_comm.py` | full XPU file | 14 |
| `pytorch` | `test/distributed/tensor/test_pointwise_ops.py` | full XPU file | 73 |
| `pytorch` | `test/distributed/_tools/test_runtime_estimator.py` | full XPU file | 2 |
| `pytorch` | `test/distributed/tensor/parallel/test_parallelize_api.py` | full XPU file | 31 |
| `pytorch` | `test/distributed/fsdp/test_wrap.py` | full XPU file | 52 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_fine_tune.py` | full XPU file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_misc.py` | full XPU file | 26 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_state_dict.py` | full XPU file | 6 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_clip_grad_norm.py` | full XPU file | 4 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_comm_hooks.py` | full XPU file | 28 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_exec_order.py` | full XPU file | 8 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_flatten_params.py` | full XPU file | 14 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_uneven.py` | full XPU file | 1 |
| `pytorch` | `test/distributed/tensor/parallel/test_tp_random_state.py` | full XPU file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_multiple_wrapping.py` | full XPU file | 1 |
| `pytorch` | `test/distributed/test_c10d_logger.py` | full XPU file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_apply.py` | full XPU file | 3 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_multiple_forward.py` | classes: `TestMultiForwardXPU` | 1 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_input.py` | full XPU file | 4 |
| `pytorch` | `test/distributed/_tools/test_sac_estimator.py` | full XPU file | 2 |
| `pytorch` | `test/distributed/pipelining/test_dtensor_pp_unit_tests.py` | full XPU file | 19 |
| `pytorch` | `test/distributed/_tools/test_mem_tracker.py` | full XPU file | 3 |
| `pytorch` | `test/distributed/pipelining/test_backward.py` | classes: `StageBackwardTestsXPU` | 13 |
| `pytorch` | `test/distributed/_composable/test_checkpoint.py` | full XPU file | 6 |
| `pytorch` | `test/distributed/_tools/test_memory_tracker.py` | full XPU file | 3 |
| `pytorch` | `test/distributed/fsdp/test_utils.py` | full XPU file | 7 |
| `pytorch` | `test/distributed/pipelining/test_unflatten.py` | classes: `UnflattenPlaceholderOrderingTests`, `UnflattenTestsXPU` | 6 |
| `pytorch` | `test/distributed/pipelining/test_transformer.py` | classes: `TransformerTestsXPU` | 1 |
| `pytorch` | `test/distributed/tensor/parallel/test_micro_pipeline_tp.py` | full XPU file | 47 |
| `pytorch` | `test/distributed/_tools/test_fake_collectives.py` | full XPU file | 1 |

### `upstream_inductor` (52 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/inductor/test_torchinductor.py` | full XPU file | 1,710 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`, `TestInductorNextafterXPU`; `-k "(not float64 and not complex64 and not complex128 and not int64) or f..."` | 2,049 |
| `pytorch` | `test/test_ops.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "(test_compare_cpu or test_out_ or test_noncontiguous_samples or test_..."` | 10 |
| `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorCompileTimeTests`, `AOTInductorLoggingTest`, `AOTInductorTestABICompatibleGpu` (+6) | 420 |
| `pytorch` | `test/test_torch.py` | classes: `TestTorchDeviceTypeXPU`, `TestDevicePrecisionXPU`; `-k "not float64 and not complex64 and not complex128"` | 10 |
| `pytorch` | `test/test_modules.py` | classes: `TestModuleXPU`; `-k "not float64 and not complex64 and not complex128"` | 10 |
| `pytorch` | `test/inductor/test_native_matmul.py` | full XPU file | 44 |
| `pytorch` | `test/inductor/test_triton_kernels.py` | full XPU file | 440 |
| `pytorch` | `test/inductor/test_mkldnn_pattern_matcher.py` | classes: `TestPatternMatcherGenericXPU`, `TestDynamicPatternMatcherGenericXPU` | 18 |
| `pytorch` | `test/inductor/test_aot_inductor_package.py` | classes: `TestAOTInductorPackage_xpu`, `TestAOTInductorPackageCpp_xpu` | 33 |
| `pytorch` | `test/test_ops_gradients.py` | classes: `TestBwdGradientsXPU`; `-k "not complex128 and not complex64 and not gradgrad"` | 660 |
| `pytorch` | `test/inductor/test_flex_decoding.py` | classes: `TestFlexDecodingXPU`; `-k "test_built_in_score_mods or test_GQA_score_mod0 or test_gqa_block_m_f..."` | 9 |
| `pytorch` | `test/inductor/test_fp8.py` | `-k "TestFP8LoweringXPU or TestFP8TypesXPU or TestScaledMMNativeChoice"` | 283 |
| `pytorch` | `test/inductor/test_triton_heuristics.py` | full XPU file | 208 |
| `pytorch` | `test/inductor/test_triton_syntax.py` | full XPU file | 1 |
| `pytorch` | `test/inductor/test_flex_attention.py` | classes: `TestFlexAttentionXPU`; `-k "(test_built_in_score_mods or test_GQA_score_mod0 or test_causal_mask ..."` | 26 |
| `pytorch` | `test/inductor/test_triton_wrapper.py` | full XPU file | 3 |
| `pytorch` | `test/inductor/test_codegen_triton.py` | full XPU file | 97 |
| `pytorch` | `test/inductor/test_xpu_basic.py` | full XPU file | 5 |
| `pytorch` | `test/inductor/test_static_triton_launcher.py` | classes: `TestStaticTritonCompileResultXPU`, `TestFastLauncherXPU` | 20 |
| `pytorch` | `test/inductor/test_triton_helpers.py` | full XPU file | 63 |
| `pytorch` | `test/inductor/test_alignment.py` | full XPU file | 21 |
| `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorTestABICompatibleGpu` | 21 |
| `pytorch` | `test/inductor/test_async_compile.py` | full XPU file | 32 |
| `pytorch` | `test/inductor/test_benchmark_fusion.py` | classes: `BenchmarkFusionGpuTest`, `MultiTemplateFusionDecisionGpuTest`, `BenchmarkMultiTemplateFusionGpuTest` | 18 |
| `pytorch` | `test/inductor/test_binary_folding.py` | classes: `FreezingGpuTests` | 3 |
| `pytorch` | `test/inductor/test_block_ptr_store_dtype.py` | full XPU file | 5 |
| `pytorch` | `test/inductor/test_combo_kernels.py` | classes: `ComboKernelTests`, `ComboKernelDynamicShapesTests` | 41 |
| `pytorch` | `test/inductor/test_cooperative_reductions.py` | classes: `CooperativeReductionTests`; `-k "float16"` | 10 |
| `pytorch` | `test/inductor/test_coordinate_descent_tuner.py` | full XPU file | 41 |
| `pytorch` | `test/inductor/test_cpp_wrapper_custom_ops.py` | full XPU file | 14 |
| `pytorch` | `test/inductor/test_cudacodecache.py` | full XPU file | 2 |
| `pytorch` | `test/inductor/test_cutlass_backend.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_cutlass_evt.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_decompose_mem_bound_mm.py` | classes: `TestDecomposeMemMM`, `TestDecomposeAddmmScalarsXPU` | 41 |
| `pytorch` | `test/inductor/test_device_assert.py` | classes: `TestTorchDeviceAssertTriggerAcceleratorXPU` | 2 |
| `pytorch` | `test/inductor/test_efficient_conv_bn_eval.py` | classes: `EfficientConvBNEvalGpuTests` | 6 |
| `pytorch` | `test/inductor/test_group_batch_fusion.py` | full XPU file | 100 |
| `pytorch` | `test/inductor/test_inductor_freezing.py` | classes: `FreezingGpuTests` | 25 |
| `pytorch` | `test/inductor/test_kernel_benchmark.py` | full XPU file | 20 |
| `pytorch` | `test/inductor/test_loop_ordering.py` | full XPU file | 130 |
| `pytorch` | `test/inductor/test_max_autotune.py` | classes: `TestMaxAutotune`, `TestPrologueFusion` | 182 |
| `pytorch` | `test/inductor/test_memory_planning.py` | full XPU file | 23 |
| `pytorch` | `test/inductor/test_move_constructors_to_gpu.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_multi_kernel.py` | full XPU file | 21 |
| `pytorch` | `test/inductor/test_nested_reduction.py` | `-k "float16 or bfloat16 or Persistent"` | 231 |
| `pytorch` | `test/inductor/test_online_softmax.py` | full XPU file | 39 |
| `pytorch` | `test/inductor/test_pad_mm.py` | classes: `PadMMTest` | 20 |
| `pytorch` | `test/inductor/test_select_algorithm.py` | full XPU file | 55 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo_properties.py` | classes: `TestOpInfoPropertiesXPU`; `-k "float16"` | 756 |
| `pytorch` | `test/inductor/test_torchinductor_strided_blocks.py` | full XPU file | 61 |
| `pytorch` | `test/inductor/test_user_streams.py` | classes: `TestUserStreamCompile`, `TestAOTIUserStreams` | 43 |

### `upstream_default` (132 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/test_unary_ufuncs.py` | `-k "xpu and (not float64 and not complex64 and not complex128 and not __r..."` | 11,117 |
| `pytorch` | `test/test_fx.py` | `-k "xpu"` | 8 |
| `pytorch` | `test/dynamo/test_dynamic_shapes.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 2,785 |
| `pytorch` | `test/functorch/test_control_flow.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 1,518 |
| `pytorch` | `test/test_sparse_csr.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 3,482 |
| `pytorch` | `test/test_foreach.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 2,805 |
| `pytorch` | `test/test_ops_fwd_gradients.py` | `-k "not complex128 and not complex64 and not gradgrad"` | 1,143 |
| `pytorch` | `test/test_transformers.py` | `-k "xpu or onednn"` | 45,538 |
| `pytorch` | `test/dynamo/test_fx_graph_runnable.py` | full XPU file | 27 |
| `pytorch` | `test/functorch/test_vmap.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 1,857 |
| `pytorch` | `test/test_quantization.py` | classes: `TestAOMigrationNNIntrinsic`, `TestAOMigrationNNQuantized`, `TestAOMigrationQuantization` (+54) | 913 |
| `pytorch` | `test/test_cpp_extensions_jit.py` | full XPU file | 40 |
| `pytorch` | `test/test_nn.py` | full XPU file | 1,059 |
| `pytorch` | `test/dynamo/test_aot_compile.py` | full XPU file | 353 |
| `pytorch` | `test/dynamo/test_misc.py` | full XPU file | 1,052 |
| `pytorch` | `test/test_binary_ufuncs.py` | `-k "not float64 and not complex64 and not complex128 and not __refs_"` | 6,846 |
| `pytorch` | `test/test_ops_gradients.py` | `-k "not complex128 and not complex64 and not gradgrad"` | 660 |
| `pytorch` | `test/test_opaque_obj_v2.py` | full XPU file | 97 |
| `pytorch` | `test/test_functional_autograd_benchmark.py` | full XPU file | 1 |
| `pytorch` | `test/dynamo/test_compiler_bisector.py` | full XPU file | 11 |
| `pytorch` | `test/distributions/test_distributions.py` | full XPU file | 228 |
| `pytorch` | `test/dynamo/test_dynamo_ops.py` | full XPU file | 1,426 |
| `pytorch` | `test/quantization/core/test_quantized_op.py` | classes: `TestComparatorOps`, `TestDynamicQuantizedOps`, `TestPadding` (+6) | 162 |
| `pytorch` | `test/nn/test_convolution.py` | full XPU file | 159 |
| `pytorch` | `test/dynamo/test_package.py` | full XPU file | 77 |
| `pytorch` | `test/test_mkldnn.py` | full XPU file | 136 |
| `pytorch` | `test/test_linalg.py` | classes: `TestGroupedMMXPU` | 381 |
| `pytorch` | `test/test_dynamic_shapes.py` | full XPU file | 380 |
| `pytorch` | `test/dynamo/test_unspec.py` | full XPU file | 93 |
| `pytorch` | `test/test_reductions.py` | classes: `TestReductionsDeviceXPU`; `-k "not float64 and not complex64 and not complex128"` | 3,503 |
| `pytorch` | `test/dynamo/test_utils.py` | full XPU file | 37 |
| `pytorch` | `test/test_scatter_gather_ops.py` | full XPU file | 133 |
| `pytorch` | `test/dynamo/test_guard_serialization.py` | full XPU file | 264 |
| `pytorch` | `test/higher_order_ops/test_invoke_subgraph.py` | full XPU file | 167 |
| `pytorch` | `test/functorch/test_aotdispatch.py` | full XPU file | 765 |
| `pytorch` | `test/dynamo/test_repros.py` | full XPU file | 458 |
| `pytorch` | `test/test_multiprocessing.py` | full XPU file | 23 |
| `pytorch` | `test/test_serialization.py` | full XPU file | 221 |
| `pytorch` | `test/dynamo/test_after_aot.py` | full XPU file | 44 |
| `pytorch` | `test/profiler/test_profiler.py` | full XPU file | 143 |
| `pytorch` | `test/nn/test_pooling.py` | classes: `TestAvgPool`, `TestAvgPoolDeviceXPU`, `TestPoolingNN` (+1) | 186 |
| `pytorch` | `test/nn/test_multihead_attention.py` | full XPU file | 19 |
| `pytorch` | `test/xpu/test_gemm.py` | full XPU file | 830 |
| `pytorch` | `test/test_maskedtensor.py` | full XPU file | 955 |
| `pytorch` | `test/test_scaled_matmul_cuda.py` | full XPU file | 724 |
| `pytorch` | `test/profiler/test_kineto.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_export.py` | full XPU file | 533 |
| `pytorch` | `test/dynamo/test_functions.py` | full XPU file | 834 |
| `pytorch` | `test/export/test_draft_export.py` | full XPU file | 26 |
| `pytorch` | `test/functorch/test_eager_transforms.py` | full XPU file | 379 |
| `pytorch` | `test/test_expanded_weights.py` | full XPU file | 148 |
| `pytorch` | `test/profiler/test_cpp_thread.py` | full XPU file | 10 |
| `pytorch` | `test/test_tensorboard.py` | full XPU file | 48 |
| `pytorch` | `test/dynamo/test_higher_order_ops.py` | full XPU file | 236 |
| `pytorch` | `test/test_indexing.py` | classes: `NumpyTestsDeviceXPU`, `TestIndexing`, `TestIndexingDeviceXPU` | 243 |
| `pytorch` | `test/dynamo/test_export.py` | full XPU file | 186 |
| `pytorch` | `test/test_utils.py` | full XPU file | 80 |
| `pytorch` | `test/test_xpu.py` | full XPU file | 174 |
| `pytorch` | `test/higher_order_ops/test_with_effects.py` | full XPU file | 25 |
| `pytorch` | `test/test_fake_tensor.py` | full XPU file | 1,103 |
| `pytorch` | `test/functorch/test_compile_to_python.py` | full XPU file | 53 |
| `pytorch` | `test/nn/test_embedding.py` | classes: `TestEmbeddingNN`, `TestEmbeddingNNDeviceTypeXPU` | 140 |
| `pytorch` | `test/profiler/test_execution_trace.py` | full XPU file | 26 |
| `pytorch` | `test/test_masked.py` | full XPU file | 188 |
| `pytorch` | `test/functorch/test_ac.py` | full XPU file | 8 |
| `pytorch` | `test/export/test_passes.py` | full XPU file | 36 |
| `pytorch` | `test/export/test_torchbind.py` | full XPU file | 89 |
| `pytorch` | `test/test_out_dtype_op.py` | full XPU file | 12 |
| `pytorch` | `test/lazy/test_ts_opinfo.py` | full XPU file | 284 |
| `pytorch` | `test/export/test_serialize.py` | full XPU file | 138 |
| `pytorch` | `test/dynamo/test_hooks.py` | full XPU file | 48 |
| `pytorch` | `test/dynamo/test_modules.py` | full XPU file | 212 |
| `pytorch` | `test/test_compile_benchmark_util.py` | full XPU file | 10 |
| `pytorch` | `test/test_content_store.py` | full XPU file | 4 |
| `pytorch` | `test/export/test_export_opinfo.py` | full XPU file | 8 |
| `pytorch` | `test/export/test_hop.py` | full XPU file | 35 |
| `pytorch` | `test/torch_np/test_basic.py` | full XPU file | 452 |
| `pytorch` | `test/profiler/test_trace_validator.py` | full XPU file | 15 |
| `pytorch` | `test/test_sympy_utils.py` | full XPU file | 251 |
| `pytorch` | `test/export/test_experimental.py` | full XPU file | 49 |
| `pytorch` | `test/functorch/test_aot_joint_with_descriptors.py` | full XPU file | 21 |
| `pytorch` | `test/test_view_ops.py` | full XPU file | 329 |
| `pytorch` | `test/dynamo/test_fx_annotate.py` | full XPU file | 20 |
| `pytorch` | `test/export/test_converter.py` | full XPU file | 45 |
| `pytorch` | `test/functorch/test_memory_efficient_fusion.py` | full XPU file | 29 |
| `pytorch` | `test/test_ao_sparsity.py` | classes: `TestActivationSparsifier`, `TestBaseDataScheduler`, `TestBaseDataSparsifier` (+16) | 81 |
| `pytorch` | `test/test_flop_counter.py` | full XPU file | 45 |
| `pytorch` | `test/test_legacy_vmap.py` | full XPU file | 124 |
| `pytorch` | `test/test_segment_reductions.py` | full XPU file | 10 |
| `pytorch` | `test/test_type_promotion.py` | full XPU file | 3 |
| `pytorch` | `test/test_bmm_outer_product.py` | full XPU file | 13 |
| `pytorch` | `test/nn/test_init.py` | full XPU file | 52 |
| `pytorch` | `test/test_native_mha.py` | full XPU file | 54 |
| `pytorch` | `test/test_python_dispatch.py` | full XPU file | 149 |
| `pytorch` | `test/distributions/test_constraints.py` | full XPU file | 66 |
| `pytorch` | `test/quantization/core/experimental/test_floatx.py` | full XPU file | 61 |
| `pytorch` | `test/nn/test_dropout.py` | full XPU file | 10 |
| `pytorch` | `test/test_dlpack.py` | full XPU file | 143 |
| `pytorch` | `test/test_prims.py` | full XPU file | 44 |
| `pytorch` | `test/autograd/test_functional.py` | full XPU file | 124 |
| `pytorch` | `test/nn/test_parametrization.py` | full XPU file | 56 |
| `pytorch` | `test/test_autocast.py` | classes: `TestAutocastDeviceXPU`, `TestTorchAutocast`, `TestTorchAutocastDeviceXPU` | 12 |
| `pytorch` | `test/test_gpu_trace.py` | full XPU file | 11 |
| `pytorch` | `test/test_numpy_interop.py` | full XPU file | 23 |
| `pytorch` | `test/dynamo/test_minifier.py` | full XPU file | 19 |
| `pytorch` | `test/dynamo/test_python_dispatcher.py` | full XPU file | 11 |
| `pytorch` | `test/complex_tensor/test_complex_tensor.py` | full XPU file | 3 |
| `pytorch` | `test/nn/test_lazy_modules.py` | full XPU file | 57 |
| `pytorch` | `test/nn/test_packed_sequence.py` | full XPU file | 14 |
| `pytorch` | `test/profiler/test_memory_profiler.py` | full XPU file | 34 |
| `pytorch` | `test/test_complex.py` | full XPU file | 10 |
| `pytorch` | `test/test_testing.py` | full XPU file | 277 |
| `pytorch` | `test/profiler/test_torch_tidy.py` | full XPU file | 22 |
| `pytorch` | `test/quantization/core/experimental/test_bits.py` | full XPU file | 4 |
| `pytorch` | `test/profiler/test_profiler_tree.py` | full XPU file | 4 |
| `pytorch` | `test/lazy/test_reuse_ir.py` | full XPU file | 4 |
| `pytorch` | `test/test_comparison_utils.py` | full XPU file | 7 |
| `pytorch` | `test/dynamo/test_deviceguard.py` | full XPU file | 3 |
| `pytorch` | `test/functorch/dim/test_split.py` | full XPU file | 23 |
| `pytorch` | `test/profiler/test_xpu_profiler.py` | full XPU file | 8 |
| `pytorch` | `test/profiler/test_xpu_scope_profiler.py` | full XPU file | 1 |
| `pytorch` | `test/test_tensor_iterator.py` | full XPU file | 33 |
| `pytorch` | `test/test_triton_utils.py` | full XPU file | 6 |
| `pytorch` | `test/test_varlen_attention.py` | full XPU file | 4 |
| `pytorch` | `test/xpu/test_conv.py` | full XPU file | 75 |
| `pytorch` | `test/xpu/test_fusion.py` | full XPU file | 4 |
| `pytorch` | `test/xpu/test_lstm.py` | full XPU file | 21 |
| `pytorch` | `test/xpu/test_transformers.py` | full XPU file | 12 |
| `pytorch` | `test/test_shape_ops.py` | full XPU file | 104 |
| `pytorch` | `test/functorch/test_ops.py` | classes: `TestOperatorsDeviceXPU`; `-k "(not float64 and not complex64 and not complex128 and not __refs_) or..."` | 12 |
| `pytorch` | `test/dynamo/test_sdpa.py` | classes: `TestSDPA` | 7 |
| `pytorch` | `test/test_xpu_expandable_segments.py` | full XPU file | 100 |

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `training` | `amp_fp16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |
| `group2` | `inference` | `bfloat16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 57 | 44 |
| `timm_models` | 18 | 18 |
| `huggingface` | 31 | 26 |

#### `torchbench` (57 inference, 44 training)

- **Inference:** `alexnet`, `Background_Matting`, `basic_gnn_edgecnn`, `basic_gnn_gcn`, `basic_gnn_gin`, `basic_gnn_sage`, `BERT_pytorch`, `cm3leon_generate`, `dcgan`, `demucs`, `densenet121`, `detectron2_fcos_r_50_fpn`, `detectron2_maskrcnn_r_50_c4`, `dlrm`, `doctr_det_predictor`, `doctr_reco_predictor`, `drq`, `fastNLP_Bert`, `functorch_dp_cifar10`, `functorch_maml_omniglot`, `LearningToPaint`, `lennard_jones`, `llama`, `llama_v2_7b_16h`, `maml`, `maml_omniglot`, `microbench_unbacked_tolist_sum`, `mnasnet1_0`, `mobilenet_v2`, `mobilenet_v3_large`, `moondream`, `nanogpt`, `nvidia_deeprecommender`, `opacus_cifar10`, `phlippe_densenet`, `phlippe_resnet`, `pyhpc_equation_of_state`, `pyhpc_isoneutral_mixing`, `pyhpc_turbulent_kinetic_energy`, `pytorch_stargan`, `pytorch_unet`, `resnet152`, `resnet18`, `resnet50`, `resnext50_32x4d`, `sam`, `sam_fast`, `shufflenet_v2_x1_0`, `soft_actor_critic`, `speech_transformer`, `squeezenet1_1`, `Super_SloMo`, `torch_multimodal_clip`, `tts_angular`, `vgg16`, `vision_maskrcnn`, `yolov3`
- **Training:** `alexnet`, `Background_Matting`, `basic_gnn_edgecnn`, `basic_gnn_gcn`, `basic_gnn_gin`, `basic_gnn_sage`, `BERT_pytorch`, `dcgan`, `demucs`, `densenet121`, `dlrm`, `drq`, `fastNLP_Bert`, `functorch_dp_cifar10`, `functorch_maml_omniglot`, `LearningToPaint`, `lennard_jones`, `maml_omniglot`, `microbench_unbacked_tolist_sum`, `mnasnet1_0`, `mobilenet_v2`, `mobilenet_v2_quantized_qat`, `mobilenet_v3_large`, `nanogpt`, `nvidia_deeprecommender`, `phlippe_densenet`, `phlippe_resnet`, `pytorch_stargan`, `pytorch_unet`, `resnet152`, `resnet18`, `resnet50`, `resnet50_quantized_qat`, `resnext50_32x4d`, `shufflenet_v2_x1_0`, `soft_actor_critic`, `speech_transformer`, `squeezenet1_1`, `Super_SloMo`, `torch_multimodal_clip`, `tts_angular`, `vgg16`, `vision_maskrcnn`, `yolov3`

#### `timm_models` (18 inference, 18 training)

- **Inference:** `adv_inception_v3`, `beit_base_patch16_224`, `convnextv2_nano.fcmae_ft_in22k_in1k`, `deit_base_distilled_patch16_224`, `deit_tiny_patch16_224.fb_in1k`, `dm_nfnet_f0`, `ghostnet_100`, `inception_v3`, `mobilenetv2_100`, `mobilenetv3_large_100`, `mobilevit_s`, `nfnet_l0`, `repvgg_a2`, `swin_base_patch4_window7_224`, `tf_efficientnet_b0`, `visformer_small`, `vit_base_patch14_dinov2.lvd142m`, `vit_base_patch16_siglip_256`
- **Training:** `adv_inception_v3`, `beit_base_patch16_224`, `convnextv2_nano.fcmae_ft_in22k_in1k`, `deit_base_distilled_patch16_224`, `deit_tiny_patch16_224.fb_in1k`, `dm_nfnet_f0`, `ghostnet_100`, `inception_v3`, `mobilenetv2_100`, `mobilenetv3_large_100`, `mobilevit_s`, `nfnet_l0`, `repvgg_a2`, `swin_base_patch4_window7_224`, `tf_efficientnet_b0`, `visformer_small`, `vit_base_patch14_dinov2.lvd142m`, `vit_base_patch16_siglip_256`

#### `huggingface` (31 inference, 26 training)

- **Inference:** `AlbertForMaskedLM`, `AllenaiLongformerBase`, `BartForCausalLM`, `BertForMaskedLM`, `BlenderbotForCausalLM`, `DistilBertForMaskedLM`, `DistillGPT2`, `ElectraForCausalLM`, `google/gemma-2-2b`, `GoogleFnet`, `GPT2ForSequenceClassification`, `LayoutLMForMaskedLM`, `M2M100ForConditionalGeneration`, `MBartForCausalLM`, `MegatronBertForCausalLM`, `meta-llama/Llama-3.2-1B`, `MobileBertForMaskedLM`, `MT5ForConditionalGeneration`, `openai/whisper-tiny`, `OPTForCausalLM`, `PegasusForCausalLM`, `PLBartForCausalLM`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B`, `RobertaForCausalLM`, `T5ForConditionalGeneration`, `T5Small`, `TrOCRForCausalLM`, `XGLMForCausalLM`, `XLNetLMHeadModel`, `YituTechConvBert`
- **Training:** `AlbertForMaskedLM`, `AllenaiLongformerBase`, `BartForCausalLM`, `BertForMaskedLM`, `BlenderbotForCausalLM`, `DistilBertForMaskedLM`, `DistillGPT2`, `ElectraForCausalLM`, `GoogleFnet`, `GPT2ForSequenceClassification`, `LayoutLMForMaskedLM`, `M2M100ForConditionalGeneration`, `MBartForCausalLM`, `MegatronBertForCausalLM`, `MobileBertForMaskedLM`, `MT5ForConditionalGeneration`, `OPTForCausalLM`, `PegasusForCausalLM`, `PLBartForCausalLM`, `RobertaForCausalLM`, `T5ForConditionalGeneration`, `T5Small`, `TrOCRForCausalLM`, `XGLMForCausalLM`, `XLNetLMHeadModel`, `YituTechConvBert`
