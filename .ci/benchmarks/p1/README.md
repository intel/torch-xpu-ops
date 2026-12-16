# `p1` — PyTorch XPU p1 Nightly Priority Test Scope

- **Target Cadence & Budget:** < 12.0 h per category/job on 8x Intel Arc Pro B60 GPUs
- **Disjoint Partition Invariant:** `p0` and `p1` are pairwise disjoint across UT cases, and `p0`, `p1`, and `p2` are pairwise disjoint across E2E `(suite, mode, dtype, model)` tasks.

## How to Test

```bash
# Run full p1 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p1 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 5 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p1 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p1 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p1 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p1 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `op_ut` | `xpu_ops` | 10 | 73,976 | ~48.1 min (0.80 h) |
| `basic` | `xpu_ops` | 1 | 1 | ~0.0 min (0.00 h) |
| `upstream_distributed` | `pytorch` | 111 | 2,512 | ~114.8 min (1.91 h) |
| `upstream_inductor` | `pytorch` | 105 | 13,765 | ~71.7 min (1.20 h) |
| `upstream_default` | `pytorch` | 66 | 32,735 | ~19.4 min (0.32 h) |
| **Total** | — | **293** | **122,989** | — |

### `op_ut` (10 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/xpu/test_ops_xpu.py` | `-k "(TestFakeTensorXPU or TestForwardADWithScalarsXPU or TestMathBitsXPU)..."`; excludes 7 patterns; deselects 10 tests | 25,701 |
| `xpu_ops` | `test/xpu/test_meta_xpu.py` | excludes 4 patterns | 25,279 |
| `xpu_ops` | `test/xpu/test_decomp_xpu.py` | excludes 7 patterns | 8,540 |
| `xpu_ops` | `test/xpu/test_sparse_xpu.py` | classes: `TestSparseAnyXPU`, `TestSparseMaskedReductionsXPU`, `TestSparseOneOffXPU` (+2); excludes 11 patterns | 270 |
| `xpu_ops` | `test/xpu/test_schema_check_xpu.py` | full file | 6,057 |
| `xpu_ops` | `test/xpu/test_binary_ufuncs_xpu.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 6,055 |
| `xpu_ops` | `test/xpu/test_sparse_csr_xpu.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 1,159 |
| `xpu_ops` | `test/xpu/extended/test_ops_xpu.py` | `-k "not ((not float64 and not complex64 and not complex128) or (fft or st..."`; excludes 32 patterns | 866 |
| `xpu_ops` | `test/xpu/test_nn_xpu.py` | classes: `TestConstantPadNd`, `TestNN`, `TestNNDeviceTypeXPU`; `-k "not ((not float64 and not complex64 and not complex128 and not __refs..."` | 46 |
| `xpu_ops` | `test/xpu/test_transformers_xpu.py` | classes: `TestAttnBiasXPU`, `TestSDPACudaOnlyXPU`, `TestSDPAFailureModesXPU` (+3); `-k "float64 or complex64 or complex128 or __refs_"` | 3 |

### `basic` (1 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/profiling/test_llama_profiling.py` | full file | 1 |

### `upstream_distributed` (111 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_training.py` | full file | 67 |
| `pytorch` | `test/distributed/test_aten_comm_compute_reordering.py` | full file | 44 |
| `pytorch` | `test/distributed/tensor/test_view_ops.py` | full file | 47 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_use_orig_params.py` | full file | 25 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_e2e_save_and_load.py` | classes: `TestCheckpointOrderingAndOverwrite`, `TestE2ESaveAndLoad`, `TestInitStateDict` | 18 |
| `pytorch` | `test/distributed/tensor/test_optimizers.py` | full file | 28 |
| `pytorch` | `test/distributed/_composable/test_replicate_training.py` | full file | 17 |
| `pytorch` | `test/distributed/test_pg_wrapper.py` | full file | 20 |
| `pytorch` | `test/distributed/test_c10d_object_collectives.py` | full file | 15 |
| `pytorch` | `test/distributed/test_c10d_common.py` | full file | 186 |
| `pytorch` | `test/distributed/test_compute_comm_reordering.py` | full file | 9 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_dtensor.py` | full file | 10 |
| `pytorch` | `test/distributed/tensor/test_tensor_ops.py` | full file | 147 |
| `pytorch` | `test/distributed/test_c10d_spawn_nccl.py` | full file | 10 |
| `pytorch` | `test/distributed/tensor/test_utils.py` | full file | 66 |
| `pytorch` | `test/distributed/_composable/test_composability/test_2d_composability.py` | full file | 16 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_mixed_precision.py` | full file | 66 |
| `pytorch` | `test/distributed/algorithms/test_join.py` | full file | 9 |
| `pytorch` | `test/distributed/checkpoint/test_checkpoint.py` | full file | 8 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_memory.py` | full file | 4 |
| `pytorch` | `test/distributed/tensor/test_convolution_ops.py` | full file | 15 |
| `pytorch` | `test/distributed/test_composability.py` | full file | 21 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/ops/test_binary_cmp.py` | full file | 4 |
| `pytorch` | `test/distributed/checkpoint/test_dtensor_resharding.py` | full file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_hf_safetensor_e2e.py` | full file | 24 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/ops/test_tensor_ops.py` | full file | 5 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_extensions.py` | full file | 23 |
| `pytorch` | `test/distributed/tensor/debug/test_comm_mode_features.py` | full file | 3 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_autograd.py` | full file | 5 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_optim_state.py` | full file | 58 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/ops/test_init.py` | full file | 3 |
| `pytorch` | `test/distributed/tensor/test_dynamic.py` | full file | 2 |
| `pytorch` | `test/distributed/tensor/experimental/test_register_sharding.py` | full file | 4 |
| `pytorch` | `test/distributed/test_collective_utils.py` | full file | 8 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_init.py` | full file | 46 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_state_dict.py` | full file | 132 |
| `pytorch` | `test/distributed/tensor/test_op_strategy.py` | full file | 56 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_hybrid_shard.py` | full file | 2 |
| `pytorch` | `test/distributed/checkpoint/test_file_system_checkpoint.py` | full file | 9 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_grad_acc.py` | full file | 6 |
| `pytorch` | `test/distributed/checkpoint/test_state_dict_stager.py` | full file | 20 |
| `pytorch` | `test/distributed/test_c10d_pypg.py` | full file | 95 |
| `pytorch` | `test/distributed/_composable/test_replicate_mixed_precision.py` | full file | 10 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/ops/test_embedding_bag.py` | full file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_memory.py` | full file | 2 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_overlap.py` | full file | 2 |
| `pytorch` | `test/distributed/_composable/test_replicate.py` | full file | 2 |
| `pytorch` | `test/distributed/tensor/test_dtensor_logging.py` | full file | 2 |
| `pytorch` | `test/distributed/tensor/test_dtensor_ops.py` | full file | 10 |
| `pytorch` | `test/distributed/tensor/test_single_dim_strategy.py` | full file | 37 |
| `pytorch` | `test/distributed/tensor/test_strategy_validation.py` | full file | 78 |
| `pytorch` | `test/distributed/test_decomp_comms.py` | full file | 9 |
| `pytorch` | `test/distributed/test_nan_check.py` | full file | 21 |
| `pytorch` | `test/distributed/checkpoint/test_consolidate_hf_safetensors.py` | full file | 8 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_overlap.py` | full file | 1 |
| `pytorch` | `test/distributed/checkpoint/test_fsspec.py` | full file | 34 |
| `pytorch` | `test/distributed/test_store.py` | full file | 203 |
| `pytorch` | `test/distributed/checkpoint/fsdp/test_fsdp_dsd.py` | full file | 6 |
| `pytorch` | `test/distributed/tensor/test_embedding_ops.py` | full file | 10 |
| `pytorch` | `test/distributed/tensor/test_api.py` | full file | 19 |
| `pytorch` | `test/distributed/_shard/test_sharder.py` | full file | 2 |
| `pytorch` | `test/distributed/checkpoint/test_format_utils.py` | full file | 3 |
| `pytorch` | `test/distributed/tensor/test_init.py` | full file | 17 |
| `pytorch` | `test/distributed/checkpoint/test_hsdp_checkpoint.py` | full file | 4 |
| `pytorch` | `test/distributed/checkpoint/test_save_load_api.py` | full file | 2 |
| `pytorch` | `test/distributed/fsdp/test_shard_utils.py` | full file | 2 |
| `pytorch` | `test/distributed/test_functional_differentials.py` | full file | 244 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_grad_scaler.py` | full file | 1 |
| `pytorch` | `test/distributed/algorithms/ddp_comm_hooks/test_ddp_hooks.py` | full file | 6 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_backward_prefetch.py` | full file | 1 |
| `pytorch` | `test/distributed/fsdp/test_hsdp_dtensor_state_dict.py` | full file | 8 |
| `pytorch` | `test/distributed/checkpoint/test_fsdp_optim_state.py` | full file | 3 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_dtensor_state_dict.py` | full file | 15 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_freezing_weights.py` | full file | 32 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_ignored_modules.py` | full file | 8 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_pure_fp16.py` | full file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_tp_integration.py` | full file | 3 |
| `pytorch` | `test/distributed/checkpoint/test_fsdp_model_state.py` | full file | 2 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_meta.py` | full file | 8 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/ops/test_embedding.py` | full file | 2 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_fine_tuning.py` | full file | 1 |
| `pytorch` | `test/distributed/checkpoint/test_file_system_checkpoint_cpu.py` | full file | 18 |
| `pytorch` | `test/distributed/checkpoint/test_fsdp_tp_checkpoint_conversion.py` | full file | 1 |
| `pytorch` | `test/distributed/checkpoint/test_tp_checkpoint.py` | full file | 2 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_ignore_params.py` | full file | 1 |
| `pytorch` | `test/distributed/_shard/sharded_optim/test_sharded_optim.py` | full file | 2 |
| `pytorch` | `test/distributed/algorithms/quantization/test_quantization.py` | full file | 2 |
| `pytorch` | `test/distributed/checkpoint/test_utils.py` | full file | 18 |
| `pytorch` | `test/distributed/tensor/experimental/test_local_map.py` | full file | 6 |
| `pytorch` | `test/distributed/tensor/test_placement_types.py` | full file | 17 |
| `pytorch` | `test/distributed/checkpoint/test_pg_transport.py` | classes: `PgTransportGPU`, `TestCastTensor`, `TestPGTransportEdgeCases` (+3) | 18 |
| `pytorch` | `test/distributed/tensor/test_decompositions.py` | full file | 8 |
| `pytorch` | `test/distributed/tensor/test_dtensor_export.py` | full file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_dtensor_checkpoint.py` | full file | 1 |
| `pytorch` | `test/distributed/checkpoint/test_state_dict_utils.py` | full file | 8 |
| `pytorch` | `test/distributed/tensor/test_dtensor_dispatch_overhead.py` | full file | 1 |
| `pytorch` | `test/distributed/test_debug.py` | full file | 40 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_traversal.py` | full file | 1 |
| `pytorch` | `test/distributed/tensor/test_dtensor_testbase.py` | full file | 4 |
| `pytorch` | `test/distributed/tensor/test_common_rules.py` | full file | 10 |
| `pytorch` | `test/distributed/fsdp/test_checkpoint_wrapper.py` | full file | 8 |
| `pytorch` | `test/distributed/test_data_parallel.py` | full file | 4 |
| `pytorch` | `test/distributed/test_local_tensor.py` | full file | 63 |
| `pytorch` | `test/distributed/tensor/debug/test_comm_mode.py` | full file | 7 |
| `pytorch` | `test/distributed/tensor/debug/test_debug_mode.py` | full file | 39 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_state.py` | full file | 5 |
| `pytorch` | `test/distributed/test_backends.py` | classes: `TestMiscCollectiveUtilsXPU` | 2 |
| `pytorch` | `test/distributed/checkpoint/test_quantized_hf_storage.py` | full file | 2 |
| `pytorch` | `test/distributed/flight_recorder/test_fr_analysis.py` | full file | 23 |
| `pytorch` | `test/distributed/optim/test_apply_optimizer_in_backward.py` | full file | 5 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_logging.py` | full file | 1 |

### `upstream_inductor` (105 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/test_ops.py` | `-k "(TestFakeTensorXPU or TestMathBitsXPU or TestForwardADWithScalarsXPU ..."` | 40 |
| `pytorch` | `test/inductor/test_torchinductor_dynamic_shapes.py` | full file | 1,484 |
| `pytorch` | `test/inductor/test_torchinductor_codegen_dynamic_shapes.py` | full file | 1,269 |
| `pytorch` | `test/test_modules.py` | classes: `TestModuleXPU`; `-k "float64 or complex64 or complex128"` | 8 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`, `TestInductorNextafterXPU`; `-k "not ((not float64 and not complex64 and not complex128 and not int64)..."`; deselects `TestInductorOpInfoXPU::test_comprehensive_nn_functional_max_pool3d_xpu_float64` | 1,030 |
| `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestDualWrapper`; deselects `AOTInductorTestDualWrapper::test_update_user_managed_buffer_xpu` | 391 |
| `pytorch` | `test/test_ops_gradients.py` | classes: `TestBwdGradientsXPU`; `-k "complex128 or complex64 or gradgrad"` | 1,415 |
| `pytorch` | `test/inductor/test_control_flow.py` | full file | 813 |
| `pytorch` | `test/inductor/test_max_autotune.py` | classes: `TestEpilogueFusionStaticAnalysis`, `TestMaxAutotunePrecompile`, `TestMaxAutotuneRemoteCache` (+5) | 42 |
| `pytorch` | `test/inductor/test_compile_subprocess.py` | full file | 1,218 |
| `pytorch` | `test/inductor/test_deterministic.py` | full file | 40 |
| `pytorch` | `test/inductor/test_flex_decoding.py` | classes: `TestFlexDecodingXPU`; `-k "not ((test_builtin_score_mods and float16) or test_padded_dense_causa..."` | 451 |
| `pytorch` | `test/inductor/test_compiled_optimizers.py` | full file | 749 |
| `pytorch` | `test/inductor/test_analysis.py` | full file | 37 |
| `pytorch` | `test/inductor/test_op_dtype_prop.py` | full file | 672 |
| `pytorch` | `test/inductor/test_nested_reduction.py` | `-k "not (float16 or bfloat16 or Persistent)"` | 179 |
| `pytorch` | `test/inductor/test_codecache.py` | full file | 318 |
| `pytorch` | `test/inductor/test_minifier.py` | full file | 14 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo_properties.py` | classes: `TestOpInfoPropertiesXPU`; `-k "not (float16)"` | 321 |
| `pytorch` | `test/test_torch.py` | classes: `TestTorchDeviceTypeXPU`, `TestDevicePrecisionXPU`; `-k "float64 or complex64 or complex128"` | 264 |
| `pytorch` | `test/inductor/test_pattern_matcher.py` | full file | 171 |
| `pytorch` | `test/inductor/test_minifier_isolate.py` | classes: `MinifierIsolateTestsAcceleratorXPU` | 1 |
| `pytorch` | `test/inductor/test_mmdecomp.py` | full file | 116 |
| `pytorch` | `test/inductor/test_padding.py` | full file | 50 |
| `pytorch` | `test/inductor/test_perf.py` | full file | 72 |
| `pytorch` | `test/inductor/test_inplacing_pass.py` | full file | 144 |
| `pytorch` | `test/inductor/test_pad_mm.py` | classes: `PadMMDeviceAgnosticTest` | 21 |
| `pytorch` | `test/inductor/test_provenance_tracing.py` | classes: `TestProvenanceTracingArtifact`, `TestProvenanceTracingKernelContextGpu`, `TestProvenanceTracingModuleFqn` (+3) | 34 |
| `pytorch` | `test/inductor/test_compile_worker.py` | full file | 55 |
| `pytorch` | `test/inductor/test_fxir_backend.py` | full file | 127 |
| `pytorch` | `test/inductor/test_auto_chunker.py` | full file | 14 |
| `pytorch` | `test/inductor/test_fp8.py` | `-k "not (TestFP8LoweringXPU or TestFP8TypesXPU or TestScaledMMNativeChoice)"` | 59 |
| `pytorch` | `test/inductor/test_extension_backend.py` | full file | 13 |
| `pytorch` | `test/inductor/test_external_callables.py` | full file | 3 |
| `pytorch` | `test/inductor/test_split_cat_fx_passes.py` | full file | 11 |
| `pytorch` | `test/inductor/test_triton_extension_backend.py` | full file | 4 |
| `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorLoggingTest` | 1 |
| `pytorch` | `test/inductor/test_compile_to_python.py` | full file | 18 |
| `pytorch` | `test/inductor/test_auto_functionalize.py` | full file | 59 |
| `pytorch` | `test/inductor/test_custom_op_out_lowering.py` | full file | 14 |
| `pytorch` | `test/inductor/test_torchbind.py` | full file | 16 |
| `pytorch` | `test/inductor/test_backward_symint_guards.py` | full file | 1 |
| `pytorch` | `test/inductor/test_reorder_for_locality_in_training.py` | full file | 4 |
| `pytorch` | `test/inductor/test_inplace_padding.py` | full file | 10 |
| `pytorch` | `test/inductor/test_split_cat_fx_aten_passes.py` | full file | 8 |
| `pytorch` | `test/inductor/test_device_assert.py` | classes: `TestTorchDeviceAssertTriggerGeneric` | 10 |
| `pytorch` | `test/inductor/test_aoti_torchbind_constants.py` | full file | 3 |
| `pytorch` | `test/inductor/test_embedding.py` | full file | 3 |
| `pytorch` | `test/inductor/test_memory.py` | full file | 15 |
| `pytorch` | `test/inductor/test_profiler.py` | full file | 9 |
| `pytorch` | `test/inductor/test_quantization.py` | full file | 3 |
| `pytorch` | `test/inductor/test_snode_runtime.py` | full file | 25 |
| `pytorch` | `test/inductor/test_custom_post_grad_passes.py` | full file | 9 |
| `pytorch` | `test/inductor/test_torchinductor_codegen_config_overrides.py` | full file | 6 |
| `pytorch` | `test/inductor/test_config.py` | full file | 39 |
| `pytorch` | `test/inductor/test_kernel_optimization.py` | full file | 1 |
| `pytorch` | `test/inductor/test_subgraph_choice.py` | full file | 3 |
| `pytorch` | `test/inductor/test_debug_trace.py` | full file | 4 |
| `pytorch` | `test/inductor/test_pad_as_cat.py` | full file | 6 |
| `pytorch` | `test/inductor/test_gpu_select_algorithm.py` | full file | 58 |
| `pytorch` | `test/inductor/test_needs_exact_strides.py` | full file | 5 |
| `pytorch` | `test/inductor/test_aoti_cache_dir.py` | full file | 1 |
| `pytorch` | `test/inductor/test_custom_partitioner_fn.py` | full file | 1 |
| `pytorch` | `test/inductor/test_metrics.py` | full file | 6 |
| `pytorch` | `test/inductor/test_smoke.py` | full file | 3 |
| `pytorch` | `test/inductor/test_best_config.py` | full file | 1 |
| `pytorch` | `test/inductor/test_cooperative_reductions.py` | classes: `CooperativeReductionTests`; `-k "not (float16)"` | 35 |
| `pytorch` | `test/inductor/test_cache.py` | full file | 728 |
| `pytorch` | `test/inductor/test_caching.py` | full file | 213 |
| `pytorch` | `test/inductor/test_distributed_patterns.py` | full file | 20 |
| `pytorch` | `test/inductor/test_selective_lowering.py` | full file | 2 |
| `pytorch` | `test/inductor/test_fuzzer.py` | full file | 10 |
| `pytorch` | `test/inductor/test_symm_mem_registry.py` | full file | 19 |
| `pytorch` | `test/inductor/test_benchmarking.py` | full file | 40 |
| `pytorch` | `test/inductor/test_interval_mask_packing.py` | full file | 18 |
| `pytorch` | `test/inductor/test_aoti_cross_compile_windows.py` | full file | 11 |
| `pytorch` | `test/inductor/test_exc_lowering_stack_trace.py` | full file | 2 |
| `pytorch` | `test/inductor/test_max_autotune_blackwell.py` | full file | 29 |
| `pytorch` | `test/inductor/test_ordered_set.py` | full file | 386 |
| `pytorch` | `test/inductor/test_simd_range_trees.py` | full file | 28 |
| `pytorch` | `test/inductor/test_block_analysis.py` | full file | 10 |
| `pytorch` | `test/inductor/test_flex_aux_vectorization.py` | full file | 24 |
| `pytorch` | `test/inductor/test_flex_flash.py` | full file | 7 |
| `pytorch` | `test/inductor/test_fusion_regions.py` | full file | 7 |
| `pytorch` | `test/inductor/test_fx_fusion.py` | full file | 6 |
| `pytorch` | `test/inductor/test_minifier_utils.py` | full file | 6 |
| `pytorch` | `test/inductor/test_pad_mm_utils.py` | full file | 1 |
| `pytorch` | `test/inductor/test_template_heuristics_registry.py` | full file | 9 |
| `pytorch` | `test/inductor/test_template_registration.py` | full file | 6 |
| `pytorch` | `test/inductor/test_wrapper_codegen.py` | full file | 43 |
| `pytorch` | `test/inductor/test_debug_graph_dump.py` | full file | 7 |
| `pytorch` | `test/inductor/test_dependencies.py` | full file | 11 |
| `pytorch` | `test/inductor/test_inductor_utils.py` | full file | 10 |
| `pytorch` | `test/inductor/test_low_contention_collectives.py` | full file | 1 |
| `pytorch` | `test/inductor/test_op_completeness.py` | full file | 4 |
| `pytorch` | `test/inductor/test_augmented_graph_helper.py` | full file | 20 |
| `pytorch` | `test/inductor/test_cache_dir_utils.py` | full file | 3 |
| `pytorch` | `test/inductor/test_comm_analysis.py` | full file | 4 |
| `pytorch` | `test/inductor/test_compiled_fx_graph_serialization.py` | full file | 3 |
| `pytorch` | `test/inductor/test_cpp_wrapper_hipify.py` | full file | 3 |
| `pytorch` | `test/inductor/test_decompose_shard_dim_alltoall.py` | full file | 5 |
| `pytorch` | `test/inductor/test_mem_estimation.py` | full file | 4 |
| `pytorch` | `test/inductor/test_optimize_indexing.py` | full file | 18 |
| `pytorch` | `test/inductor/test_remote_cache.py` | full file | 8 |
| `pytorch` | `test/inductor/test_segmented_tree.py` | full file | 12 |

### `upstream_default` (66 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/test_unary_ufuncs.py` | `-k "xpu and (float64 or complex64 or complex128 or __refs_)"`; deselects 24 tests | 14,106 |
| `pytorch` | `test/test_ops_gradients.py` | `-k "complex128 or complex64 or gradgrad"` | 1,415 |
| `pytorch` | `test/test_ops_fwd_gradients.py` | `-k "complex128 or complex64 or gradgrad"` | 698 |
| `pytorch` | `test/test_foreach.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 990 |
| `pytorch` | `test/test_binary_ufuncs.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 6,061 |
| `pytorch` | `test/export/test_export_training_ir_to_run_decomp.py` | full file | 993 |
| `pytorch` | `test/dynamo/test_regional_inductor.py` | full file | 48 |
| `pytorch` | `test/export/test_retraceability.py` | full file | 991 |
| `pytorch` | `test/dynamo/test_callback.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_structured_trace.py` | full file | 28 |
| `pytorch` | `test/test_linalg.py` | classes: `TestLinalg` | 4 |
| `pytorch` | `test/test_reductions.py` | classes: `TestReductionsDeviceXPU`; `-k "float64 or complex64 or complex128"` | 1,134 |
| `pytorch` | `test/export/test_serdes.py` | full file | 987 |
| `pytorch` | `test/custom_operator/test_inplace_tag.py` | full file | 21 |
| `pytorch` | `test/dynamo/test_modes.py` | full file | 58 |
| `pytorch` | `test/test_sparse_csr.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 1,157 |
| `pytorch` | `test/export/test_export_strict.py` | full file | 498 |
| `pytorch` | `test/export/test_strict_export_v2.py` | full file | 471 |
| `pytorch` | `test/dynamo/test_activation_offloading.py` | full file | 22 |
| `pytorch` | `test/export/test_cpp_serdes.py` | full file | 487 |
| `pytorch` | `test/dynamo/test_autograd_function.py` | full file | 124 |
| `pytorch` | `test/dynamo/test_subclasses.py` | full file | 205 |
| `pytorch` | `test/test_public_bindings.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_dicts.py` | full file | 692 |
| `pytorch` | `test/test_fx_experimental.py` | full file | 68 |
| `pytorch` | `test/dynamo/test_backward_higher_order_ops.py` | full file | 7 |
| `pytorch` | `test/export/test_unflatten.py` | full file | 33 |
| `pytorch` | `test/dynamo/test_input_attr_tracking.py` | full file | 12 |
| `pytorch` | `test/dynamo/test_recompile_ux.py` | full file | 55 |
| `pytorch` | `test/functorch/test_dims.py` | full file | 65 |
| `pytorch` | `test/higher_order_ops/test_print.py` | full file | 34 |
| `pytorch` | `test/dynamo/test_compile.py` | full file | 24 |
| `pytorch` | `test/dynamo/test_profiler.py` | full file | 21 |
| `pytorch` | `test/higher_order_ops/test_invoke_quant.py` | full file | 13 |
| `pytorch` | `test/functorch/test_leaf_function.py` | full file | 103 |
| `pytorch` | `test/test_stateless.py` | full file | 44 |
| `pytorch` | `test/custom_operator/test_out_variant.py` | full file | 26 |
| `pytorch` | `test/dynamo/test_skip_guard_eval_unsafe.py` | full file | 6 |
| `pytorch` | `test/higher_order_ops/test_local_map.py` | full file | 15 |
| `pytorch` | `test/dynamo/test_reconstruct.py` | full file | 112 |
| `pytorch` | `test/test_functionalization.py` | full file | 109 |
| `pytorch` | `test/dynamo/test_decorators.py` | full file | 118 |
| `pytorch` | `test/dynamo/test_guard_manager.py` | full file | 134 |
| `pytorch` | `test/dynamo/test_tp_getattro.py` | full file | 175 |
| `pytorch` | `test/dynamo/test_trace_rules.py` | full file | 11 |
| `pytorch` | `test/dynamo/test_user_defined_object.py` | full file | 140 |
| `pytorch` | `test/dynamo/test_dynamic_shapes.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 1 |
| `pytorch` | `test/functorch/test_control_flow.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 4 |
| `pytorch` | `test/functorch/test_vmap.py` | `-k "float64 or complex64 or complex128 or __refs_"` | 7 |
| `pytorch` | `test/dynamo/test_fake_distributed.py` | full file | 20 |
| `pytorch` | `test/dynamo/test_interop.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_optimizers.py` | full file | 5 |
| `pytorch` | `test/test_import_stats.py` | full file | 2 |
| `pytorch` | `test/benchmark_utils/test_benchmark_utils.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_graph_region_tracker.py` | full file | 13 |
| `pytorch` | `test/functorch/test_minifier.py` | full file | 7 |
| `pytorch` | `test/functorch/test_source_emit.py` | full file | 41 |
| `pytorch` | `test/test_hop_infra.py` | full file | 28 |
| `pytorch` | `test/test_numa_binding.py` | full file | 21 |
| `pytorch` | `test/test_torch_config_hash_determinism.py` | full file | 3 |
| `pytorch` | `test/test_kernel_launch_checks.py` | full file | 2 |
| `pytorch` | `test/export/test_package.py` | full file | 9 |
| `pytorch` | `test/test_extension_utils.py` | full file | 2 |
| `pytorch` | `test/test_appending_byte_serializer.py` | full file | 3 |
| `pytorch` | `test/functorch/test_ops.py` | `-k "not ((not float64 and not complex64 and not complex128 and not __refs..."` | 18 |
| `pytorch` | `test/test_modules.py` | classes: `TestModuleXPU` | 15 |

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `training` | `float32`, `bfloat16`, `float16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |
| `group2` | `inference` | `float32`, `float16`, `amp_fp16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 57 | 44 |
| `timm_models` | 18 | 18 |
| `huggingface` | 31 | 26 |

### Model Lists

#### `torchbench` (57 inference, 44 training)

- **Inference:** `alexnet`, `Background_Matting`, `basic_gnn_edgecnn`, `basic_gnn_gcn`, `basic_gnn_gin`, `basic_gnn_sage`, `BERT_pytorch`, `cm3leon_generate`, `dcgan`, `demucs`, `densenet121`, `detectron2_fcos_r_50_fpn`, `detectron2_maskrcnn_r_50_c4`, `dlrm`, `doctr_det_predictor`, `doctr_reco_predictor`, `drq`, `fastNLP_Bert`, `functorch_dp_cifar10`, `functorch_maml_omniglot`, `LearningToPaint`, `lennard_jones`, `llama`, `llama_v2_7b_16h`, `maml`, `maml_omniglot`, `microbench_unbacked_tolist_sum`, `mnasnet1_0`, `mobilenet_v2`, `mobilenet_v3_large`, `moondream`, `nanogpt`, `nvidia_deeprecommender`, `opacus_cifar10`, `phlippe_densenet`, `phlippe_resnet`, `pyhpc_equation_of_state`, `pyhpc_isoneutral_mixing`, `pyhpc_turbulent_kinetic_energy`, `pytorch_stargan`, `pytorch_unet`, `resnet152`, `resnet18`, `resnet50`, `resnext50_32x4d`, `sam`, `sam_fast`, `shufflenet_v2_x1_0`, `soft_actor_critic`, `speech_transformer`, `squeezenet1_1`, `Super_SloMo`, `torch_multimodal_clip`, `tts_angular`, `vgg16`, `vision_maskrcnn`, `yolov3`
- **Training:** `alexnet`, `Background_Matting`, `basic_gnn_edgecnn`, `basic_gnn_gcn`, `basic_gnn_gin`, `basic_gnn_sage`, `BERT_pytorch`, `dcgan`, `demucs`, `densenet121`, `dlrm`, `drq`, `fastNLP_Bert`, `functorch_dp_cifar10`, `functorch_maml_omniglot`, `LearningToPaint`, `lennard_jones`, `maml_omniglot`, `microbench_unbacked_tolist_sum`, `mnasnet1_0`, `mobilenet_v2`, `mobilenet_v2_quantized_qat`, `mobilenet_v3_large`, `nanogpt`, `nvidia_deeprecommender`, `phlippe_densenet`, `phlippe_resnet`, `pytorch_stargan`, `pytorch_unet`, `resnet152`, `resnet18`, `resnet50`, `resnet50_quantized_qat`, `resnext50_32x4d`, `shufflenet_v2_x1_0`, `soft_actor_critic`, `speech_transformer`, `squeezenet1_1`, `Super_SloMo`, `torch_multimodal_clip`, `tts_angular`, `vgg16`, `vision_maskrcnn`, `yolov3`

#### `timm_models` (18 inference, 18 training)

- **Inference:** `adv_inception_v3`, `beit_base_patch16_224`, `convnextv2_nano.fcmae_ft_in22k_in1k`, `deit_base_distilled_patch16_224`, `deit_tiny_patch16_224.fb_in1k`, `dm_nfnet_f0`, `ghostnet_100`, `inception_v3`, `mobilenetv2_100`, `mobilenetv3_large_100`, `mobilevit_s`, `nfnet_l0`, `repvgg_a2`, `swin_base_patch4_window7_224`, `tf_efficientnet_b0`, `visformer_small`, `vit_base_patch14_dinov2.lvd142m`, `vit_base_patch16_siglip_256`
- **Training:** `adv_inception_v3`, `beit_base_patch16_224`, `convnextv2_nano.fcmae_ft_in22k_in1k`, `deit_base_distilled_patch16_224`, `deit_tiny_patch16_224.fb_in1k`, `dm_nfnet_f0`, `ghostnet_100`, `inception_v3`, `mobilenetv2_100`, `mobilenetv3_large_100`, `mobilevit_s`, `nfnet_l0`, `repvgg_a2`, `swin_base_patch4_window7_224`, `tf_efficientnet_b0`, `visformer_small`, `vit_base_patch14_dinov2.lvd142m`, `vit_base_patch16_siglip_256`

#### `huggingface` (31 inference, 26 training)

- **Inference:** `AlbertForMaskedLM`, `AllenaiLongformerBase`, `BartForCausalLM`, `BertForMaskedLM`, `BlenderbotForCausalLM`, `DistilBertForMaskedLM`, `DistillGPT2`, `ElectraForCausalLM`, `google/gemma-2-2b`, `GoogleFnet`, `GPT2ForSequenceClassification`, `LayoutLMForMaskedLM`, `M2M100ForConditionalGeneration`, `MBartForCausalLM`, `MegatronBertForCausalLM`, `meta-llama/Llama-3.2-1B`, `MobileBertForMaskedLM`, `MT5ForConditionalGeneration`, `openai/whisper-tiny`, `OPTForCausalLM`, `PegasusForCausalLM`, `PLBartForCausalLM`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B`, `RobertaForCausalLM`, `T5ForConditionalGeneration`, `T5Small`, `TrOCRForCausalLM`, `XGLMForCausalLM`, `XLNetLMHeadModel`, `YituTechConvBert`
- **Training:** `AlbertForMaskedLM`, `AllenaiLongformerBase`, `BartForCausalLM`, `BertForMaskedLM`, `BlenderbotForCausalLM`, `DistilBertForMaskedLM`, `DistillGPT2`, `ElectraForCausalLM`, `GoogleFnet`, `GPT2ForSequenceClassification`, `LayoutLMForMaskedLM`, `M2M100ForConditionalGeneration`, `MBartForCausalLM`, `MegatronBertForCausalLM`, `MobileBertForMaskedLM`, `MT5ForConditionalGeneration`, `OPTForCausalLM`, `PegasusForCausalLM`, `PLBartForCausalLM`, `RobertaForCausalLM`, `T5ForConditionalGeneration`, `T5Small`, `TrOCRForCausalLM`, `XGLMForCausalLM`, `XLNetLMHeadModel`, `YituTechConvBert`
