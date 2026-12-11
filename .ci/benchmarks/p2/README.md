# `p2` — PyTorch XPU p2 Weekly Broad Test Scope

- **Target Cadence & Budget:** Weekly broad coverage & pure-CPU/host isolation (`full = p0 + p1 + p2`)
- **Disjoint Partition Invariant:** `p0`, `p1`, and `p2` are pairwise disjoint across both UT cases and E2E `(suite, mode, dtype, model)` tasks (`full = p0 + p1 + p2`).

## How to Test

```bash
# Run full p2 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p2 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 6 categories or a single category)
python .ci/benchmarks/run_scope.py --test-scope p2 --target ut --pytorch-root /path/to/pytorch
python .ci/benchmarks/run_scope.py --test-scope p2 --target ut --ut-groups op_ut --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter by --suite / --scenario / --dtype / --mode)
python .ci/benchmarks/run_scope.py --test-scope p2 --target e2e --suite huggingface --scenario accuracy --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks
python .ci/benchmarks/run_scope.py --test-scope p2 --dry-run --pytorch-root /path/to/pytorch
```

## Unit Test Categories (`ut.yml`)

| Category | Repo | Files | Est. Cases | Est. 8x B60 Wall Time |
|---|---|---:|---:|---:|
| `distributed` | `xpu_ops` | 0 | 0 | ~0.0 min (0.00 h) |
| `op_ut` | `xpu_ops` | 9 | 50 | ~0.1 min (0.00 h) |
| `basic` | `xpu_ops` | 2 | 20 | ~0.0 min (0.00 h) |
| `upstream_distributed` | `pytorch` | 89 | 770 | ~6.2 min (0.10 h) |
| `upstream_inductor` | `pytorch` | 21 | 100 | ~0.1 min (0.00 h) |
| `upstream_default` | `pytorch` | 287 | 2,780 | ~4.1 min (0.07 h) |
| **Total** | — | **408** | **3,720** | — |

### `op_ut` (9 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/xpu/test_transformers_xpu.py` | classes: `TestSDPACpuOnlyCPU` | 0 |
| `xpu_ops` | `test/xpu/test_sparse_xpu.py` | classes: `TestSparseAnyCPU`, `TestSparseCPU`, `TestSparseMaskedReductionsCPU` (+1) | 0 |
| `xpu_ops` | `test/xpu/test_nn_xpu.py` | classes: `TestNNDeviceTypeCPU` | 0 |
| `xpu_ops` | `test/xpu/test_tensor_creation_ops_xpu.py` | classes: `TestAsArrayCpuOnlyCPU`, `TestBufferProtocolCPU`, `TestFromBlobCPU` (+1) | 0 |
| `xpu_ops` | `test/xpu/test_cuda_primary_ctx_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/xpu/test_cuda_sanitizer_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/xpu/test_distributions_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/xpu/test_linalg_xpu.py` | full XPU file | 10 |
| `xpu_ops` | `test/xpu/test_scaled_matmul_cuda_xpu.py` | full XPU file | 10 |

### `basic` (2 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/regressions/test_override_warning.py` | full XPU file | 10 |
| `xpu_ops` | `test/regressions/test_xpu_ops_header.py` | full XPU file | 10 |

### `upstream_distributed` (89 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/distributed/test_c10d_functional_native.py` | classes: `CompileTestCPU` | 0 |
| `pytorch` | `test/distributed/launcher/test_run.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/pipelining/test_microbatch.py` | classes: `MicrobatchTestsDevicesCPU` | 0 |
| `pytorch` | `test/distributed/checkpoint/test_async_process_executor.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/argparse_util_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/bin/test_script.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/agent/server/test/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/agent/server/test/local_elastic_agent_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/agent/server/test/shutdown_timeout_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/bin/test_script.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/bin/zombie_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/errors/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/errors/error_handler_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/redirects_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/tail_log_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/c10d_rendezvous_backend_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/dynamic_rendezvous_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_rendezvous_backend_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_rendezvous_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_server_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/out_of_tree_rendezvous_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/rendezvous_backend_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/static_rendezvous_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/rendezvous/utils_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/test_control_plane.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/timer/file_based_local_timer_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/utils/data/cycling_iterator_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/bin/test_script.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/bin/test_script_init_method.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/bin/test_script_is_torchelastic_launched.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/bin/test_script_local_rank.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/launch_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_inductor_compile_collectives.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_processgroup_jit.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/tensor/test_math_ops.py` | classes: `DTensorBoolReduction2DMeshTestCPU`, `DTensorBoolReductionTestCPU` | 0 |
| `pytorch` | `test/distributed/tensor/test_experimental_ops.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_multiple_forward.py` | classes: `TestMultiForwardCPU` | 0 |
| `pytorch` | `test/distributed/tensor/experimental/test_tp_transform.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_e2e_save_and_load.py` | classes: `TestNoCPU` | 0 |
| `pytorch` | `test/distributed/elastic/utils/distributed_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_pg_transport.py` | classes: `PgTransportCPU` | 0 |
| `pytorch` | `test/distributed/checkpoint/test_planner.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/timer/local_timer_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_c10d_hooks.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/pipelining/test_pipe.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_comm.py` | classes: `TestFullyShardChunkCatMixedDtypeCPU`, `TestFullyShardCustomAllocationCPU`, `TestFullyShardDefaultAllGatherOutputFnCPU` (+2) | 0 |
| `pytorch` | `test/distributed/tensor/debug/test_op_coverage.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_launcher.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_composable/test_contract.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/pipelining/test_backward.py` | classes: `StageBackwardTestsCPU` | 0 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_fx.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_functional_api.py` | classes: `TestTraceableCollectivesCPU` | 0 |
| `pytorch` | `test/distributed/_pycute/test_coalesce.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_complement.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_composition.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_left_inverse.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_right_inverse.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_typing.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/test_logger.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_tools/test_mod_tracker.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_compatibility.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_dedup_tensors.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_hf_storage.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_nested_dict.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/test_traverse.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/events/lib_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/test_api.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/utils/logging_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/utils/util_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/optim/test_named_optimizer.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/tensor/test_op_schema.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_run.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_pycute/test_int_tuple.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/metrics/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/elastic/timer/api_test.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/launcher/test_api.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/pipelining/test_unflatten.py` | classes: `UnflattenTestsCPU` | 0 |
| `pytorch` | `test/distributed/pipelining/test_transformer.py` | classes: `TransformerTestsCPU` | 0 |
| `pytorch` | `test/distributed/test_backends.py` | classes: `TestMiscCollectiveUtilsCPU` | 0 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_spmd_types.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_composable/test_composability/test_pp_composability.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/_composable/test_replicate_with_fsdp.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_fsdp_ep.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/fsdp/test_distributed_checkpoint.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_c10d_nccl.py` | full XPU file | 10 |
| `pytorch` | `test/distributed/test_c10d_ops_nccl.py` | full XPU file | 10 |

### `upstream_inductor` (21 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleCpu` | 0 |
| `pytorch` | `test/inductor/test_efficient_conv_bn_eval.py` | classes: `EfficientConvBNEvalCpuTests` | 0 |
| `pytorch` | `test/inductor/test_aot_inductor_package.py` | classes: `TestAOTInductorPackage_cpu`, `TestAOTInductorPackageCpp_cpu` | 0 |
| `pytorch` | `test/inductor/test_minifier_isolate.py` | classes: `MinifierIsolateTestsForCPU` | 0 |
| `pytorch` | `test/test_torch.py` | classes: `TestTorch` | 10 |
| `pytorch` | `test/inductor/test_binary_folding.py` | classes: `FreezingCpuTests` | 0 |
| `pytorch` | `test/inductor/test_decompose_mem_bound_mm.py` | classes: `TestDecomposeBmmCpuDynamicShape` | 0 |
| `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorTestABICompatibleCpu` | 0 |
| `pytorch` | `test/inductor/test_inductor_freezing.py` | classes: `FreezingCpuTests` | 0 |
| `pytorch` | `test/inductor/test_provenance_tracing.py` | classes: `TestProvenanceTracingKernelContextCpu` | 0 |
| `pytorch` | `test/inductor/test_cpu_select_algorithm.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_cpu_repro.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_mps_basic.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_triton_cpu_backend.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_aot_inductor_utils.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_cpu_cpp_wrapper.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_helion_kernels.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoCPU` | 0 |
| `pytorch` | `test/inductor/test_mkldnn_pattern_matcher.py` | classes: `TestPatternMatcherGenericCPU`, `TestDynamicPatternMatcherGenericCPU` | 0 |
| `pytorch` | `test/inductor/test_aot_inductor_arrayref.py` | full XPU file | 10 |
| `pytorch` | `test/inductor/test_timm_emulate_precision_casts.py` | full XPU file | 10 |

### `upstream_default` (287 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/test_unary_ufuncs.py` | classes: `TestUnaryUfuncsCPU`, `TestUnaryUfuncsCpuOnlyCPU` | 0 |
| `pytorch` | `test/test_modules.py` | full XPU file | 10 |
| `pytorch` | `test/test_dataloader.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_graph_pickler.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_z3_gradual_types.py` | full XPU file | 10 |
| `pytorch` | `test/test_overrides.py` | full XPU file | 10 |
| `pytorch` | `test/test_typing.py` | full XPU file | 10 |
| `pytorch` | `test/test_reductions.py` | classes: `TestReductionsDeviceCPU`, `TestReductionsOnCPU` | 0 |
| `pytorch` | `test/export/test_sparse.py` | full XPU file | 10 |
| `pytorch` | `test/test_multiprocessing_spawn.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/fx/test_quantize_fx.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_lazy_constant.py` | full XPU file | 10 |
| `pytorch` | `test/distributions/test_transforms.py` | full XPU file | 10 |
| `pytorch` | `test/test_dispatch.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_precompile_context.py` | full XPU file | 10 |
| `pytorch` | `test/test_hub.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_vmap_registrations.py` | full XPU file | 10 |
| `pytorch` | `test/test_throughput_benchmark.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_complex.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_comptime.py` | full XPU file | 10 |
| `pytorch` | `test/nn/test_pooling.py` | classes: `TestAvgPoolDeviceCPU`, `TestPoolingNNDeviceCPU` | 0 |
| `pytorch` | `test/export/test_unflatten_training_ir.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_install_free_tensors.py` | full XPU file | 10 |
| `pytorch` | `test/test_datapipe.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_inline_and_install.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_lazy_graph_module.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_step_closures.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_exc.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_sequence_ops.py` | full XPU file | 10 |
| `pytorch` | `test/profiler/test_python_tracer.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_quantized_module.py` | full XPU file | 10 |
| `pytorch` | `test/backends/xeon/test_launch.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_fwd_loss_bwd.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_iterators.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_operators.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_unary.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_resume.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_sets.py` | full XPU file | 10 |
| `pytorch` | `test/test_pytree.py` | full XPU file | 10 |
| `pytorch` | `test/test_utils_config_module.py` | full XPU file | 10 |
| `pytorch` | `test/test_indexing.py` | classes: `NumpyTestsDeviceCPU`, `TestIndexingDeviceCPU` | 0 |
| `pytorch` | `test/dynamo/test_comprehensions.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_contains_protocol.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_dynamic_spec.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_generator.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_graph_deduplication.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_len_protocol.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_multiply.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nested_graph_breaks.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_backward_epilogue.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_backward_prologue.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_debug_assert.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_mutation_epilogue.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_output_alias.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_numeric_suite_eager.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_quantize_eager_ptq.py` | full XPU file | 10 |
| `pytorch` | `test/test_logging.py` | full XPU file | 10 |
| `pytorch` | `test/test_openmp.py` | full XPU file | 10 |
| `pytorch` | `test/nn/test_embedding.py` | classes: `TestEmbeddingNNDeviceTypeCPU` | 0 |
| `pytorch` | `test/ao/sparsity/test_composability.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_base_hop.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_exceptions.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_flat_apply.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_global.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_guard_exclusion.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_id.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_mapping_ops.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_and.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_bool.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_divmod.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_float.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_floordiv.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_index.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_power.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_shift.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_truediv.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_pgo.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_repr_protocol.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_str_protocol.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_subgraphs.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_tp_hash.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_dynamic_spec_export.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_dedup.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_codegen_runtime_wrapper.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_subclass_codegen.py` | full XPU file | 10 |
| `pytorch` | `test/optim/test_lrscheduler.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_quantized_op.py` | classes: `TestQNNPackOps` | 0 |
| `pytorch` | `test/quantization/fx/test_equalize_fx.py` | full XPU file | 10 |
| `pytorch` | `test/test_file_check.py` | full XPU file | 10 |
| `pytorch` | `test/test_mkl_verbose.py` | full XPU file | 10 |
| `pytorch` | `test/test_mkldnn_verbose.py` | full XPU file | 10 |
| `pytorch` | `test/test_package.py` | full XPU file | 10 |
| `pytorch` | `test/test_quantization.py` | classes: `TestQNNPackOps` | 0 |
| `pytorch` | `test/test_weak.py` | full XPU file | 10 |
| `pytorch` | `test/typing/test_python_operators.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_recompiles.py` | full XPU file | 10 |
| `pytorch` | `test/nn/test_module_hooks.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_activation_sparsifier.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_buffers_override.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_bytecode_debugger.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_bytecode_utils.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_call_protocol.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_check_type_id.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_config.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_contextvars.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_deque_reconstruct.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_dynamo_profiler.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_enum.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_exception_contract.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_export_mutations.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_frame_init.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_fx_passes_pre_grad.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_list.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_remainder.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_xor.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nops.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_pre_dispatch.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_pycode.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_python_autograd.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_reorder_logs.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_skip_non_tensor.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_sources.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_tree_map.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_unittest.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_verify_correctness.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_view.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_db.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_pass_infra.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_swap.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_tools.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_verifier.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_logging.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_dce_pass.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_split.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_traceback.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_gradual_type.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_matcher_utils.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_source_matcher_utils.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_package_script.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/bc/test_backward_compatibility.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_quantized_functional.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_fuse_eager.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_model_numerics.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_quantize_eager_qat.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/fx/test_model_report_fx.py` | full XPU file | 10 |
| `pytorch` | `test/test_futures.py` | full XPU file | 10 |
| `pytorch` | `test/test_namedtuple_return_api.py` | full XPU file | 10 |
| `pytorch` | `test/test_subclass.py` | full XPU file | 10 |
| `pytorch` | `test/nn/test_load_state_dict.py` | full XPU file | 10 |
| `pytorch` | `test/nn/test_pruning.py` | full XPU file | 10 |
| `pytorch` | `test/custom_backend/test_custom_backend.py` | full XPU file | 10 |
| `pytorch` | `test/test_ci_sanity_check_fail.py` | full XPU file | 10 |
| `pytorch` | `test/test_autograd_fallback.py` | full XPU file | 10 |
| `pytorch` | `test/test_native_functions.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_data_scheduler.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_data_sparsifier.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_kernels.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_parametrization.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_qlinear_packed_params.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_scheduler.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_sparsifier.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_sparsity_utils.py` | full XPU file | 10 |
| `pytorch` | `test/ao/sparsity/test_structured_sparsifier.py` | full XPU file | 10 |
| `pytorch` | `test/autograd/test_complex.py` | full XPU file | 10 |
| `pytorch` | `test/autograd/test_node_lifecycle.py` | full XPU file | 10 |
| `pytorch` | `test/custom_operator/test_infer_schema_annotation.py` | full XPU file | 10 |
| `pytorch` | `test/distributions/test_utils.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_exitstack.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_metrics_context.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_polyfills.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_tp_slots.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_dynamic_shapes.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_functionalized_assertions.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_lift_unlift.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_schema.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_tree_utils.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_upgrader.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/dim/test_getsetitem.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_ac_knapsack.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_ac_logging.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_parsing.py` | full XPU file | 10 |
| `pytorch` | `test/functorch/test_rearrange.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_cse_pass.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_dynamism.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_const_fold.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_node_hook.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_param_shape_control_flow.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_split_node_finder.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_fx_xform_observer.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_net_min_base.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_opaque_infrastructure.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_partitioner_order.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_pass_infra.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_subgraph_rewriter.py` | full XPU file | 10 |
| `pytorch` | `test/higher_order_ops/test_debug_log.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_debug_util.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_extract_compiled_graph.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_functionalization.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_generator.py` | full XPU file | 10 |
| `pytorch` | `test/lazy/test_meta_kernel.py` | full XPU file | 10 |
| `pytorch` | `test/mobile/test_bytecode.py` | full XPU file | 10 |
| `pytorch` | `test/mobile/test_upgrader_codegen.py` | full XPU file | 10 |
| `pytorch` | `test/nn/attention/test_open_registry.py` | full XPU file | 10 |
| `pytorch` | `test/optim/test_optim.py` | full XPU file | 10 |
| `pytorch` | `test/optim/test_stateless.py` | full XPU file | 10 |
| `pytorch` | `test/optim/test_swa_utils.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_dependency_api.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_dependency_hooks.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_digraph.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_directory_reader.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_glob_group.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_importer.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_load_bc_packages.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_mangling.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_misc.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_package_fx.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_repackage.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_resources.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_save_load.py` | full XPU file | 10 |
| `pytorch` | `test/profiler/test_record_function.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/ao_migration/test_ao_migration.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/ao_migration/test_quantization.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/ao_migration/test_quantization_fx.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_backend_config.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_top_level_apis.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/test_utils.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_bias_correction_eager.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/eager/test_equalize_eager.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/fx/test_subgraph_rewriter.py` | full XPU file | 10 |
| `pytorch` | `test/test_as_strided.py` | full XPU file | 10 |
| `pytorch` | `test/test_autoload.py` | full XPU file | 10 |
| `pytorch` | `test/test_determination.py` | full XPU file | 10 |
| `pytorch` | `test/test_dynamic_spec_make_fx.py` | full XPU file | 10 |
| `pytorch` | `test/test_function_schema.py` | full XPU file | 10 |
| `pytorch` | `test/test_functional_optim.py` | full XPU file | 10 |
| `pytorch` | `test/test_fx_graph_print.py` | full XPU file | 10 |
| `pytorch` | `test/test_fx_passes.py` | full XPU file | 10 |
| `pytorch` | `test/test_fx_reinplace_pass.py` | full XPU file | 10 |
| `pytorch` | `test/test_inspect_utils.py` | full XPU file | 10 |
| `pytorch` | `test/test_itt.py` | full XPU file | 10 |
| `pytorch` | `test/test_license.py` | full XPU file | 10 |
| `pytorch` | `test/test_module_tracker.py` | full XPU file | 10 |
| `pytorch` | `test/test_monitor.py` | full XPU file | 10 |
| `pytorch` | `test/test_per_overload_api.py` | full XPU file | 10 |
| `pytorch` | `test/test_privateuseone_python_backend.py` | full XPU file | 10 |
| `pytorch` | `test/test_pruning_op.py` | full XPU file | 10 |
| `pytorch` | `test/test_rename_privateuse1_to_existing_device.py` | full XPU file | 10 |
| `pytorch` | `test/test_set_default_mobile_cpu_allocator.py` | full XPU file | 10 |
| `pytorch` | `test/test_tsan.py` | full XPU file | 10 |
| `pytorch` | `test/test_type_info.py` | full XPU file | 10 |
| `pytorch` | `test/test_utils_filelock.py` | full XPU file | 10 |
| `pytorch` | `test/autograd/test_logging.py` | full XPU file | 10 |
| `pytorch` | `test/test_ao_sparsity.py` | classes: `TestBaseStructuredSparsifierCPU`, `TestFPGMPrunerCPU` | 0 |
| `pytorch` | `test/lazy/test_bindings.py` | full XPU file | 10 |
| `pytorch` | `test/test_autocast.py` | classes: `TestAutocastCPU` | 0 |
| `pytorch` | `test/dynamo/test_model_output.py` | full XPU file | 10 |
| `pytorch` | `test/export/test_nativert.py` | full XPU file | 10 |
| `pytorch` | `test/test_ops_unbacked.py` | full XPU file | 10 |
| `pytorch` | `test/custom_operator/test_custom_ops.py` | full XPU file | 10 |
| `pytorch` | `test/test_bundled_images.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_nb_int.py` | full XPU file | 10 |
| `pytorch` | `test/nn/attention/test_fa3.py` | full XPU file | 10 |
| `pytorch` | `test/profiler/test_cupti_pm_sampling.py` | full XPU file | 10 |
| `pytorch` | `test/python_native/test_cutedsl_smoketest.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_adaround_eager.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_fake_quantize.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_linear.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_nonuniform_observer.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_quantized_tensor.py` | full XPU file | 10 |
| `pytorch` | `test/quantization/core/experimental/test_quantizer.py` | full XPU file | 10 |
| `pytorch` | `test/test_cpp_extensions_aot.py` | full XPU file | 10 |
| `pytorch` | `test/test_model_exports_to_core_aten.py` | full XPU file | 10 |
| `pytorch` | `test/test_torchfuzz_repros.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_base_output.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_einops.py` | full XPU file | 10 |
| `pytorch` | `test/dynamo/test_torchrec.py` | full XPU file | 10 |
| `pytorch` | `test/package/package_c/test_module.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_analyze.py` | full XPU file | 10 |
| `pytorch` | `test/package/test_model.py` | full XPU file | 10 |
| `pytorch` | `test/profiler/test_cupti_python.py` | full XPU file | 10 |
| `pytorch` | `test/test_numba_integration.py` | full XPU file | 10 |
| `pytorch` | `test/test_type_hints.py` | full XPU file | 10 |
| `pytorch` | `test/test_xnnpack_integration.py` | full XPU file | 10 |
| `pytorch` | `test/fx/test_future.py` | full XPU file | 10 |
| `pytorch` | `test/package/package_a/test_all_leaf_modules_tracer.py` | full XPU file | 10 |
| `pytorch` | `test/package/package_a/test_module.py` | full XPU file | 10 |
| `pytorch` | `test/package/package_a/test_nn_module.py` | full XPU file | 10 |

## E2E Benchmark Scope (`e2e.yaml`)

### Execution Groups

| Group | Mode | Dtypes | Backends | Scenarios | Suites |
|---|---|---|---|---|---|
| `group1` | `['training', 'inference']` | `float32`, `float16`, `bfloat16`, `amp_fp16`, `amp_bf16` | `default` | `accuracy`, `performance` | `huggingface`, `timm_models`, `torchbench` |

### Model Inventory by Suite

| Suite | Inference Models | Training Models |
|---|---:|---:|
| `torchbench` | 44 | 34 |
| `timm_models` | 47 | 47 |
| `huggingface` | 23 | 28 |

#### `torchbench` (44 inference, 34 training)

- **Inference:** `detectron2_fasterrcnn_r_101_c4`, `detectron2_fasterrcnn_r_101_dc5`, `detectron2_fasterrcnn_r_101_fpn`, `detectron2_fasterrcnn_r_50_c4`, `detectron2_fasterrcnn_r_50_dc5`, `detectron2_fasterrcnn_r_50_fpn`, `detectron2_maskrcnn`, `detectron2_maskrcnn_r_101_c4`, `detectron2_maskrcnn_r_101_fpn`, `detectron2_maskrcnn_r_50_fpn`, `hf_Albert`, `hf_Bart`, `hf_Bert`, `hf_Bert_large`, `hf_BigBird`, `hf_DistilBert`, `hf_distil_whisper`, `hf_GPT2`, `hf_GPT2_large`, `hf_Longformer`, `hf_Reformer`, `hf_Roberta_base`, `hf_T5`, `hf_T5_base`, `hf_T5_generate`, `hf_T5_large`, `hf_Whisper`, `llava`, `mobilenet_v2_quantized_qat`, `moco`, `modded_nanogpt`, `pytorch_CycleGAN_and_pix2pix`, `resnet50_quantized_qat`, `stable_diffusion_text_encoder`, `stable_diffusion_unet`, `timm_efficientdet`, `timm_efficientnet`, `timm_nfnet`, `timm_regnet`, `timm_resnest`, `timm_vision_transformer`, `timm_vision_transformer_large`, `timm_vovnet`, `torchrec_dlrm`
- **Training:** `detectron2_maskrcnn`, `detectron2_maskrcnn_r_50_c4`, `hf_Albert`, `hf_Bart`, `hf_Bert`, `hf_Bert_large`, `hf_BigBird`, `hf_DistilBert`, `hf_distil_whisper`, `hf_GPT2`, `hf_GPT2_large`, `hf_Longformer`, `hf_Reformer`, `hf_Roberta_base`, `hf_T5`, `hf_T5_base`, `hf_T5_generate`, `hf_T5_large`, `hf_Whisper`, `llava`, `moco`, `modded_nanogpt`, `opacus_cifar10`, `pytorch_CycleGAN_and_pix2pix`, `sam`, `timm_efficientdet`, `timm_efficientnet`, `timm_nfnet`, `timm_regnet`, `timm_resnest`, `timm_vision_transformer`, `timm_vision_transformer_large`, `timm_vovnet`, `torchrec_dlrm`

#### `timm_models` (47 inference, 47 training)

- **Inference:** `botnet26t_256`, `cait_m36_384`, `coat_lite_mini`, `convit_base`, `convmixer_768_32`, `convnext_base`, `crossvit_9_240`, `cspdarknet53`, `dla102`, `dpn107`, `eca_botnext26ts_256`, `eca_halonext26ts`, `ese_vovnet19b_dw`, `fbnetc_100`, `fbnetv3_b`, `gernet_l`, `gluon_inception_v3`, `gmixer_24_224`, `gmlp_s16_224`, `hrnet_w18`, `jx_nest_base`, `lcnet_050`, `levit_128`, `mixer_b16_224`, `mixnet_l`, `mnasnet_100`, `pit_b_224`, `pnasnet5large`, `poolformer_m36`, `regnety_002`, `res2net101_26w_4s`, `res2net50_14w_8s`, `res2next50`, `resmlp_12_224`, `resnest101e`, `rexnet_100`, `sebotnet33ts_256`, `selecsls42b`, `spnasnet_100`, `swsl_resnext101_32x16d`, `tf_mixnet_l`, `tinynet_a`, `tnt_s_patch16_224`, `twins_pcpvt_base`, `vit_base_patch16_224`, `volo_d1_224`, `xcit_large_24_p8_224`
- **Training:** `botnet26t_256`, `cait_m36_384`, `coat_lite_mini`, `convit_base`, `convmixer_768_32`, `convnext_base`, `crossvit_9_240`, `cspdarknet53`, `dla102`, `dpn107`, `eca_botnext26ts_256`, `eca_halonext26ts`, `ese_vovnet19b_dw`, `fbnetc_100`, `fbnetv3_b`, `gernet_l`, `gluon_inception_v3`, `gmixer_24_224`, `gmlp_s16_224`, `hrnet_w18`, `jx_nest_base`, `lcnet_050`, `levit_128`, `mixer_b16_224`, `mixnet_l`, `mnasnet_100`, `pit_b_224`, `pnasnet5large`, `poolformer_m36`, `regnety_002`, `res2net101_26w_4s`, `res2net50_14w_8s`, `res2next50`, `resmlp_12_224`, `resnest101e`, `rexnet_100`, `sebotnet33ts_256`, `selecsls42b`, `spnasnet_100`, `swsl_resnext101_32x16d`, `tf_mixnet_l`, `tinynet_a`, `tnt_s_patch16_224`, `twins_pcpvt_base`, `vit_base_patch16_224`, `volo_d1_224`, `xcit_large_24_p8_224`

#### `huggingface` (23 inference, 28 training)

- **Inference:** `AlbertForQuestionAnswering`, `BartForConditionalGeneration`, `BertForQuestionAnswering`, `BlenderbotForConditionalGeneration`, `BlenderbotSmallForCausalLM`, `BlenderbotSmallForConditionalGeneration`, `DebertaV2ForMaskedLM`, `DebertaV2ForQuestionAnswering`, `DistilBertForQuestionAnswering`, `ElectraForQuestionAnswering`, `google/gemma-3-4b-it`, `GPTJForCausalLM`, `GPTJForQuestionAnswering`, `GPTNeoForCausalLM`, `GPTNeoForSequenceClassification`, `LayoutLMForSequenceClassification`, `MBartForConditionalGeneration`, `MegatronBertForQuestionAnswering`, `mistralai/Mistral-7B-Instruct-v0.3`, `MobileBertForQuestionAnswering`, `PegasusForConditionalGeneration`, `PLBartForConditionalGeneration`, `RobertaForQuestionAnswering`
- **Training:** `AlbertForQuestionAnswering`, `BartForConditionalGeneration`, `BertForQuestionAnswering`, `BlenderbotForConditionalGeneration`, `BlenderbotSmallForCausalLM`, `BlenderbotSmallForConditionalGeneration`, `DebertaV2ForMaskedLM`, `DebertaV2ForQuestionAnswering`, `DistilBertForQuestionAnswering`, `ElectraForQuestionAnswering`, `google/gemma-2-2b`, `google/gemma-3-4b-it`, `GPTJForCausalLM`, `GPTJForQuestionAnswering`, `GPTNeoForCausalLM`, `GPTNeoForSequenceClassification`, `LayoutLMForSequenceClassification`, `MBartForConditionalGeneration`, `MegatronBertForQuestionAnswering`, `meta-llama/Llama-3.2-1B`, `mistralai/Mistral-7B-Instruct-v0.3`, `MobileBertForQuestionAnswering`, `openai/whisper-tiny`, `PegasusForConditionalGeneration`, `PLBartForConditionalGeneration`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B`, `RobertaForQuestionAnswering`
