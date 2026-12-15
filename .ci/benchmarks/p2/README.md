# `p2` — PyTorch XPU p2 Weekly Broad Test Scope

- **Target Cadence & Budget:** Weekly broad coverage & pure-CPU/host isolation (`full = p0 + p1 + p2`)
- **Disjoint Partition Invariant:** `p0`, `p1`, and `p2` are pairwise disjoint across both UT cases and E2E `(suite, mode, dtype, model)` tasks (`full = p0 + p1 + p2`).

## How to Test

```bash
# Run full p2 scope (UT + E2E) and generate Markdown/HTML reports
python .ci/benchmarks/run_scope.py --test-scope p2 --pytorch-root /path/to/pytorch

# Run Unit Tests only (all 4 categories or a single category)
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
| `op_ut` | `xpu_ops` | 1 | 9 | ~0.0 min (0.00 h) |
| `upstream_distributed` | `pytorch` | 89 | 991 | ~33.1 min (0.55 h) |
| `upstream_inductor` | `pytorch` | 21 | 932 | ~4.5 min (0.08 h) |
| `upstream_default` | `pytorch` | 238 | 6,165 | ~9.8 min (0.16 h) |
| **Total** | — | **349** | **8,097** | — |

### `op_ut` (1 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `xpu_ops` | `test/xpu/test_transformers_xpu.py` | classes: `TestSDPACpuOnlyCPU` | 9 |

### `upstream_distributed` (89 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/distributed/test_c10d_functional_native.py` | classes: `CompileTestCPU` | 20 |
| `pytorch` | `test/distributed/launcher/test_run.py` | full file | 26 |
| `pytorch` | `test/distributed/pipelining/test_microbatch.py` | classes: `MicrobatchTestsDevicesCPU` | 4 |
| `pytorch` | `test/distributed/checkpoint/test_async_process_executor.py` | full file | 10 |
| `pytorch` | `test/distributed/elastic/multiprocessing/api_test.py` | full file | 7 |
| `pytorch` | `test/distributed/argparse_util_test.py` | full file | 14 |
| `pytorch` | `test/distributed/bin/test_script.py` | full file | 0 |
| `pytorch` | `test/distributed/elastic/agent/server/test/api_test.py` | full file | 39 |
| `pytorch` | `test/distributed/elastic/agent/server/test/local_elastic_agent_test.py` | full file | 83 |
| `pytorch` | `test/distributed/elastic/agent/server/test/shutdown_timeout_test.py` | full file | 12 |
| `pytorch` | `test/distributed/elastic/multiprocessing/bin/test_script.py` | full file | 0 |
| `pytorch` | `test/distributed/elastic/multiprocessing/bin/zombie_test.py` | full file | 0 |
| `pytorch` | `test/distributed/elastic/multiprocessing/errors/api_test.py` | full file | 24 |
| `pytorch` | `test/distributed/elastic/multiprocessing/errors/error_handler_test.py` | full file | 11 |
| `pytorch` | `test/distributed/elastic/multiprocessing/redirects_test.py` | full file | 6 |
| `pytorch` | `test/distributed/elastic/multiprocessing/tail_log_test.py` | full file | 9 |
| `pytorch` | `test/distributed/elastic/rendezvous/api_test.py` | full file | 22 |
| `pytorch` | `test/distributed/elastic/rendezvous/c10d_rendezvous_backend_test.py` | full file | 15 |
| `pytorch` | `test/distributed/elastic/rendezvous/dynamic_rendezvous_test.py` | full file | 105 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_rendezvous_backend_test.py` | full file | 7 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_rendezvous_test.py` | full file | 3 |
| `pytorch` | `test/distributed/elastic/rendezvous/etcd_server_test.py` | full file | 7 |
| `pytorch` | `test/distributed/elastic/rendezvous/out_of_tree_rendezvous_test.py` | full file | 1 |
| `pytorch` | `test/distributed/elastic/rendezvous/rendezvous_backend_test.py` | full file | 8 |
| `pytorch` | `test/distributed/elastic/rendezvous/static_rendezvous_test.py` | full file | 6 |
| `pytorch` | `test/distributed/elastic/rendezvous/utils_test.py` | full file | 26 |
| `pytorch` | `test/distributed/elastic/test_control_plane.py` | full file | 13 |
| `pytorch` | `test/distributed/elastic/timer/file_based_local_timer_test.py` | full file | 0 |
| `pytorch` | `test/distributed/elastic/utils/data/cycling_iterator_test.py` | full file | 2 |
| `pytorch` | `test/distributed/launcher/api_test.py` | full file | 13 |
| `pytorch` | `test/distributed/launcher/bin/test_script.py` | full file | 0 |
| `pytorch` | `test/distributed/launcher/bin/test_script_init_method.py` | full file | 0 |
| `pytorch` | `test/distributed/launcher/bin/test_script_is_torchelastic_launched.py` | full file | 0 |
| `pytorch` | `test/distributed/launcher/bin/test_script_local_rank.py` | full file | 0 |
| `pytorch` | `test/distributed/launcher/launch_test.py` | full file | 2 |
| `pytorch` | `test/distributed/test_inductor_compile_collectives.py` | full file | 5 |
| `pytorch` | `test/distributed/test_processgroup_jit.py` | full file | 1 |
| `pytorch` | `test/distributed/tensor/test_math_ops.py` | classes: `DTensorBoolReduction2DMeshTestCPU`, `DTensorBoolReductionTestCPU` | 8 |
| `pytorch` | `test/distributed/tensor/test_experimental_ops.py` | full file | 3 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_multiple_forward.py` | classes: `TestMultiForwardCPU` | 1 |
| `pytorch` | `test/distributed/tensor/experimental/test_tp_transform.py` | full file | 4 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_e2e_save_and_load.py` | classes: `TestNoCPU` | 1 |
| `pytorch` | `test/distributed/elastic/utils/distributed_test.py` | full file | 9 |
| `pytorch` | `test/distributed/checkpoint/test_pg_transport.py` | classes: `PgTransportCPU` | 3 |
| `pytorch` | `test/distributed/checkpoint/test_planner.py` | full file | 23 |
| `pytorch` | `test/distributed/elastic/timer/local_timer_test.py` | full file | 0 |
| `pytorch` | `test/distributed/test_c10d_hooks.py` | full file | 6 |
| `pytorch` | `test/distributed/pipelining/test_pipe.py` | full file | 2 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_comm.py` | classes: `TestFullyShardChunkCatMixedDtypeCPU`, `TestFullyShardCustomAllocationCPU`, `TestFullyShardDefaultAllGatherOutputFnCPU` (+2) | 12 |
| `pytorch` | `test/distributed/tensor/debug/test_op_coverage.py` | full file | 1 |
| `pytorch` | `test/distributed/test_launcher.py` | full file | 1 |
| `pytorch` | `test/distributed/_composable/test_contract.py` | full file | 5 |
| `pytorch` | `test/distributed/pipelining/test_backward.py` | classes: `StageBackwardTestsCPU` | 13 |
| `pytorch` | `test/distributed/fsdp/test_fsdp_fx.py` | full file | 1 |
| `pytorch` | `test/distributed/test_functional_api.py` | classes: `TestTraceableCollectivesCPU` | 7 |
| `pytorch` | `test/distributed/_pycute/test_coalesce.py` | full file | 1 |
| `pytorch` | `test/distributed/_pycute/test_complement.py` | full file | 1 |
| `pytorch` | `test/distributed/_pycute/test_composition.py` | full file | 1 |
| `pytorch` | `test/distributed/_pycute/test_left_inverse.py` | full file | 1 |
| `pytorch` | `test/distributed/_pycute/test_right_inverse.py` | full file | 1 |
| `pytorch` | `test/distributed/_pycute/test_typing.py` | full file | 1 |
| `pytorch` | `test/distributed/_shard/sharded_tensor/test_logger.py` | full file | 1 |
| `pytorch` | `test/distributed/_tools/test_mod_tracker.py` | full file | 4 |
| `pytorch` | `test/distributed/checkpoint/test_compatibility.py` | full file | 11 |
| `pytorch` | `test/distributed/checkpoint/test_dedup_tensors.py` | full file | 1 |
| `pytorch` | `test/distributed/checkpoint/test_hf_storage.py` | full file | 5 |
| `pytorch` | `test/distributed/checkpoint/test_nested_dict.py` | full file | 2 |
| `pytorch` | `test/distributed/checkpoint/test_traverse.py` | full file | 7 |
| `pytorch` | `test/distributed/elastic/events/lib_test.py` | full file | 8 |
| `pytorch` | `test/distributed/elastic/multiprocessing/test_api.py` | full file | 7 |
| `pytorch` | `test/distributed/elastic/utils/logging_test.py` | full file | 2 |
| `pytorch` | `test/distributed/elastic/utils/util_test.py` | full file | 14 |
| `pytorch` | `test/distributed/optim/test_named_optimizer.py` | full file | 8 |
| `pytorch` | `test/distributed/tensor/test_op_schema.py` | full file | 7 |
| `pytorch` | `test/distributed/test_run.py` | full file | 19 |
| `pytorch` | `test/distributed/_pycute/test_int_tuple.py` | full file | 12 |
| `pytorch` | `test/distributed/elastic/metrics/api_test.py` | full file | 3 |
| `pytorch` | `test/distributed/elastic/timer/api_test.py` | full file | 1 |
| `pytorch` | `test/distributed/launcher/test_api.py` | full file | 3 |
| `pytorch` | `test/distributed/pipelining/test_unflatten.py` | classes: `UnflattenTestsCPU` | 1 |
| `pytorch` | `test/distributed/pipelining/test_transformer.py` | classes: `TransformerTestsCPU` | 1 |
| `pytorch` | `test/distributed/test_backends.py` | classes: `TestMiscCollectiveUtilsCPU` | 2 |
| `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_spmd_types.py` | full file | 12 |
| `pytorch` | `test/distributed/_composable/test_composability/test_pp_composability.py` | full file | 4 |
| `pytorch` | `test/distributed/_composable/test_replicate_with_fsdp.py` | full file | 5 |
| `pytorch` | `test/distributed/checkpoint/e2e/test_fsdp_ep.py` | full file | 1 |
| `pytorch` | `test/distributed/fsdp/test_distributed_checkpoint.py` | full file | 1 |
| `pytorch` | `test/distributed/test_c10d_nccl.py` | full file | 210 |
| `pytorch` | `test/distributed/test_c10d_ops_nccl.py` | full file | 32 |

### `upstream_inductor` (21 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleCpu` | 200 |
| `pytorch` | `test/inductor/test_efficient_conv_bn_eval.py` | classes: `EfficientConvBNEvalCpuTests` | 2 |
| `pytorch` | `test/inductor/test_aot_inductor_package.py` | classes: `TestAOTInductorPackage_cpu`, `TestAOTInductorPackageCpp_cpu` | 14 |
| `pytorch` | `test/inductor/test_minifier_isolate.py` | classes: `MinifierIsolateTestsForCPU` | 1 |
| `pytorch` | `test/test_torch.py` | classes: `TestTorch` | 193 |
| `pytorch` | `test/inductor/test_binary_folding.py` | classes: `FreezingCpuTests` | 1 |
| `pytorch` | `test/inductor/test_decompose_mem_bound_mm.py` | classes: `TestDecomposeBmmCpuDynamicShape` | 7 |
| `pytorch` | `test/inductor/test_aot_inductor_custom_ops.py` | classes: `AOTInductorTestABICompatibleCpu` | 12 |
| `pytorch` | `test/inductor/test_inductor_freezing.py` | classes: `FreezingCpuTests` | 16 |
| `pytorch` | `test/inductor/test_provenance_tracing.py` | classes: `TestProvenanceTracingKernelContextCpu` | 17 |
| `pytorch` | `test/inductor/test_cpu_select_algorithm.py` | full file | 65 |
| `pytorch` | `test/inductor/test_cpu_repro.py` | full file | 316 |
| `pytorch` | `test/inductor/test_mps_basic.py` | full file | 58 |
| `pytorch` | `test/inductor/test_triton_cpu_backend.py` | full file | 0 |
| `pytorch` | `test/inductor/test_aot_inductor_utils.py` | full file | 0 |
| `pytorch` | `test/inductor/test_cpu_cpp_wrapper.py` | full file | 3 |
| `pytorch` | `test/inductor/test_helion_kernels.py` | full file | 2 |
| `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoCPU` | 1 |
| `pytorch` | `test/inductor/test_mkldnn_pattern_matcher.py` | classes: `TestPatternMatcherGenericCPU`, `TestDynamicPatternMatcherGenericCPU` | 14 |
| `pytorch` | `test/inductor/test_aot_inductor_arrayref.py` | full file | 8 |
| `pytorch` | `test/inductor/test_timm_emulate_precision_casts.py` | full file | 2 |

### `upstream_default` (238 files)

| Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---:|
| `pytorch` | `test/test_unary_ufuncs.py` | classes: `TestUnaryUfuncsCPU`, `TestUnaryUfuncsCpuOnlyCPU` | 72 |
| `pytorch` | `test/test_fx.py` | `-k "not xpu"` | 558 |
| `pytorch` | `test/test_modules.py` | `-k "not TestModuleXPU"` | 16 |
| `pytorch` | `test/test_dataloader.py` | full file | 126 |
| `pytorch` | `test/fx/test_graph_pickler.py` | full file | 46 |
| `pytorch` | `test/fx/test_z3_gradual_types.py` | full file | 80 |
| `pytorch` | `test/test_overrides.py` | full file | 72 |
| `pytorch` | `test/test_typing.py` | full file | 3 |
| `pytorch` | `test/test_reductions.py` | classes: `TestReductionsDeviceCPU`, `TestReductionsOnCPU` | 163 |
| `pytorch` | `test/export/test_sparse.py` | full file | 10 |
| `pytorch` | `test/test_multiprocessing_spawn.py` | full file | 12 |
| `pytorch` | `test/dynamo/test_lazy_constant.py` | full file | 68 |
| `pytorch` | `test/distributions/test_transforms.py` | full file | 12 |
| `pytorch` | `test/test_dispatch.py` | full file | 32 |
| `pytorch` | `test/dynamo/test_precompile_context.py` | full file | 3 |
| `pytorch` | `test/test_hub.py` | full file | 24 |
| `pytorch` | `test/functorch/test_vmap_registrations.py` | full file | 3 |
| `pytorch` | `test/test_throughput_benchmark.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_complex.py` | full file | 19 |
| `pytorch` | `test/dynamo/test_comptime.py` | full file | 13 |
| `pytorch` | `test/nn/test_pooling.py` | classes: `TestAvgPoolDeviceCPU`, `TestPoolingNNDeviceCPU` | 76 |
| `pytorch` | `test/export/test_unflatten_training_ir.py` | full file | 0 |
| `pytorch` | `test/dynamo/test_install_free_tensors.py` | full file | 25 |
| `pytorch` | `test/test_datapipe.py` | full file | 92 |
| `pytorch` | `test/dynamo/test_inline_and_install.py` | full file | 0 |
| `pytorch` | `test/fx/test_lazy_graph_module.py` | full file | 16 |
| `pytorch` | `test/lazy/test_step_closures.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_exc.py` | full file | 30 |
| `pytorch` | `test/dynamo/test_sequence_ops.py` | full file | 206 |
| `pytorch` | `test/profiler/test_python_tracer.py` | full file | 3 |
| `pytorch` | `test/backends/xeon/test_launch.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_fwd_loss_bwd.py` | full file | 68 |
| `pytorch` | `test/dynamo/test_iterators.py` | full file | 164 |
| `pytorch` | `test/dynamo/test_nb_operators.py` | full file | 162 |
| `pytorch` | `test/dynamo/test_nb_unary.py` | full file | 78 |
| `pytorch` | `test/dynamo/test_resume.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_sets.py` | full file | 123 |
| `pytorch` | `test/test_pytree.py` | full file | 68 |
| `pytorch` | `test/test_utils_config_module.py` | full file | 74 |
| `pytorch` | `test/test_indexing.py` | classes: `NumpyTestsDeviceCPU`, `TestIndexingDeviceCPU` | 100 |
| `pytorch` | `test/dynamo/test_comprehensions.py` | full file | 89 |
| `pytorch` | `test/dynamo/test_contains_protocol.py` | full file | 42 |
| `pytorch` | `test/dynamo/test_dynamic_spec.py` | full file | 106 |
| `pytorch` | `test/dynamo/test_generator.py` | full file | 124 |
| `pytorch` | `test/dynamo/test_graph_deduplication.py` | full file | 18 |
| `pytorch` | `test/dynamo/test_len_protocol.py` | full file | 110 |
| `pytorch` | `test/dynamo/test_nb_multiply.py` | full file | 70 |
| `pytorch` | `test/dynamo/test_nested_graph_breaks.py` | full file | 107 |
| `pytorch` | `test/functorch/test_codegen_backward_epilogue.py` | full file | 3 |
| `pytorch` | `test/functorch/test_codegen_backward_prologue.py` | full file | 2 |
| `pytorch` | `test/functorch/test_codegen_debug_assert.py` | full file | 3 |
| `pytorch` | `test/functorch/test_codegen_mutation_epilogue.py` | full file | 6 |
| `pytorch` | `test/functorch/test_codegen_output_alias.py` | full file | 20 |
| `pytorch` | `test/test_logging.py` | full file | 9 |
| `pytorch` | `test/test_openmp.py` | full file | 2 |
| `pytorch` | `test/nn/test_embedding.py` | classes: `TestEmbeddingNNDeviceTypeCPU` | 32 |
| `pytorch` | `test/dynamo/test_base_hop.py` | full file | 11 |
| `pytorch` | `test/dynamo/test_exceptions.py` | full file | 119 |
| `pytorch` | `test/dynamo/test_flat_apply.py` | full file | 10 |
| `pytorch` | `test/dynamo/test_global.py` | full file | 48 |
| `pytorch` | `test/dynamo/test_guard_exclusion.py` | full file | 10 |
| `pytorch` | `test/dynamo/test_id.py` | full file | 46 |
| `pytorch` | `test/dynamo/test_mapping_ops.py` | full file | 23 |
| `pytorch` | `test/dynamo/test_nb_and.py` | full file | 34 |
| `pytorch` | `test/dynamo/test_nb_bool.py` | full file | 44 |
| `pytorch` | `test/dynamo/test_nb_divmod.py` | full file | 15 |
| `pytorch` | `test/dynamo/test_nb_float.py` | full file | 30 |
| `pytorch` | `test/dynamo/test_nb_floordiv.py` | full file | 22 |
| `pytorch` | `test/dynamo/test_nb_index.py` | full file | 28 |
| `pytorch` | `test/dynamo/test_nb_power.py` | full file | 30 |
| `pytorch` | `test/dynamo/test_nb_shift.py` | full file | 49 |
| `pytorch` | `test/dynamo/test_nb_truediv.py` | full file | 23 |
| `pytorch` | `test/dynamo/test_pgo.py` | full file | 12 |
| `pytorch` | `test/dynamo/test_repr_protocol.py` | full file | 53 |
| `pytorch` | `test/dynamo/test_str_protocol.py` | full file | 55 |
| `pytorch` | `test/dynamo/test_subgraphs.py` | full file | 44 |
| `pytorch` | `test/dynamo/test_tp_hash.py` | full file | 91 |
| `pytorch` | `test/export/test_dynamic_spec_export.py` | full file | 50 |
| `pytorch` | `test/functorch/test_codegen_dedup.py` | full file | 3 |
| `pytorch` | `test/functorch/test_codegen_runtime_wrapper.py` | full file | 20 |
| `pytorch` | `test/functorch/test_subclass_codegen.py` | full file | 11 |
| `pytorch` | `test/optim/test_lrscheduler.py` | full file | 142 |
| `pytorch` | `test/test_file_check.py` | full file | 4 |
| `pytorch` | `test/test_mkl_verbose.py` | full file | 2 |
| `pytorch` | `test/test_mkldnn_verbose.py` | full file | 2 |
| `pytorch` | `test/test_package.py` | full file | 363 |
| `pytorch` | `test/test_quantization.py` | classes: `TestQNNPackOps` | 12 |
| `pytorch` | `test/test_weak.py` | full file | 39 |
| `pytorch` | `test/typing/test_python_operators.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_recompiles.py` | full file | 33 |
| `pytorch` | `test/nn/test_module_hooks.py` | full file | 44 |
| `pytorch` | `test/dynamo/test_buffers_override.py` | full file | 2 |
| `pytorch` | `test/dynamo/test_bytecode_debugger.py` | full file | 40 |
| `pytorch` | `test/dynamo/test_bytecode_utils.py` | full file | 23 |
| `pytorch` | `test/dynamo/test_call_protocol.py` | full file | 18 |
| `pytorch` | `test/dynamo/test_check_type_id.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_config.py` | full file | 9 |
| `pytorch` | `test/dynamo/test_contextvars.py` | full file | 24 |
| `pytorch` | `test/dynamo/test_deque_reconstruct.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_dynamo_profiler.py` | full file | 2 |
| `pytorch` | `test/dynamo/test_enum.py` | full file | 35 |
| `pytorch` | `test/dynamo/test_exception_contract.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_export_mutations.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_frame_init.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_fx_passes_pre_grad.py` | full file | 1 |
| `pytorch` | `test/dynamo/test_list.py` | full file | 72 |
| `pytorch` | `test/dynamo/test_nb_remainder.py` | full file | 24 |
| `pytorch` | `test/dynamo/test_nb_xor.py` | full file | 34 |
| `pytorch` | `test/dynamo/test_nops.py` | full file | 1 |
| `pytorch` | `test/dynamo/test_pre_dispatch.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_pycode.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_python_autograd.py` | full file | 5 |
| `pytorch` | `test/dynamo/test_reorder_logs.py` | full file | 15 |
| `pytorch` | `test/dynamo/test_skip_non_tensor.py` | full file | 8 |
| `pytorch` | `test/dynamo/test_sources.py` | full file | 3 |
| `pytorch` | `test/dynamo/test_tree_map.py` | full file | 41 |
| `pytorch` | `test/dynamo/test_unittest.py` | full file | 1 |
| `pytorch` | `test/dynamo/test_verify_correctness.py` | full file | 4 |
| `pytorch` | `test/dynamo/test_view.py` | full file | 6 |
| `pytorch` | `test/export/test_db.py` | full file | 2 |
| `pytorch` | `test/export/test_pass_infra.py` | full file | 5 |
| `pytorch` | `test/export/test_swap.py` | full file | 10 |
| `pytorch` | `test/export/test_tools.py` | full file | 2 |
| `pytorch` | `test/export/test_verifier.py` | full file | 10 |
| `pytorch` | `test/functorch/test_logging.py` | full file | 1 |
| `pytorch` | `test/package/test_package_script.py` | full file | 18 |
| `pytorch` | `test/test_futures.py` | full file | 23 |
| `pytorch` | `test/test_namedtuple_return_api.py` | full file | 3 |
| `pytorch` | `test/test_subclass.py` | full file | 10 |
| `pytorch` | `test/nn/test_load_state_dict.py` | full file | 14 |
| `pytorch` | `test/nn/test_pruning.py` | full file | 34 |
| `pytorch` | `test/custom_backend/test_custom_backend.py` | full file | 2 |
| `pytorch` | `test/test_ci_sanity_check_fail.py` | full file | 2 |
| `pytorch` | `test/test_autograd_fallback.py` | full file | 14 |
| `pytorch` | `test/test_native_functions.py` | full file | 11 |
| `pytorch` | `test/ao/sparsity/test_qlinear_packed_params.py` | full file | 3 |
| `pytorch` | `test/autograd/test_node_lifecycle.py` | full file | 47 |
| `pytorch` | `test/custom_operator/test_infer_schema_annotation.py` | full file | 7 |
| `pytorch` | `test/distributions/test_utils.py` | full file | 1 |
| `pytorch` | `test/dynamo/test_exitstack.py` | full file | 2 |
| `pytorch` | `test/dynamo/test_metrics_context.py` | full file | 10 |
| `pytorch` | `test/dynamo/test_polyfills.py` | full file | 14 |
| `pytorch` | `test/dynamo/test_tp_slots.py` | full file | 25 |
| `pytorch` | `test/export/test_dynamic_shapes.py` | full file | 2 |
| `pytorch` | `test/export/test_functionalized_assertions.py` | full file | 2 |
| `pytorch` | `test/export/test_lift_unlift.py` | full file | 6 |
| `pytorch` | `test/export/test_schema.py` | full file | 5 |
| `pytorch` | `test/export/test_tree_utils.py` | full file | 2 |
| `pytorch` | `test/export/test_upgrader.py` | full file | 6 |
| `pytorch` | `test/functorch/dim/test_getsetitem.py` | full file | 19 |
| `pytorch` | `test/functorch/test_ac_knapsack.py` | full file | 22 |
| `pytorch` | `test/functorch/test_ac_logging.py` | full file | 4 |
| `pytorch` | `test/functorch/test_parsing.py` | full file | 12 |
| `pytorch` | `test/functorch/test_rearrange.py` | full file | 12 |
| `pytorch` | `test/fx/test_dynamism.py` | full file | 5 |
| `pytorch` | `test/fx/test_fx_node_hook.py` | full file | 1 |
| `pytorch` | `test/fx/test_fx_split_node_finder.py` | full file | 0 |
| `pytorch` | `test/fx/test_fx_xform_observer.py` | full file | 4 |
| `pytorch` | `test/fx/test_net_min_base.py` | full file | 7 |
| `pytorch` | `test/fx/test_partitioner_order.py` | full file | 2 |
| `pytorch` | `test/higher_order_ops/test_debug_log.py` | full file | 5 |
| `pytorch` | `test/lazy/test_debug_util.py` | full file | 1 |
| `pytorch` | `test/lazy/test_extract_compiled_graph.py` | full file | 0 |
| `pytorch` | `test/lazy/test_functionalization.py` | full file | 2 |
| `pytorch` | `test/lazy/test_generator.py` | full file | 2 |
| `pytorch` | `test/lazy/test_meta_kernel.py` | full file | 3 |
| `pytorch` | `test/mobile/test_bytecode.py` | full file | 5 |
| `pytorch` | `test/mobile/test_upgrader_codegen.py` | full file | 1 |
| `pytorch` | `test/nn/attention/test_open_registry.py` | full file | 2 |
| `pytorch` | `test/optim/test_optim.py` | full file | 22 |
| `pytorch` | `test/optim/test_stateless.py` | full file | 7 |
| `pytorch` | `test/optim/test_swa_utils.py` | full file | 15 |
| `pytorch` | `test/package/test_dependency_api.py` | full file | 17 |
| `pytorch` | `test/package/test_dependency_hooks.py` | full file | 5 |
| `pytorch` | `test/package/test_digraph.py` | full file | 12 |
| `pytorch` | `test/package/test_directory_reader.py` | full file | 8 |
| `pytorch` | `test/package/test_glob_group.py` | full file | 14 |
| `pytorch` | `test/package/test_importer.py` | full file | 6 |
| `pytorch` | `test/package/test_load_bc_packages.py` | full file | 3 |
| `pytorch` | `test/package/test_mangling.py` | full file | 10 |
| `pytorch` | `test/package/test_package_fx.py` | full file | 7 |
| `pytorch` | `test/package/test_repackage.py` | full file | 1 |
| `pytorch` | `test/package/test_resources.py` | full file | 4 |
| `pytorch` | `test/profiler/test_record_function.py` | full file | 9 |
| `pytorch` | `test/quantization/core/test_top_level_apis.py` | full file | 4 |
| `pytorch` | `test/test_as_strided.py` | full file | 2 |
| `pytorch` | `test/test_autoload.py` | full file | 1 |
| `pytorch` | `test/test_determination.py` | full file | 14 |
| `pytorch` | `test/test_dynamic_spec_make_fx.py` | full file | 23 |
| `pytorch` | `test/test_function_schema.py` | full file | 15 |
| `pytorch` | `test/test_functional_optim.py` | full file | 4 |
| `pytorch` | `test/test_fx_graph_print.py` | full file | 9 |
| `pytorch` | `test/test_fx_passes.py` | full file | 13 |
| `pytorch` | `test/test_fx_reinplace_pass.py` | full file | 12 |
| `pytorch` | `test/test_inspect_utils.py` | full file | 11 |
| `pytorch` | `test/test_itt.py` | full file | 1 |
| `pytorch` | `test/test_license.py` | full file | 13 |
| `pytorch` | `test/test_module_tracker.py` | full file | 3 |
| `pytorch` | `test/test_monitor.py` | full file | 6 |
| `pytorch` | `test/test_per_overload_api.py` | full file | 5 |
| `pytorch` | `test/test_privateuseone_python_backend.py` | full file | 3 |
| `pytorch` | `test/test_pruning_op.py` | full file | 2 |
| `pytorch` | `test/test_rename_privateuse1_to_existing_device.py` | full file | 1 |
| `pytorch` | `test/test_set_default_mobile_cpu_allocator.py` | full file | 2 |
| `pytorch` | `test/test_tsan.py` | full file | 5 |
| `pytorch` | `test/test_type_info.py` | full file | 6 |
| `pytorch` | `test/test_utils_filelock.py` | full file | 2 |
| `pytorch` | `test/test_ao_sparsity.py` | classes: `TestBaseStructuredSparsifierCPU`, `TestFPGMPrunerCPU` | 5 |
| `pytorch` | `test/lazy/test_bindings.py` | full file | 1 |
| `pytorch` | `test/test_autocast.py` | classes: `TestAutocastCPU` | 10 |
| `pytorch` | `test/dynamo/test_model_output.py` | full file | 18 |
| `pytorch` | `test/export/test_nativert.py` | full file | 2 |
| `pytorch` | `test/test_ops_unbacked.py` | full file | 1 |
| `pytorch` | `test/custom_operator/test_custom_ops.py` | full file | 11 |
| `pytorch` | `test/test_bundled_images.py` | full file | 1 |
| `pytorch` | `test/dynamo/test_nb_int.py` | full file | 32 |
| `pytorch` | `test/nn/attention/test_fa3.py` | full file | 13 |
| `pytorch` | `test/profiler/test_cupti_pm_sampling.py` | full file | 15 |
| `pytorch` | `test/python_native/test_cutedsl_smoketest.py` | full file | 7 |
| `pytorch` | `test/quantization/core/experimental/test_adaround_eager.py` | full file | 2 |
| `pytorch` | `test/quantization/core/experimental/test_linear.py` | full file | 2 |
| `pytorch` | `test/quantization/core/experimental/test_nonuniform_observer.py` | full file | 6 |
| `pytorch` | `test/quantization/core/experimental/test_quantizer.py` | full file | 6 |
| `pytorch` | `test/test_model_exports_to_core_aten.py` | full file | 1 |
| `pytorch` | `test/test_torchfuzz_repros.py` | full file | 6 |
| `pytorch` | `test/dynamo/test_base_output.py` | full file | 6 |
| `pytorch` | `test/dynamo/test_einops.py` | full file | 6 |
| `pytorch` | `test/dynamo/test_torchrec.py` | full file | 3 |
| `pytorch` | `test/package/package_c/test_module.py` | full file | 0 |
| `pytorch` | `test/package/test_analyze.py` | full file | 1 |
| `pytorch` | `test/package/test_model.py` | full file | 2 |
| `pytorch` | `test/profiler/test_cupti_python.py` | full file | 9 |
| `pytorch` | `test/test_type_hints.py` | full file | 1 |
| `pytorch` | `test/test_xnnpack_integration.py` | full file | 4 |
| `pytorch` | `test/fx/test_future.py` | full file | 0 |
| `pytorch` | `test/package/package_a/test_all_leaf_modules_tracer.py` | full file | 0 |
| `pytorch` | `test/package/package_a/test_module.py` | full file | 0 |
| `pytorch` | `test/package/package_a/test_nn_module.py` | full file | 0 |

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

### Model Lists

#### `torchbench` (44 inference, 34 training)

- **Inference:** `detectron2_fasterrcnn_r_101_c4`, `detectron2_fasterrcnn_r_101_dc5`, `detectron2_fasterrcnn_r_101_fpn`, `detectron2_fasterrcnn_r_50_c4`, `detectron2_fasterrcnn_r_50_dc5`, `detectron2_fasterrcnn_r_50_fpn`, `detectron2_maskrcnn`, `detectron2_maskrcnn_r_101_c4`, `detectron2_maskrcnn_r_101_fpn`, `detectron2_maskrcnn_r_50_fpn`, `hf_Albert`, `hf_Bart`, `hf_Bert`, `hf_Bert_large`, `hf_BigBird`, `hf_DistilBert`, `hf_distil_whisper`, `hf_GPT2`, `hf_GPT2_large`, `hf_Longformer`, `hf_Reformer`, `hf_Roberta_base`, `hf_T5`, `hf_T5_base`, `hf_T5_generate`, `hf_T5_large`, `hf_Whisper`, `llava`, `mobilenet_v2_quantized_qat`, `moco`, `modded_nanogpt`, `pytorch_CycleGAN_and_pix2pix`, `resnet50_quantized_qat`, `stable_diffusion_text_encoder`, `stable_diffusion_unet`, `timm_efficientdet`, `timm_efficientnet`, `timm_nfnet`, `timm_regnet`, `timm_resnest`, `timm_vision_transformer`, `timm_vision_transformer_large`, `timm_vovnet`, `torchrec_dlrm`
- **Training:** `detectron2_maskrcnn`, `detectron2_maskrcnn_r_50_c4`, `hf_Albert`, `hf_Bart`, `hf_Bert`, `hf_Bert_large`, `hf_BigBird`, `hf_DistilBert`, `hf_distil_whisper`, `hf_GPT2`, `hf_GPT2_large`, `hf_Longformer`, `hf_Reformer`, `hf_Roberta_base`, `hf_T5`, `hf_T5_base`, `hf_T5_generate`, `hf_T5_large`, `hf_Whisper`, `llava`, `moco`, `modded_nanogpt`, `opacus_cifar10`, `pytorch_CycleGAN_and_pix2pix`, `sam`, `timm_efficientdet`, `timm_efficientnet`, `timm_nfnet`, `timm_regnet`, `timm_resnest`, `timm_vision_transformer`, `timm_vision_transformer_large`, `timm_vovnet`, `torchrec_dlrm`

#### `timm_models` (47 inference, 47 training)

- **Inference:** `botnet26t_256`, `cait_m36_384`, `coat_lite_mini`, `convit_base`, `convmixer_768_32`, `convnext_base`, `crossvit_9_240`, `cspdarknet53`, `dla102`, `dpn107`, `eca_botnext26ts_256`, `eca_halonext26ts`, `ese_vovnet19b_dw`, `fbnetc_100`, `fbnetv3_b`, `gernet_l`, `gluon_inception_v3`, `gmixer_24_224`, `gmlp_s16_224`, `hrnet_w18`, `jx_nest_base`, `lcnet_050`, `levit_128`, `mixer_b16_224`, `mixnet_l`, `mnasnet_100`, `pit_b_224`, `pnasnet5large`, `poolformer_m36`, `regnety_002`, `res2net101_26w_4s`, `res2net50_14w_8s`, `res2next50`, `resmlp_12_224`, `resnest101e`, `rexnet_100`, `sebotnet33ts_256`, `selecsls42b`, `spnasnet_100`, `swsl_resnext101_32x16d`, `tf_mixnet_l`, `tinynet_a`, `tnt_s_patch16_224`, `twins_pcpvt_base`, `vit_base_patch16_224`, `volo_d1_224`, `xcit_large_24_p8_224`
- **Training:** `botnet26t_256`, `cait_m36_384`, `coat_lite_mini`, `convit_base`, `convmixer_768_32`, `convnext_base`, `crossvit_9_240`, `cspdarknet53`, `dla102`, `dpn107`, `eca_botnext26ts_256`, `eca_halonext26ts`, `ese_vovnet19b_dw`, `fbnetc_100`, `fbnetv3_b`, `gernet_l`, `gluon_inception_v3`, `gmixer_24_224`, `gmlp_s16_224`, `hrnet_w18`, `jx_nest_base`, `lcnet_050`, `levit_128`, `mixer_b16_224`, `mixnet_l`, `mnasnet_100`, `pit_b_224`, `pnasnet5large`, `poolformer_m36`, `regnety_002`, `res2net101_26w_4s`, `res2net50_14w_8s`, `res2next50`, `resmlp_12_224`, `resnest101e`, `rexnet_100`, `sebotnet33ts_256`, `selecsls42b`, `spnasnet_100`, `swsl_resnext101_32x16d`, `tf_mixnet_l`, `tinynet_a`, `tnt_s_patch16_224`, `twins_pcpvt_base`, `vit_base_patch16_224`, `volo_d1_224`, `xcit_large_24_p8_224`

#### `huggingface` (23 inference, 28 training)

- **Inference:** `AlbertForQuestionAnswering`, `BartForConditionalGeneration`, `BertForQuestionAnswering`, `BlenderbotForConditionalGeneration`, `BlenderbotSmallForCausalLM`, `BlenderbotSmallForConditionalGeneration`, `DebertaV2ForMaskedLM`, `DebertaV2ForQuestionAnswering`, `DistilBertForQuestionAnswering`, `ElectraForQuestionAnswering`, `google/gemma-3-4b-it`, `GPTJForCausalLM`, `GPTJForQuestionAnswering`, `GPTNeoForCausalLM`, `GPTNeoForSequenceClassification`, `LayoutLMForSequenceClassification`, `MBartForConditionalGeneration`, `MegatronBertForQuestionAnswering`, `mistralai/Mistral-7B-Instruct-v0.3`, `MobileBertForQuestionAnswering`, `PegasusForConditionalGeneration`, `PLBartForConditionalGeneration`, `RobertaForQuestionAnswering`
- **Training:** `AlbertForQuestionAnswering`, `BartForConditionalGeneration`, `BertForQuestionAnswering`, `BlenderbotForConditionalGeneration`, `BlenderbotSmallForCausalLM`, `BlenderbotSmallForConditionalGeneration`, `DebertaV2ForMaskedLM`, `DebertaV2ForQuestionAnswering`, `DistilBertForQuestionAnswering`, `ElectraForQuestionAnswering`, `google/gemma-2-2b`, `google/gemma-3-4b-it`, `GPTJForCausalLM`, `GPTJForQuestionAnswering`, `GPTNeoForCausalLM`, `GPTNeoForSequenceClassification`, `LayoutLMForSequenceClassification`, `MBartForConditionalGeneration`, `MegatronBertForQuestionAnswering`, `meta-llama/Llama-3.2-1B`, `mistralai/Mistral-7B-Instruct-v0.3`, `MobileBertForQuestionAnswering`, `openai/whisper-tiny`, `PegasusForConditionalGeneration`, `PLBartForConditionalGeneration`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-0.6B`, `RobertaForQuestionAnswering`
