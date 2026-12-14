# `driver` — Driver (neo + igc + l0) Acceptance Test Scope

Overall GPU Driver acceptance scope formed as the exact deduplicated union of `neo` (Compute Runtime UMD), `igc` (Intel Graphics Compiler), and `l0` (Level Zero Runtime & Loader).

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 3 group(s), XPU-only | 35 files / ~2,198 cases | 74.7 min (1.25 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 36 inf + 29 trn = 130 tasks | 106.2 min (1.77 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 35 UT files + 130 E2E tasks | **180.9 min (3.01 h)** |

## How to Test

```bash
# Run full driver acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope driver \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope driver --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_logs/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 15 | 844 | 10.1 min |
| `igc-codegen` | 15 | 1,174 | 62.4 min |
| `l0-runtime` | 5 | 180 | 2.2 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `neo-umd` | `pytorch` | `test/test_xpu.py` | full XPU file | 174 |
| `neo-umd` | `pytorch` | `test/test_xpu_expandable_segments.py` | full XPU file | 100 |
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
| `igc-codegen` | `xpu_ops` | `test/regressions/test_assert_async.py` | full XPU file | 10 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_bessel.py` | full XPU file | 2 |
| `igc-codegen` | `xpu_ops` | `test/regressions/test_maximum_minimum_signed_zero.py` | full XPU file | 4 |
| `l0-runtime` | `pytorch` | `test/test_dlpack.py` | classes: `TestTorchDlPackDeviceXPU` | 115 |
| `l0-runtime` | `pytorch` | `test/test_gpu_trace.py` | classes: `TestGpuTraceDeviceXPU` | 11 |
| `l0-runtime` | `pytorch` | `test/inductor/test_user_streams.py` | classes: `TestUserStreamCompile`, `TestAOTIUserStreams` | 43 |
| `l0-runtime` | `xpu_ops` | `test/xpu/dynamo/test_cudagraphs_xpu.py` | full XPU file | 8 |
| `l0-runtime` | `xpu_ops` | `test/xpu/test_cuda_nvml_based_avail_xpu.py` | full XPU file | 3 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 21 models | 17 models | 76 |
| `timm_models` | 6 models | 6 models | 24 |
| `huggingface` | 9 models | 6 models | 30 |
| **Total** | **36 models** | **29 models** | **130** |

### `torchbench` (21 inference, 17 training)

`Background_Matting` (inf+trn), `basic_gnn_edgecnn` (inf+trn), `BERT_pytorch` (inf+trn), `demucs` (inf+trn), `dlrm` (inf+trn), `drq` (inf+trn), `llama` (inf-only), `maml_omniglot` (inf+trn), `microbench_unbacked_tolist_sum` (inf+trn), `moondream` (inf-only), `nanogpt` (inf+trn), `pyhpc_turbulent_kinetic_energy` (inf-only), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `sam` (inf-only), `soft_actor_critic` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn), `tts_angular` (inf+trn), `yolov3` (inf+trn)

### `timm_models` (6 inference, 6 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `dm_nfnet_f0` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `vit_base_patch14_dinov2.lvd142m` (inf+trn)

### `huggingface` (9 inference, 6 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GoogleFnet` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn), `XLNetLMHeadModel` (inf+trn)
