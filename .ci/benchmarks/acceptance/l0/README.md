# `l0` — Level Zero (l0) Acceptance Test Scope

Validates Level Zero loader and runtime APIs (`libze_loader`), immediate/regular command lists, XPU Command Graphs capture and replay, `zeVirtualMem`/`zePhysicalMem` `expandable_segments`, IPC multiprocessing & `MemPool` allocator (`test/test_xpu.py`, `test/test_xpu_expandable_segments.py`, `test/test_multiprocessing.py`), user streams, DLPack zero-copy interop, GPU trace hooks, and Sysman device queries.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 15 files / ~539 cases | 5.6 min (0.09 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 24 inf + 20 trn = 88 tasks | 67.4 min (1.12 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 15 UT files + 88 E2E tasks | **73.0 min (1.22 h)** |

## How to Test

```bash
# Run full l0 acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope l0 \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope l0 \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope l0 \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope l0 --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `l0-runtime` | 15 | 539 | 5.6 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `l0-runtime` | `pytorch` | `test/test_xpu.py` | full XPU file | 174 |
| `l0-runtime` | `pytorch` | `test/test_xpu_expandable_segments.py` | full XPU file | 100 |
| `l0-runtime` | `pytorch` | `test/test_multiprocessing.py` | `-k "TestMultiprocessingDeviceXPU or TestMultiprocessingAcceleratorXPU or ..."` | 7 |
| `l0-runtime` | `pytorch` | `test/test_dlpack.py` | classes: `TestTorchDlPackDeviceXPU` | 115 |
| `l0-runtime` | `pytorch` | `test/test_gpu_trace.py` | classes: `TestGpuTraceDeviceXPU` | 11 |
| `l0-runtime` | `pytorch` | `test/inductor/test_user_streams.py` | classes: `TestUserStreamCompile`, `TestAOTIUserStreams` | 43 |
| `l0-runtime` | `xpu_ops` | `test/xpu/dynamo/test_cudagraphs_xpu.py` | full XPU file | 8 |
| `l0-runtime` | `xpu_ops` | `test/xpu/dynamo/test_streams_xpu.py` | full XPU file | 25 |
| `l0-runtime` | `xpu_ops` | `test/xpu/dynamo/test_deviceguard_xpu.py` | full XPU file | 3 |
| `l0-runtime` | `xpu_ops` | `test/xpu/test_cuda_nvml_based_avail_xpu.py` | full XPU file | 3 |
| `l0-runtime` | `xpu_ops` | `test/xpu/test_utils_xpu.py` | classes: `TestDeviceUtilsXPU`, `TestDeviceLazyInitXPU`, `TestCheckpointDeviceTypeXPU` | 10 |
| `l0-runtime` | `xpu_ops` | `test/regressions/test_pin_memory.py` | full XPU file | 10 |
| `l0-runtime` | `xpu_ops` | `test/regressions/test_record_stream.py` | full XPU file | 10 |
| `l0-runtime` | `xpu_ops` | `test/regressions/test_copy.py` | full XPU file | 10 |
| `l0-runtime` | `xpu_ops` | `test/regressions/test_zero_xpu.py` | full XPU file | 10 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 14 models | 13 models | 54 |
| `timm_models` | 4 models | 4 models | 16 |
| `huggingface` | 6 models | 3 models | 18 |
| **Total** | **24 models** | **20 models** | **88** |

### `torchbench` (14 inference, 13 training)

`Background_Matting` (inf+trn), `BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `drq` (inf+trn), `llama` (inf-only), `maml_omniglot` (inf+trn), `microbench_unbacked_tolist_sum` (inf+trn), `nanogpt` (inf+trn), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `soft_actor_critic` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn)

### `timm_models` (4 inference, 4 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn)

### `huggingface` (6 inference, 3 training)

`BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn)
