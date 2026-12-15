# `neo` — NEO (Compute Runtime UMD) Acceptance Test Scope

Validates Intel Graphics Compute Runtime (NEO UMD) command-queue/command-list batching and recycling, BCS/CCS copy-engine host/device transfers and alignment, USM virtual-memory, `expandable_segments`, and IPC multiprocessing residency (`test/test_xpu.py`, `test/test_xpu_expandable_segments.py`, `test/test_multiprocessing.py`), stream/event synchronization, and Inductor memory planning.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 16 files / ~851 cases | 10.2 min (0.17 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 26 inf + 21 trn = 94 tasks | 78.5 min (1.31 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 16 UT files + 94 E2E tasks | **88.7 min (1.48 h)** |

## How to Test

```bash
# Run full neo acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope neo \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope neo --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `neo-umd` | 16 | 851 | 10.2 min |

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

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 14 models | 12 models | 52 |
| `timm_models` | 5 models | 5 models | 20 |
| `huggingface` | 7 models | 4 models | 22 |
| **Total** | **26 models** | **21 models** | **94** |

### `torchbench` (14 inference, 12 training)

`Background_Matting` (inf+trn), `basic_gnn_edgecnn` (inf+trn), `BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `drq` (inf+trn), `llama` (inf-only), `microbench_unbacked_tolist_sum` (inf+trn), `moondream` (inf-only), `nanogpt` (inf+trn), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `soft_actor_critic` (inf+trn), `Super_SloMo` (inf+trn), `yolov3` (inf+trn)

### `timm_models` (5 inference, 5 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `dm_nfnet_f0` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn)

### `huggingface` (7 inference, 4 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn)
