# `oneccl` — oneCCL (XCCL) Acceptance Test Scope

Validates Intel oneAPI Collective Communications Library (oneCCL / `ProcessGroupXCCL` v2): collective primitives (`allreduce`, `allgather`, `reduce_scatter`, `alltoall`, `broadcast`), communicator split/coalescing, XPU Graph IPC handle caching, `XPUSymmetricMemory`, and distributed FSDP1/FSDP2, DTensor, Tensor Parallel, Pipeline Parallel, and ZeRO.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 20 files / ~788 cases | 31.7 min (0.53 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 16 inf + 13 trn = 58 tasks | 44.0 min (0.73 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 20 UT files + 58 E2E tasks | **75.8 min (1.26 h)** |

## How to Test

```bash
# Run full oneccl acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope oneccl --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `oneccl-xccl` | 20 | 788 | 31.7 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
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

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 7 models | 6 models | 26 |
| `timm_models` | 3 models | 3 models | 12 |
| `huggingface` | 6 models | 4 models | 20 |
| **Total** | **16 models** | **13 models** | **58** |

### `torchbench` (7 inference, 6 training)

`BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `llama` (inf-only), `nanogpt` (inf+trn), `resnet50` (inf+trn), `speech_transformer` (inf+trn), `torch_multimodal_clip` (inf+trn)

### `timm_models` (3 inference, 3 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `swin_base_patch4_window7_224` (inf+trn)

### `huggingface` (6 inference, 4 training)

`BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GPT2ForSequenceClassification` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn)
