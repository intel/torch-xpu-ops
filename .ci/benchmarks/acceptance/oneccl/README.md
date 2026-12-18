# `oneccl` — oneCCL (XCCL) Acceptance Test Scope

Validates Intel oneAPI Collective Communications Library (oneCCL / `ProcessGroupXCCL` v2) on multi-GPU XPU hosts (`>= 2` GPUs; budgeted on `4x Intel Arc Pro B60 GPUs` so 2-rank and 4-rank split/pipelining collectives execute without skipping): collective primitives (`allreduce`, `allgather`, `reduce_scatter`, `alltoall`, `broadcast`), communicator split/coalescing, multi-stream event dependencies, and distributed FSDP1/FSDP2, DTensor, Tensor Parallel, Pipeline Parallel, and ZeRO, plus E2E Inductor integration sanity.

## Budget & Coverage Overview (4x Intel Arc Pro B60 GPUs (`NUM_GPUS>=2` required for XCCL collectives))

| Dimension | Configuration | Volume | Est. 4-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 20 files / ~788 cases | 31.7 min (0.53 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 16 inf + 13 trn = 58 tasks | 11.0 min (0.18 h) |
| **Total Scope** | Fits within `<= 6.0 h` multi-GPU collective acceptance cap | 20 UT files + 58 E2E tasks | **42.7 min (0.71 h)** |

## How to Test

```bash
# Run full oneccl acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0,1,2,3 NUM_GPUS=4 python .ci/benchmarks/run_scope.py \
  --test-scope oneccl \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope oneccl --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 4-GPU Time |
|---|---:|---:|---:|
| `oneccl-xccl` | 20 | 788 | 31.7 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `oneccl-xccl` | `pytorch` | `test/distributed/test_c10d_logger.py` | full file | 2 |
| `oneccl-xccl` | `pytorch` | `test/distributed/test_c10d_functional_native.py` | full file | 49 |
| `oneccl-xccl` | `pytorch` | `test/distributed/test_functional_api.py` | full file | 35 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_comm.py` | full file | 59 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_mixed_precision.py` | full file | 28 |
| `oneccl-xccl` | `pytorch` | `test/distributed/_composable/fsdp/test_fully_shard_frozen.py` | full file | 5 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_comm.py` | full file | 14 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_comm_hooks.py` | full file | 28 |
| `oneccl-xccl` | `pytorch` | `test/distributed/fsdp/test_fsdp_exec_order.py` | full file | 8 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_stage.py` | full file | 33 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_schedule_multiproc.py` | full file | 57 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_backward.py` | full file | 13 |
| `oneccl-xccl` | `pytorch` | `test/distributed/pipelining/test_microbatch.py` | full file | 5 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/parallel/test_tp_examples.py` | full file | 22 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/parallel/test_parallelize_api.py` | full file | 31 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/test_math_ops.py` | full file | 218 |
| `oneccl-xccl` | `pytorch` | `test/distributed/tensor/test_matrix_ops.py` | full file | 44 |
| `oneccl-xccl` | `pytorch` | `test/distributed/optim/test_zero_redundancy_optimizer.py` | full file | 40 |
| `oneccl-xccl` | `xpu_ops` | `test/xpu/distributed/test_c10d_ops_xccl.py` | full file | 31 |
| `oneccl-xccl` | `xpu_ops` | `test/xpu/distributed/test_c10d_xccl.py` | full file | 66 |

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
