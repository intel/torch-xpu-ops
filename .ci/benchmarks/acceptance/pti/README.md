# `pti` — PTI (Profiling Tools Interface) Acceptance Test Scope

Validates Intel oneAPI Profiling Tools Interface (`libpti_view` / `ze_tracer`) and PyTorch XPUPTI/Kineto integration on 1x Intel Arc Pro B60 GPU: kernel & runtime activity tracing, SYCL Graph correlation IDs, `MetricsScope` collection, memory profiler timelines, execution trace, SYCL kernel demangling in profiler trees, and C++ thread profiling (multi-GPU distributed XCCL profiling runs in the multi-GPU `omix` and `p0` scopes), plus E2E Inductor integration sanity.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 11 files / ~121 cases | 3.3 min (0.05 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 19 inf + 15 trn = 68 tasks | 53.1 min (0.89 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 11 UT files + 68 E2E tasks | **56.4 min (0.94 h)** |

## How to Test

```bash
# Run full pti acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope pti \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope pti \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope pti \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope pti --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `pti-profiling` | 11 | 121 | 3.3 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_profiler.py` | full file | 8 |
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_scope_profiler.py` | full file | 1 |
| `pti-profiling` | `pytorch` | `test/profiler/test_execution_trace.py` | classes: `TestExecutionTraceXPU` | 9 |
| `pti-profiling` | `pytorch` | `test/profiler/test_memory_profiler.py` | classes: `TestMemoryProfilerTimelineXPU` | 1 |
| `pti-profiling` | `pytorch` | `test/profiler/test_profiler_tree.py` | classes: `TestProfilerTreeXPU` | 6 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_issue_reproducers.py` | full file | 5 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_rn50_profiling.py` | full file | 3 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_profiler_correctness.py` | full file | 14 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_cpp_thread_xpu.py` | classes: `CppThreadTestXPU` | 3 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_profiler_use_cases.py` | full file | 4 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_profiler_xpu.py` | excludes `test_source_multithreaded` | 67 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 9 models | 8 models | 34 |
| `timm_models` | 4 models | 4 models | 16 |
| `huggingface` | 6 models | 3 models | 18 |
| **Total** | **19 models** | **15 models** | **68** |

### `torchbench` (9 inference, 8 training)

`BERT_pytorch` (inf+trn), `dlrm` (inf+trn), `llama` (inf-only), `microbench_unbacked_tolist_sum` (inf+trn), `nanogpt` (inf+trn), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `speech_transformer` (inf+trn), `torch_multimodal_clip` (inf+trn)

### `timm_models` (4 inference, 4 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `mobilevit_s` (inf+trn), `swin_base_patch4_window7_224` (inf+trn)

### `huggingface` (6 inference, 3 training)

`BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn)
