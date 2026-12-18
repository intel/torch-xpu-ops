# `pti` — PTI (Profiling Tools Interface) Acceptance Test Scope

Defines **what to test** to qualify Intel oneAPI Profiling Tools Interface (`pti-gpu` / `libpti_view` `ptiView` API) and PyTorch Kineto `XPUPTI` integration on 1x Intel Arc Pro B60 GPU (`<= 6.0 h` budget): kernel, memcpy/memset, and runtime (`urEnqueue*` / Level Zero) activity tracing, `ac2g` async CPU-to-GPU correlation flows, SYCL/XPU Command Graph correlation IDs, overlapping multi-stream kernel timing, `MetricsScope` hardware telemetry (`test_xpu_scope_profiler.py`), SYCL kernel demangling in profiler trees, and C++ thread profiling, plus native C++ `libkineto` `XPUPTI` GTest targets and representative E2E Inductor/Triton workloads.

> **Scope Boundary (`pti-gpu` / `XPUPTI` vs. general `torch.profiler`)**: Pure host-side or PTI-independent profiler features (such as `test_memory_profiler.py`, `test_kineto.py` daemon init, `test_trace_validator.py` CPU autograd sequence IDs, and `test_execution_trace.py` host execution-trace observer) are intentionally excluded here and covered in PyTorch `p0`. Multi-GPU distributed XCCL profiling runs on multi-GPU runners in `p0`.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Python Unit Tests (`ut.yml`)** | 1 group (`pti-profiling`), XPU-only (`pytorch` + `xpu_ops`) | 10 files / ~85 cases | 2.7 min (0.05 h) |
| **Native C++ GTests (Scope Target)** | `pytorch/torch/csrc/profiler/kineto/libkineto/test/xpupti/` (`BUILD_TEST=1`) | 5 GTest binaries | < 1.0 min (< 0.02 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`; `--export-profiler-trace` applies to `performance` runs) | 19 inf + 15 trn = 68 tasks | 53.1 min (0.89 h unprofiled; ~2.0–2.5 h with `--export-profiler-trace`) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 10 Python UT files + 5 C++ GTests + 68 E2E tasks | **55.8 min (0.93 h current; ~2.1–2.6 h with full trace export)** |

## How to Test

```bash
# Run full pti acceptance scope (Python UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py   --test-scope pti   --pytorch-root /path/to/pytorch

# Run Python Unit Tests only
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py   --test-scope pti   --target ut   --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py   --test-scope pti   --target e2e   --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope pti --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `pti-profiling` | 10 | 85 | 2.7 min |

### Included Python UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_profiler.py` | full file | 8 |
| `pti-profiling` | `pytorch` | `test/profiler/test_xpu_scope_profiler.py` | full file (requires `observation_paranoid=0` / `perf_stream_paranoid=0` for hardware metrics) | 2 |
| `pti-profiling` | `pytorch` | `test/profiler/test_profiler_tree.py` | classes: `TestProfilerTreeXPU` | 2 |
| `pti-profiling` | `pytorch` | `test/profiler/test_cpp_thread.py` | classes: `CppThreadTestXPU` | 3 |
| `pti-profiling` | `pytorch` | `test/profiler/test_profiler.py` | classes: `TestProfilerDeviceXPU`, `TestProfilerDeviceStoppedXPU`, `TestProfilerEventsParityDeviceXPU`, `TestPythonChromeTraceExportXPU`, `TestExperimentalUtilsDeviceXPU` | 46 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_issue_reproducers.py` | methods: `TestProfilingIssueReproducers::test_missing_gpu_kernel_time`, `TestProfilingIssueReproducers::test_time_precision` | 2 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_for_overlapping_kernels.py` | full file | 1 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_rn50_profiling.py` | full file | 3 |
| `pti-profiling` | `xpu_ops` | `test/profiling/test_profiler_correctness.py` | full file | 14 |
| `pti-profiling` | `xpu_ops` | `test/xpu/profiler/test_profiler_use_cases.py` | full file | 4 |

## Native C++ `XPUPTI` GTests & Runner Enablement Roadmap

Because this scope defines the complete set of validations required for `pti-gpu` / `XPUPTI` acceptance, items that require follow-up CI/runner plumbing beyond `pytest` / default `run_benchmarks` flags are recorded below and tracked for incremental enablement:

1. **Native C++ `libkineto` `XPUPTI` Unit Tests (`pytorch/torch/csrc/profiler/kineto/libkineto/test/xpupti/`)**:
   - Built into `<pytorch_build>/bin/kineto/` when PyTorch is configured with `BUILD_TEST=1` (`KINETO_BUILD_TESTS=ON`):
     - `XpuptiActivityHandlersTest` — host-side PTI activity record conversion & handler unit tests
     - `XpuptiActivityTypeMaskTest` — activity type bitmask mapping & filtering unit tests
     - `XpuptiScopeProfilerConfigTest` — `XPUPTI` `MetricsScope` configuration parsing unit tests
     - `XpuptiProfilerTest` — SYCL device kernel/memcpy `ptiView` end-to-end activity tracing (`libxpupti_compute.so`)
     - `XpuptiScopeProfilerTest` — hardware metric scope collection on SYCL kernels (`ZET_ENABLE_METRICS=1` for PTI `< 1.2`)
   - *Follow-up enablement*: Build/ship `<pytorch_build>/bin/kineto/Xpupti*Test` (plus `libxpupti_compute.so`) in the acceptance test image and invoke via CTest/GTest JUnit XML (`--gtest_output=xml:...`) in `run_scope.py`.
2. **Kernel Telemetry Sysctl for `scope_profiler` (`test_xpu_scope_profiler.py` & `XpuptiScopeProfilerTest`)**:
   - Hardware OA/EU metric collection requires `/proc/sys/dev/xe/observation_paranoid=0` (Xe KMD) or `/proc/sys/dev/i915/perf_stream_paranoid=0` (i915 KMD) on the runner host; otherwise `test_scope_profiler` skips hardware counter assertions.
   - *Follow-up enablement*: Configure `dev.xe.observation_paranoid=0` (or `dev.i915.perf_stream_paranoid=0`) on acceptance runners so `scope_profiler` tests execute unskipped.
3. **Profiler Trace Export in E2E Benchmarks (`e2e.yaml`)**:
   - The 19 inference and 15 training models below define the representative Inductor/Triton workload set to exercise `XPUPTI` under real model compilation and execution (`--export-profiler-trace` in TorchBench/Dynamo benchmarks).
   - **Scenario note (`performance` vs. `accuracy`)**: In `pytorch/benchmarks/dynamo/common.py`, `--export-profiler-trace` is only hooked into `performance` (`latency_experiment` and `speedup_experiment`, which execute a separate post-timing `maybe_profile` pass to export `<trace>_<model>.json` without polluting wall-clock latency measurements); `accuracy` (`check_accuracy`) has no profiler integration and serves only as model compilation/execution sanity.
   - *Follow-up enablement*: Plumb an optional profiler-trace flag (e.g., `--export-profiler-trace`) through `run_benchmarks` for `--test-scope pti` (leaving `omix` / `p0` unprofiled so general E2E latency baselines are unaffected). Even with ~2–3x profiler overhead on the `performance` pass, the 68 tasks stay around ~2.0–2.5 h, well inside the `<= 6.0 h` single-GPU cap.
4. **Additional Model-Level Profiling Checks (Optional)**:
   - `xpu_ops` `test/profiling/test_llama_profiling.py` (currently in `p1` due to extra `transformers>=5.19` / model-cache dependency) can be promoted into `pti` once runner image dependencies are pre-cached.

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
