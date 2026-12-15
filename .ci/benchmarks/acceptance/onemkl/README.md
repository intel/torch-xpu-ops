# `onemkl` — oneMKL Acceptance Test Scope

Validates Intel oneAPI Math Kernel Library (oneMKL) GPU domains: DFT/FFT (`_fft_c2c`/`_fft_r2c`/`_fft_c2r`, STFT), LAPACK (`lu_factor`/`lu_solve`, `solve_triangular`, `orgqr`/`householder_product`), complex/vector BLAS (`complex64`/`complex128` GEMM, `dot`/`vdot`), and SPBLAS CSR/BSR/CSC sparse linear algebra.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 1 group(s), XPU-only | 11 files / ~3,922 cases | 20.6 min (0.34 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 20 inf + 15 trn = 70 tasks | 52.7 min (0.88 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 11 UT files + 70 E2E tasks | **73.3 min (1.22 h)** |

## How to Test

```bash
# Run full onemkl acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onemkl \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope onemkl --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `onemkl-dft-lapack-spblas` | 11 | 3,922 | 20.6 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `onemkl-dft-lapack-spblas` | `pytorch` | `test/test_sparse_csr.py` | classes: `TestSparseCSRDeviceXPU`, `TestSparseCompressedDeviceXPU`; `-k "float32 or float16 or bfloat16"` | 1,268 |
| `onemkl-dft-lapack-spblas` | `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`; `-k "fft or linalg_lu or solve_triangular or householder or vdot or dot"` | 147 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/test_spectral_ops_xpu.py` | full XPU file | 311 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/test_sparse_csr_xpu.py` | classes: `TestSparseCSRDeviceXPU`, `TestSparseCompressedDeviceXPU`; `-k "float32 or float16 or bfloat16"` | 1,271 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/test_ops_xpu.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "(test_compare_cpu or test_out_ or test_noncontiguous_samples or test_..."` | 755 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/xpu/extended/test_ops_xpu.py` | `-k "fft or stft or istft or linalg_lu or solve_triangular or householder ..."` | 120 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/regressions/test_fft_c2c_sycl_kernel.py` | full XPU file | 10 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/regressions/test_fft_out.py` | full XPU file | 10 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/regressions/test_fft_r2c_bf16.py` | full XPU file | 10 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/regressions/test_linalg.py` | full XPU file | 10 |
| `onemkl-dft-lapack-spblas` | `xpu_ops` | `test/regressions/test_triangular_solve_sparse.py` | full XPU file | 10 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 11 models | 9 models | 40 |
| `timm_models` | 3 models | 3 models | 12 |
| `huggingface` | 6 models | 3 models | 18 |
| **Total** | **20 models** | **15 models** | **70** |

### `torchbench` (11 inference, 9 training)

`Background_Matting` (inf+trn), `BERT_pytorch` (inf+trn), `demucs` (inf+trn), `dlrm` (inf+trn), `llama` (inf-only), `nanogpt` (inf+trn), `pyhpc_turbulent_kinetic_energy` (inf-only), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `speech_transformer` (inf+trn), `tts_angular` (inf+trn)

### `timm_models` (3 inference, 3 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `swin_base_patch4_window7_224` (inf+trn)

### `huggingface` (6 inference, 3 training)

`BertForMaskedLM` (inf+trn), `GoogleFnet` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `openai/whisper-tiny` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn)
