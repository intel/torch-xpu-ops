# `onednn` — oneDNN Acceptance Test Scope

Validates Intel oneDNN GPU primitives across eager ATen operators and TorchInductor `mkldnn` fusions, including convolutions, GEMM/`grouped_mm`, FP8 `scaled_mm`, INT8/INT4 weight-only quantized matmul, RNN/LSTM, oneDNN SDPA, graph freezing, and post-op epilogue fusions.

## Budget & Coverage Overview (1x Intel Arc Pro B60 GPU)

| Dimension | Configuration | Volume | Est. 1-GPU Time |
|---|---|---:|---:|
| **Unit Tests (`ut.yml`)** | 2 group(s), XPU-only | 31 files / ~8,897 cases | 111.8 min (1.86 h) |
| **E2E Benchmarks (`e2e.yaml`)** | `bfloat16` inference + `amp_fp16` training (`accuracy` & `performance`) | 59 inf + 49 trn = 216 tasks | 207.7 min (3.46 h) |
| **Total Scope** | Fits within `<= 6.0 h` single-GPU acceptance cap | 31 UT files + 216 E2E tasks | **319.4 min (5.32 h)** |

## How to Test

```bash
# Run full onednn acceptance scope (UT + E2E) and generate Markdown/HTML reports
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --pytorch-root /path/to/pytorch

# Run Unit Tests only
ZE_AFFINITY_MASK=0 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --target ut \
  --pytorch-root /path/to/pytorch

# Run E2E Benchmarks only (optionally filter with --suite / --scenario / --model-only)
ZE_AFFINITY_MASK=0 NUM_GPUS=1 python .ci/benchmarks/run_scope.py \
  --test-scope onednn \
  --target e2e \
  --pytorch-root /path/to/pytorch

# Dry-run to inspect resolved UT files and E2E tasks without executing
python .ci/benchmarks/run_scope.py --test-scope onednn --dry-run --pytorch-root /path/to/pytorch
```

Outputs are written to `scope_results/<scope>/` (`scope_summary.json`, `scope_summary.md`, and interactive `scope_report.html`).

## Unit Test Cases (`ut.yml`)

### Group Summary

| Group | Files | Est. Cases | Est. 1-GPU Time |
|---|---:|---:|---:|
| `onednn-eager` | 18 | 7,965 | 28.1 min |
| `onednn-inductor` | 13 | 932 | 83.7 min |

### Included UT Files & Case Selectors

| Group | Repo | Test File | Selected Classes / Filter | Est. Cases |
|---|---|---|---|---:|
| `onednn-eager` | `pytorch` | `test/xpu/test_conv.py` | full XPU file | 75 |
| `onednn-eager` | `pytorch` | `test/xpu/test_gemm.py` | full XPU file | 830 |
| `onednn-eager` | `pytorch` | `test/xpu/test_fusion.py` | full XPU file | 4 |
| `onednn-eager` | `pytorch` | `test/xpu/test_lstm.py` | full XPU file | 21 |
| `onednn-eager` | `pytorch` | `test/xpu/test_transformers.py` | full XPU file | 12 |
| `onednn-eager` | `pytorch` | `test/test_transformers.py` | `-k "onednn"` | 2,179 |
| `onednn-eager` | `pytorch` | `test/test_scaled_matmul_cuda.py` | full XPU file | 724 |
| `onednn-eager` | `pytorch` | `test/test_linalg.py` | classes: `TestGroupedMMXPU` | 381 |
| `onednn-eager` | `pytorch` | `test/functorch/test_vmap.py` | classes: `TestVmapBatchedGradientDeviceXPU`; `-k "sdpa"` | 5 |
| `onednn-eager` | `pytorch` | `test/nn/test_convolution.py` | classes: `TestConvolutionNNDeviceXPU` | 135 |
| `onednn-eager` | `pytorch` | `test/nn/test_multihead_attention.py` | classes: `TestMultiheadAttentionNNDeviceTypeXPU` | 12 |
| `onednn-eager` | `xpu_ops` | `test/xpu/test_matmul_cuda_xpu.py` | full XPU file | 31 |
| `onednn-eager` | `xpu_ops` | `test/xpu/extended/test_linalg_int_mm_xpu.py` | `-k "test__int4_mm or test_compile_int4_mm or test__int_mm_errors"` | 429 |
| `onednn-eager` | `xpu_ops` | `test/regressions/test_int4pack.py` | full XPU file | 10 |
| `onednn-eager` | `xpu_ops` | `test/regressions/test_conv_transpose_complex32.py` | full XPU file | 10 |
| `onednn-eager` | `xpu_ops` | `test/regressions/test_deform_conv.py` | full XPU file | 10 |
| `onednn-eager` | `xpu_ops` | `test/xpu/test_ops_xpu.py` | classes: `TestCommonXPU`, `TestCompositeComplianceXPU`; `-k "(test_compare_cpu or test_out_ or test_noncontiguous_samples or test_..."` | 3,036 |
| `onednn-eager` | `xpu_ops` | `test/xpu/test_nn_xpu.py` | classes: `TestNNDeviceTypeXPU`; `-k "conv or linear or bilinear or lstm or gru or rnn or attention"` | 61 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_mkldnn_pattern_matcher.py` | classes: `TestPatternMatcherGenericXPU`, `TestDynamicPatternMatcherGenericXPU` | 18 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_fp8.py` | `-k "TestFP8LoweringXPU or TestFP8TypesXPU or TestScaledMMNativeChoice"` | 283 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_efficient_conv_bn_eval.py` | classes: `EfficientConvBNEvalGpuTests` | 6 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_inductor_freezing.py` | classes: `FreezingGpuTests` | 25 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_binary_folding.py` | classes: `FreezingGpuTests` | 3 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_group_batch_fusion.py` | full XPU file | 100 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_select_algorithm.py` | full XPU file | 55 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_pad_mm.py` | classes: `PadMMTest` | 20 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_decompose_mem_bound_mm.py` | classes: `TestDecomposeMemMM`, `TestDecomposeAddmmScalarsXPU` | 41 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_max_autotune.py` | classes: `TestMaxAutotune`, `TestPrologueFusion`; `-k "addmm or bmm or mm or conv or linear or gemm or layout"` | 122 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_torchinductor.py` | classes: `GPUTests`; `-k "(conv or mm or linear or baddbmm or bmm or mkldnn or freezing) and no..."` | 182 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_torchinductor_opinfo.py` | classes: `TestInductorOpInfoXPU`; `-k "(conv or mm or bmm or matmul or linear or bilinear or tensordot or ei..."` | 36 |
| `onednn-inductor` | `pytorch` | `test/inductor/test_aot_inductor.py` | classes: `AOTInductorTestABICompatibleGpu`; `-k "conv or mm or linear or bmm or freezing or max_autotune"` | 41 |

## E2E Benchmark Cases (`e2e.yaml`)

| Suite | Inference (`bfloat16`) | Training (`amp_fp16`) | Tasks (`accuracy` + `performance`) |
|---|---:|---:|---:|
| `torchbench` | 28 models | 23 models | 102 |
| `timm_models` | 14 models | 13 models | 54 |
| `huggingface` | 17 models | 13 models | 60 |
| **Total** | **59 models** | **49 models** | **216** |

### `torchbench` (28 inference, 23 training)

`Background_Matting` (inf+trn), `BERT_pytorch` (inf+trn), `cm3leon_generate` (inf-only), `dcgan` (inf+trn), `demucs` (inf-only), `densenet121` (inf+trn), `dlrm` (inf+trn), `doctr_det_predictor` (inf-only), `doctr_reco_predictor` (inf-only), `LearningToPaint` (inf+trn), `llama` (inf-only), `mobilenet_v3_large` (inf+trn), `moondream` (inf-only), `nanogpt` (inf+trn), `nvidia_deeprecommender` (inf+trn), `pytorch_stargan` (inf+trn), `pytorch_unet` (inf+trn), `resnet50` (inf+trn), `resnext50_32x4d` (inf+trn), `sam` (inf-only), `shufflenet_v2_x1_0` (inf+trn), `speech_transformer` (inf+trn), `Super_SloMo` (inf+trn), `torch_multimodal_clip` (inf+trn), `tts_angular` (inf+trn), `vgg16` (inf+trn), `vision_maskrcnn` (inf+trn), `yolov3` (inf+trn), `mobilenet_v2_quantized_qat` (trn-only), `resnet50_quantized_qat` (trn-only)

### `timm_models` (14 inference, 13 training)

`beit_base_patch16_224` (inf+trn), `convnextv2_nano.fcmae_ft_in22k_in1k` (inf+trn), `dm_nfnet_f0` (inf+trn), `ghostnet_100` (inf+trn), `inception_v3` (inf+trn), `mobilenetv3_large_100` (inf+trn), `mobilevit_s` (inf+trn), `nfnet_l0` (inf+trn), `repvgg_a2` (inf+trn), `swin_base_patch4_window7_224` (inf+trn), `tf_efficientnet_b0` (inf+trn), `visformer_small` (inf+trn), `vit_base_patch14_dinov2.lvd142m` (inf-only), `vit_base_patch16_siglip_256` (inf+trn)

### `huggingface` (17 inference, 13 training)

`AllenaiLongformerBase` (inf+trn), `BartForCausalLM` (inf+trn), `BertForMaskedLM` (inf+trn), `GPT2ForSequenceClassification` (inf+trn), `M2M100ForConditionalGeneration` (inf+trn), `meta-llama/Llama-3.2-1B` (inf-only), `MobileBertForMaskedLM` (inf+trn), `MT5ForConditionalGeneration` (inf+trn), `openai/whisper-tiny` (inf-only), `PegasusForCausalLM` (inf+trn), `Qwen/Qwen3.5-0.8B` (inf-only), `Qwen/Qwen3-0.6B` (inf-only), `T5ForConditionalGeneration` (inf+trn), `TrOCRForCausalLM` (inf+trn), `XGLMForCausalLM` (inf+trn), `XLNetLMHeadModel` (inf+trn), `YituTechConvBert` (inf+trn)
