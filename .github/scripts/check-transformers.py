import argparse
import sys

# Known test failures for Linux Transformers Test on XPU.
# Each listed test can carry metadata in the following format:
#   failing_cases = {
#     'test_class': {
#       'test_name': {
#         'flaky': True,
#         'cuda': "passed",  # or "failed", or "skipped"
#         'link': "https://github.com/org/project/issues/xxxx",
#       }
#     }
#   }
# Use {} or None if no extra metadata is needed.
failing_cases = {
    'tests.generation.test_logits_process.LogitsProcessorTest': {
        # XPU Philox PRNG sequence differs from hardcoded seed/tolerance expectations in v4.51.3
        'test_watermarking_processor': { 'cuda': 'passed' },
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_0': { 'flaky': True, 'cuda': 'passed' },
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_1': { 'flaky': True, 'cuda': 'passed' },
        'test_synthidtext_watermark_processor_distributional_convergence_0': { 'flaky': True, 'cuda': 'passed' },
        'test_synthidtext_watermark_processor_distributional_convergence_1': { 'flaky': True, 'cuda': 'passed' },
        'test_synthidtext_watermark_processor_distributional_convergence_2': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.generation.test_stopping_criteria.StoppingCriteriaTestCase': {
        # MaxTimeCriteria(max_time=0.1) is wall-clock sensitive under multi-worker load
        'test_list_criteria': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.generation.test_utils.GenerationIntegrationTests': {
        'test_assisted_decoding_encoder_decoder_shared_encoder': { 'cuda': 'failed' },
        'test_assisted_decoding_num_assistant_tokens_heuristic_schedule': { 'cuda': 'failed' },
        'test_assisted_generation_early_exit': { 'cuda': 'failed' },
        'test_custom_logits_processor': { 'cuda': 'failed' },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/fc8764c9a618add64c33e83720f974750bcd0978
        'test_custom_stopping_criteria_overload_error': {},
        'test_default_max_length_warning': { 'cuda': 'failed' },
        # v4.49.0+ (regression)
        # https://github.com/huggingface/transformers/commit/365fecb4d0b6c87f20b93561e11c3d4c77938012
        'test_eos_token_id_int_and_list_beam_search': { 'cuda': 'failed' },
        'test_eos_token_id_int_and_list_top_k_top_sampling': { 'cuda': 'failed' },
        'test_generate_compile_fullgraph_tiny': { 'cuda': 'failed' },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/55493f13906acaa6fc1b90601098c50c3d0cb6a5
        'test_generate_encoder_outputs_attention_mask': {},
        # v4.49.0+ (regression)
        # https://github.com/huggingface/transformers/commit/da334bcfa8ff7feb85138ce90ca7340e4fc6e704
        'test_generate_input_features_as_encoder_kwarg': { 'cuda': 'failed' },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/55493f13906acaa6fc1b90601098c50c3d0cb6a5
        'test_generate_input_ids_as_encoder_kwarg': {},
        'test_max_new_tokens_encoder_decoder': { 'cuda': 'failed' },
        # First-call XPU kernel compilation latency can exceed the strict 0.15s wall-clock bound
        'test_max_time': { 'flaky': True, 'cuda': 'passed' },
        'test_min_length_if_input_embeds': { 'cuda': 'passed' },
        'test_model_kwarg_assisted_decoding_decoder_only': { 'cuda': 'failed' },
        'test_model_kwarg_assisted_decoding_encoder_decoder': { 'cuda': 'failed' },
        'test_model_kwarg_encoder_signature_filtering': { 'cuda': 'failed' },
        'test_prepare_inputs_for_generation_decoder_llm': { 'cuda': 'failed' },
        'test_stop_sequence_stopping_criteria': { 'cuda': 'failed' },
    },
    'tests.generation.test_utils.UtilsFunctionsTest': {
        # v4.51.0 (new test)
        # https://github.com/huggingface/transformers/commit/6f5dc9c82efd347bcc1941da64739d269e741771
        'test_cache_dependant_input_preparation_exporting': {},
    },
    # Upstream hf-internal-testing/fixtures_ade20k dataset schema dropped 'file' column -> KeyError: 'file'
    'tests.models.beit.test_image_processing_beit.BeitImageProcessingTest': {
        'test_call_numpy': { 'cuda': 'failed' },
        'test_call_pil': { 'cuda': 'failed' },
        'test_call_pytorch': { 'cuda': 'failed' },
        'test_call_segmentation_maps': { 'cuda': 'failed' },
        'test_reduce_labels': { 'cuda': 'failed' },
    },
    # sentencepiece >=0.2.1 raises ValueError instead of TypeError on Load(None)
    'tests.models.bert.test_tokenization_bert.BertTokenizationTest': {
        'test_tokenizer_mismatch_warning': { 'cuda': 'failed' },
    },
    'tests.models.blip.test_image_processing_blip.BlipImageProcessingTestFourChannels': {
        'test_fast_is_faster_than_slow': { 'flaky': True },
    },
    'tests.models.detr.test_image_processing_detr.DetrImageProcessingTest': {
        'test_fast_is_faster_than_slow': { 'flaky': True },
    },
    'tests.models.dpt.test_image_processing_dpt.DPTImageProcessingTest': {
        'test_call_numpy': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pil': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pytorch': { 'flaky': True, 'cuda': 'failed' },
        'test_call_segmentation_maps': { 'cuda': 'failed' },
        'test_reduce_labels': { 'cuda': 'failed' },
    },
    'tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTest': {
        'test_batching_equivalence': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.models.encoder_decoder.test_modeling_encoder_decoder.BartEncoderDecoderModelTest': {
        'test_save_and_load_from_pretrained': { 'flaky': True },
    },
    'tests.models.git.test_modeling_git.GitModelTest': {
        'test_generate_continue_from_past_key_values': { 'flaky': True, 'cuda': 'passed' },
    },
    # torchvision >=0.30 fast resize rounding differs slightly from PIL slow processor (0.0021 vs 0.001)
    'tests.models.got_ocr2.test_image_processing_got_ocr2.GotOcr2ProcessingTest': {
        'test_slow_fast_equivalence_crop_to_patches': { 'flaky': True, 'cuda': 'failed' },
    },
    'tests.models.informer.test_modeling_informer.InformerModelTest': {
        # v4.51.0 (regression)
        # https://github.com/huggingface/transformers/commit/f304318f5ffa530a4948aed552d3405708163b52
        'test_encoder_decoder_model_standalone': {},
    },
    # v4.51.0 (new tests)
    # https://github.com/huggingface/transformers/commit/25b7f272347a93d6fb73cad126f6f6dc88e8ce89
    'tests.models.llama4.test_image_processing_llama4.Llama4ImageProcessingTest': {
        'test_image_processor_save_load_with_autoimageprocessor': {},
    },
    # v4.51.0 (new tests)
    # https://github.com/huggingface/transformers/commit/25b7f272347a93d6fb73cad126f6f6dc88e8ce89
    'tests.models.llama4.test_processor_llama4.Llama4ProcessorTest': {
        'test_image_chat_template_accepts_processing_kwargs': {},
        'test_image_processor_defaults_preserved_by_image_kwargs': {},
        'test_kwargs_overrides_default_image_processor_kwargs': {},
        'test_kwargs_overrides_default_tokenizer_kwargs': {},
        'test_structured_kwargs_nested': {},
        'test_structured_kwargs_nested_from_dict': {},
        'test_tokenizer_defaults_preserved_by_kwargs': {},
        'test_unstructured_kwargs': {},
        'test_unstructured_kwargs_batched': {},
    },
    # v4.51.0 (new test)
    # https://github.com/huggingface/transformers/commit/90e2df5d5544e3624ce711a28717204b7779c2d7
    'tests.models.mllama.test_modeling_mllama.MllamaForConditionalGenerationModelTest': {
        'test_resize_embeddings_results_in_successful_loss': {},
    },
    'tests.models.mobilevit.test_image_processing_mobilevit.MobileViTImageProcessingTest': {
        'test_call_numpy': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pil': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pytorch': { 'flaky': True, 'cuda': 'failed' },
        'test_call_segmentation_maps': { 'cuda': 'failed' },
        'test_reduce_labels': { 'flaky': True, 'cuda': 'failed' },
    },
    # Upstream hf-internal-testing/fixtures_docvqa removed nougat_pdf.png (HTTP 404 EntryNotFoundError)
    'tests.models.nougat.test_image_processing_nougat.NougatImageProcessingTest': {
        'test_crop_margin_equality_cv2_python': { 'cuda': 'failed' },
        'test_expected_output': { 'cuda': 'failed' },
    },
    'tests.models.pix2struct.test_modeling_pix2struct.Pix2StructModelTest': {
        'test_new_cache_format_0': { 'cuda': 'passed' },
        'test_new_cache_format_1': { 'cuda': 'passed' },
        'test_new_cache_format_2': { 'cuda': 'passed' },
    },
    # torchvision >=0.30 fast bilinear resize rounding differs slightly from PIL slow processor
    'tests.models.pixtral.test_image_processing_pixtral.PixtralImageProcessingTest': {
        'test_slow_fast_equivalence_batched': { 'flaky': True, 'cuda': 'failed' },
    },
    'tests.models.qwen2_vl.test_image_processing_qwen2_vl.Qwen2VLImageProcessingTest': {
        'test_slow_fast_equivalence_batched': { 'flaky': True, 'cuda': 'failed' },
    },
    'tests.models.roberta.test_modeling_roberta.RobertaModelTest': {
        'test_cpu_offload': { 'cuda': 'failed' },
        'test_disk_offload_bin': { 'cuda': 'failed' },
        'test_disk_offload_safetensors': { 'cuda': 'failed' },
    },
    'tests.models.roformer.test_modeling_roformer.RoFormerSinusoidalPositionalEmbeddingTest': {
        # v4.51.0+ (regression)
        # https://github.com/huggingface/transformers/commit/f304318f5ffa530a4948aed552d3405708163b52
        'test_basic': {},
    },
    'tests.models.roformer.test_modeling_roformer.RoFormerSelfAttentionRotaryPositionEmbeddingTest': {
        # v4.51.0+ (regression)
        # https://github.com/huggingface/transformers/commit/f304318f5ffa530a4948aed552d3405708163b52
        'test_apply_rotary_position_embeddings': {},
    },
    'tests.models.rt_detr.test_image_processing_rt_detr.RtDetrImageProcessingTest': {
        'test_fast_is_faster_than_slow': { 'flaky': True },
    },
    'tests.models.segformer.test_image_processing_segformer.SegformerImageProcessingTest': {
        'test_call_numpy': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pil': { 'flaky': True, 'cuda': 'failed' },
        'test_call_pytorch': { 'flaky': True, 'cuda': 'failed' },
        'test_call_segmentation_maps': { 'cuda': 'failed' },
        'test_reduce_labels': { 'cuda': 'failed' },
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForTextToSpeechIntegrationTests': {
        'test_batch_generation': { 'cuda': 'passed' },
    },
    'tests.pipelines.test_pipelines_audio_classification.AudioClassificationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/f19135afc77053834f1b0cdf46d9a6bf7faf7cc3
        'test_small_model_pt_fp16': { 'cuda': 'failed', 'link': 'https://github.com/huggingface/transformers/issues/36340' },
    },
    'tests.pipelines.test_pipelines_automatic_speech_recognition.AutomaticSpeechRecognitionPipelineTests': {
        'test_small_model_pt_seq2seq': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_common.CustomPipelineTest': {
        'test_custom_code_with_string_tokenizer': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_depth_estimation.DepthEstimationPipelineTests': {
        'test_multiprocess': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_image_to_text.ImageToTextPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_summarization.SummarizationPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_text_generation.TextGenerationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/23d782ead2fceec3e197c57de70489ccfc3bd0ee
        'test_return_dict_in_generate': { 'cuda': 'failed' },
        # v4.47.0+
        'test_small_model_pt': { 'cuda': 'failed' },
        # v4.49.0+ (generalized for non-cuda devices)
        # https://github.com/huggingface/transformers/commit/2fa876d2d824123b80ced9d689f75a153731769b
        'test_small_model_pt_bloom_accelerate': { 'cuda': 'failed' },
        # v4.47.0+
        'test_stop_sequence_stopping_criteria': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_visual_question_answering.VisualQuestionAnsweringPipelineTests': {
        'test_small_model_pt_blip2': { 'cuda': 'failed' },
    },
    'tests.pipelines.test_pipelines_zero_shot_image_classification.ZeroShotImageClassificationPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
        'test_small_model_pt_fp16': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.AudioClassificationPipelineTests': {
        'test_small_model_pt_fp16': { 'cuda': 'failed', 'link': 'https://github.com/huggingface/transformers/issues/36340' },
    },
    'tests.test_pipeline_mixin.AutomaticSpeechRecognitionPipelineTests': {
        'test_small_model_pt': { 'flaky': True },
        'test_small_model_pt_bf16': { 'flaky': True },
        'test_small_model_pt_fp16': { 'flaky': True },
        'test_small_model_pt_seq2seq': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.DepthEstimationPipelineTests': {
        'test_multiprocess': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.ImageToTextPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.SummarizationPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.TextGenerationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/23d782ead2fceec3e197c57de70489ccfc3bd0ee
        'test_return_dict_in_generate': { 'cuda': 'failed' },
        # v4.47.0+
        'test_small_model_pt': { 'cuda': 'failed' },
        # v4.49.0+ (generalized for non-cuda devices)
        # https://github.com/huggingface/transformers/commit/2fa876d2d824123b80ced9d689f75a153731769b
        'test_small_model_pt_bloom_accelerate': { 'cuda': 'failed' },
        # v4.47.0+
        'test_stop_sequence_stopping_criteria': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.VisualQuestionAnsweringPipelineTests': {
        'test_small_model_pt_blip2': { 'cuda': 'failed' },
    },
    'tests.test_pipeline_mixin.ZeroShotImageClassificationPipelineTests': {
        'test_small_model_pt': { 'cuda': 'failed' },
        'test_small_model_pt_fp16': { 'cuda': 'failed' },
    },
}


def get_classname(case):
    return ' '.join((case.classname or '').split())


def get_name(case):
    return ' '.join((case.name or '').split())


def is_known_failure(classname, name):
    return classname in failing_cases and name in failing_cases[classname]


def is_flaky(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None:
            return False
        return bool(_case.get('flaky'))
    return False


def get_cuda_status(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None or 'cuda' not in _case:
            return ''
        return _case['cuda']
    return ''


def get_link(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None or 'link' not in _case:
            return ''
        return f"[link]({_case['link']})"
    return ''


def main(argv=None):
    from junitparser import Error, Failure, JUnitXml, Skipped, TestSuite

    parser = argparse.ArgumentParser()
    parser.add_argument('junitxml', nargs='+')
    args = parser.parse_args(argv)

    new_failures = []
    known_failures = []
    new_passes = []
    flakies = []
    skipped_flakies = []

    def get_result(case):
        result = 'passed'
        if case.result:
            if isinstance(case.result[0], Error):
                result = 'error'
            elif isinstance(case.result[0], Skipped):
                result = 'skipped'
            elif isinstance(case.result[0], Failure):
                result = 'failed'
        return result

    def get_message(case):
        if not case.result:
            return ''
        raw = case.result[0].message or case.result[0].text or ''
        lines = raw.splitlines()
        return lines[0] if lines else ''

    def iter_suites(xml):
        if isinstance(xml, TestSuite):
            return [xml]
        return list(xml)

    xmls = [JUnitXml.fromfile(f) for f in args.junitxml]
    for xml in xmls:
        for suite in iter_suites(xml):
            for case in suite:
                classname = get_classname(case)
                name = get_name(case)
                result = get_result(case)
                if is_flaky(classname, name):
                    if result == 'skipped':
                        skipped_flakies.append(case)
                    else:
                        flakies.append(case)
                elif result not in ['passed', 'skipped']:
                    if is_known_failure(classname, name):
                        known_failures.append(case)
                    else:
                        new_failures.append(case)
                elif is_known_failure(classname, name):
                    new_passes.append(case)

    def print_md_row(row, print_header):
        if print_header:
            header = ' | '.join([f'{key}' for key in row])
            print(f'| {header} |')
            sep = ' | '.join(['-' * len(key) for key in row])
            print(f'| {sep} |')
        cells = ' | '.join([str(value).replace('|', '\\|') for value in row.values()])
        print(f'| {cells} |')

    def print_cases(cases):
        print_header = True
        for case in cases:
            classname = get_classname(case)
            name = get_name(case)
            row = {
                'Class name': classname,
                'Test name': name,
                'Status': get_result(case),
                'CUDA Status': get_cuda_status(classname, name),
                'Link': get_link(classname, name),
                'Message': get_message(case),
            }
            print_md_row(row, print_header)
            print_header = False

    printed = False
    for title, bucket, note in (
        ('### New failures', new_failures, ''),
        ('### Known failures', known_failures, ''),
        ('### New passes', new_passes, '> Adjust baseline: some tests which previously failed now pass.'),
        ('### Skipped flaky tests', skipped_flakies, '> Adjust baseline: some flaky tests are now skipped.'),
        ('### Flaky tests', flakies, ''),
    ):
        if bucket:
            if printed:
                print('')
            print(title)
            print_cases(bucket)
            if note:
                print('')
                print('> [!NOTE]')
                print(note)
            printed = True

    if new_failures:
        return 1
    if new_passes:
        return 2
    if skipped_flakies:
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
