import argparse
import sys

from junitparser import JUnitXml, Error, Failure, Skipped

parser = argparse.ArgumentParser()
parser.add_argument('junitxml', nargs='+')
args = parser.parse_args()

# That's a list of known test failures. Each listed test can have
# associated metadata in the following format:
#   failing_cases = {
#     'test_class': {
#       'test_name': {
#         'flaky': True,
#         'cuda': "passed", # or failed, or skipped
#         'link': https://github.com/org/project/issues/xxxx
#       }
#     }
#   }
# Use None if no metadata is needed.
failing_cases = {
    'tests.generation.test_utils.GenerationIntegrationTests': {
        'test_constrained_beam_search_mixin_type_checks': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_custom_stopping_criteria': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_max_time': { 'flaky': True },  # timing
        'test_assisted_decoding_encoder_decoder_shared_encoder': { 'cuda': 'failed', },
        'test_assisted_decoding_num_assistant_tokens_heuristic_schedule': { 'cuda': 'failed', },
        'test_assisted_generation_early_exit': { 'cuda': 'failed', },
        'test_custom_logits_processor': { 'cuda': 'failed', },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/fc8764c9a618add64c33e83720f974750bcd0978
        'test_custom_stopping_criteria_overload_error': {},
        'test_default_max_length_warning': { 'cuda': 'failed', },
        # v4.49.0+ (regression)
        # https://github.com/huggingface/transformers/commit/365fecb4d0b6c87f20b93561e11c3d4c77938012
        'test_eos_token_id_int_and_list_beam_search': { 'cuda': 'failed', },
        'test_eos_token_id_int_and_list_top_k_top_sampling': { 'cuda': 'failed', },
        'test_generate_compile_fullgraph_tiny': { 'cuda': 'failed', },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/55493f13906acaa6fc1b90601098c50c3d0cb6a5
        'test_generate_encoder_outputs_attention_mask': {},
        # v4.49.0+ (regression)
        # https://github.com/huggingface/transformers/commit/da334bcfa8ff7feb85138ce90ca7340e4fc6e704
        'test_generate_input_features_as_encoder_kwarg': { 'cuda': 'failed' },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/55493f13906acaa6fc1b90601098c50c3d0cb6a5
        'test_generate_input_ids_as_encoder_kwarg': {},
        'test_max_new_tokens_encoder_decoder': { 'cuda': 'failed', },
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
    'tests.models.detr.test_image_processing_detr.DetrImageProcessingTest': {
        'test_fast_is_faster_than_slow': { 'flaky': True },
    },
    'tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_batching_equivalence': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.models.encoder_decoder.test_modeling_encoder_decoder.BartEncoderDecoderModelTest': {
        'test_save_and_load_from_pretrained': { 'flaky': True },
    },
    'tests.models.git.test_modeling_git.GitModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_generate_continue_from_past_key_values': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.models.informer.test_modeling_informer.InformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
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
    'tests.models.pix2struct.test_modeling_pix2struct.Pix2StructModelTest': {
        'test_new_cache_format_0': { 'cuda': 'passed' },
        'test_new_cache_format_1': { 'cuda': 'passed' },
        'test_new_cache_format_2': { 'cuda': 'passed' },
    },
    'tests.models.roberta.test_modeling_roberta.RobertaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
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
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForTextToSpeechIntegrationTests': {
        'test_batch_generation': { 'cuda': 'passed' },
    },
    'tests.pipelines.test_pipelines_audio_classification.AudioClassificationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/f19135afc77053834f1b0cdf46d9a6bf7faf7cc3
        'test_small_model_pt_fp16': { 'cuda': "failed", 'link': 'https://github.com/huggingface/transformers/issues/36340' },
    },
    'tests.pipelines.test_pipelines_automatic_speech_recognition.AutomaticSpeechRecognitionPipelineTests': {
        'test_small_model_pt_seq2seq': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_common.CustomPipelineTest': {
        'test_custom_code_with_string_tokenizer': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_depth_estimation.DepthEstimationPipelineTests': {
        'test_multiprocess': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_image_to_text.ImageToTextPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_summarization.SummarizationPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_text_generation.TextGenerationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/23d782ead2fceec3e197c57de70489ccfc3bd0ee
        'test_return_dict_in_generate': { 'cuda': "failed" },
        # v4.47.0+
        'test_small_model_pt': { 'cuda': "failed" },
        # v4.49.0+ (generalized for non-cuda devices)
        # https://github.com/huggingface/transformers/commit/2fa876d2d824123b80ced9d689f75a153731769b
        'test_small_model_pt_bloom_accelerate': { 'cuda': "failed" },
        # v4.47.0+
        'test_stop_sequence_stopping_criteria': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_visual_question_answering.VisualQuestionAnsweringPipelineTests': {
        'test_small_model_pt_blip2': { 'cuda': "failed" },
    },
    'tests.pipelines.test_pipelines_zero_shot_image_classification.ZeroShotImageClassificationPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
        'test_small_model_pt_fp16': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.AutomaticSpeechRecognitionPipelineTests': {
        'test_small_model_pt': { 'flaky': True },
        'test_small_model_pt_bf16': { 'flaky': True },
        'test_small_model_pt_fp16': { 'flaky': True },
        'test_small_model_pt_seq2seq': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.DepthEstimationPipelineTests': {
        'test_multiprocess': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.ImageToTextPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.SummarizationPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.TextGenerationPipelineTests': {
        # v4.49.0+ (new test)
        # https://github.com/huggingface/transformers/commit/23d782ead2fceec3e197c57de70489ccfc3bd0ee
        'test_return_dict_in_generate': { 'cuda': "failed" },
        # v4.47.0+
        'test_small_model_pt': { 'cuda': "failed" },
        # v4.49.0+ (generalized for non-cuda devices)
        # https://github.com/huggingface/transformers/commit/2fa876d2d824123b80ced9d689f75a153731769b
        'test_small_model_pt_bloom_accelerate': { 'cuda': "failed" },
        # v4.47.0+
        'test_stop_sequence_stopping_criteria': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.VisualQuestionAnsweringPipelineTests': {
        'test_small_model_pt_blip2': { 'cuda': "failed" },
    },
    'tests.test_pipeline_mixin.ZeroShotImageClassificationPipelineTests': {
        'test_small_model_pt': { 'cuda': "failed" },
        'test_small_model_pt_fp16': { 'cuda': "failed" },
    },
    'tests.generation.test_logits_process.LogitsProcessorTest': {
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_0': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_1': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_distributional_convergence_0': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_distributional_convergence_2': {},  # watermark statistics outside tolerance
        'test_watermarking_processor': {},  # watermark statistics outside tolerance
    },
    'tests.models.albert.test_modeling_albert.AlbertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.audio_spectrogram_transformer.test_modeling_audio_spectrogram_transformer.ASTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.auto.test_modeling_auto.AutoModelTest': {
        'test_from_identifier_from_model_type': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_from_pretrained_identifier': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.autoformer.test_modeling_autoformer.AutoformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bamba.test_modeling_bamba.BambaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bart.test_modeling_bart.BartModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bart.test_modeling_bart.BartStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.beit.test_image_processing_beit.BeitImageProcessingTest': {
        'test_call_segmentation_maps': {},  # segmentation fixture dataset has no 'file' column
        'test_reduce_labels': {},  # segmentation fixture dataset has no 'file' column
    },
    'tests.models.beit.test_modeling_beit.BeitModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bert.test_modeling_bert.BertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bert.test_tokenization_bert.BertTokenizationTest': {
        'test_tokenizer_mismatch_warning': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.bert_generation.test_modeling_bert_generation.BertGenerationEncoderTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.big_bird.test_modeling_big_bird.BigBirdModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bigbird_pegasus.test_modeling_bigbird_pegasus.BigBirdPegasusModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bigbird_pegasus.test_modeling_bigbird_pegasus.BigBirdPegasusStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.biogpt.test_modeling_biogpt.BioGptModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bit.test_modeling_bit.BitModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blenderbot.test_modeling_blenderbot.BlenderbotModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blenderbot.test_modeling_blenderbot.BlenderbotStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blenderbot_small.test_modeling_blenderbot_small.BlenderbotSmallModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blenderbot_small.test_modeling_blenderbot_small.BlenderbotSmallStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip.test_modeling_blip.BlipTextImageModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip.test_modeling_blip.BlipTextRetrievalModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip.test_modeling_blip.BlipVQAModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2ForConditionalGenerationDecoderOnlyTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2TextModelWithProjectionTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2TextRetrievalModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2VisionModelWithProjectionTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bloom.test_modeling_bloom.BloomModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bridgetower.test_modeling_bridgetower.BridgeTowerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.bros.test_modeling_bros.BrosModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.canine.test_modeling_canine.CanineModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.canine.test_tokenization_canine.CanineTokenizationTest': {
        'test_max_length_integration': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.chameleon.test_modeling_chameleon.ChameleonModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.chameleon.test_modeling_chameleon.ChameleonVision2SeqModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.clip.test_modeling_clip.CLIPForImageClassificationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.clip.test_modeling_clip.CLIPTextModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.clip.test_modeling_clip.CLIPVisionModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.clipseg.test_modeling_clipseg.CLIPSegModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.codegen.test_modeling_codegen.CodeGenModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.cohere.test_modeling_cohere.CohereModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.cohere2.test_modeling_cohere2.Cohere2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.cohere2.test_modeling_cohere2.CohereModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.conditional_detr.test_modeling_conditional_detr.ConditionalDetrModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.convbert.test_modeling_convbert.ConvBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.convnext.test_modeling_convnext.ConvNextModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.convnextv2.test_modeling_convnextv2.ConvNextV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.cpmant.test_modeling_cpmant.CpmAntModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.ctrl.test_modeling_ctrl.CTRLModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.cvt.test_modeling_cvt.CvtModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dab_detr.test_modeling_dab_detr.DabDetrModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.data2vec.test_modeling_data2vec_audio.Data2VecAudioModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.data2vec.test_modeling_data2vec_text.Data2VecTextModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.data2vec.test_modeling_data2vec_vision.Data2VecVisionModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dbrx.test_modeling_dbrx.DbrxModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.deberta.test_modeling_deberta.DebertaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.deberta_v2.test_modeling_deberta_v2.DebertaV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.deepseek_v3.test_modeling_deepseek_v3.DeepseekV3ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.deformable_detr.test_modeling_deformable_detr.DeformableDetrModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.deit.test_modeling_deit.DeiTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.depth_pro.test_modeling_depth_pro.DepthProModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.detr.test_modeling_detr.DetrModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.diffllama.test_modeling_diffllama.DiffLlamaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dinov2.test_modeling_dinov2.Dinov2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dinov2_with_registers.test_modeling_dinov2_with_registers.Dinov2WithRegistersModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.distilbert.test_modeling_distilbert.DistilBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dpr.test_modeling_dpr.DPRModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dpt.test_image_processing_dpt.DPTImageProcessingTest': {
        'test_call_segmentation_maps': {},  # segmentation fixture dataset has no 'file' column
        'test_reduce_labels': {},  # segmentation fixture dataset has no 'file' column
    },
    'tests.models.dpt.test_modeling_dpt.DPTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.dpt.test_modeling_dpt_hybrid.DPTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.efficientnet.test_modeling_efficientnet.EfficientNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.electra.test_modeling_electra.ElectraModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.ernie.test_modeling_ernie.ErnieModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.esm.test_modeling_esm.EsmModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.esm.test_modeling_esmfold.EsmFoldModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.falcon.test_modeling_falcon.FalconModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.falcon_mamba.test_modeling_falcon_mamba.FalconMambaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.flaubert.test_modeling_flaubert.FlaubertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.flava.test_modeling_flava.FlavaForPreTrainingTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.fnet.test_modeling_fnet.FNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.focalnet.test_modeling_focalnet.FocalNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.fsmt.test_modeling_fsmt.FSMTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.funnel.test_modeling_funnel.FunnelBaseModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.funnel.test_modeling_funnel.FunnelModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gemma.test_modeling_gemma.GemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gemma2.test_modeling_gemma2.Gemma2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gemma2.test_modeling_gemma2.GemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gemma3.test_modeling_gemma3.Gemma3ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.glm.test_modeling_glm.GlmModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.glm4.test_modeling_glm4.GemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.glm4.test_modeling_glm4.Glm4ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.glpn.test_modeling_glpn.GLPNModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.got_ocr2.test_image_processing_got_ocr2.GotOcr2ProcessingTest': {
        'test_slow_fast_equivalence_crop_to_patches': {},  # slow vs fast image processor mismatch
    },
    'tests.models.gpt2.test_modeling_gpt2.GPT2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gpt_bigcode.test_modeling_gpt_bigcode.GPTBigCodeMHAModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gpt_bigcode.test_modeling_gpt_bigcode.GPTBigCodeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gpt_neo.test_modeling_gpt_neo.GPTNeoModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gpt_neox.test_modeling_gpt_neox.GPTNeoXModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gpt_neox_japanese.test_modeling_gpt_neox_japanese.GPTNeoXModelJapaneseTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.gptj.test_modeling_gptj.GPTJModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.granite.test_modeling_granite.GraniteModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.granitemoe.test_modeling_granitemoe.GraniteMoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.granitemoeshared.test_modeling_granitemoeshared.GraniteMoeSharedModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.grounding_dino.test_modeling_grounding_dino.GroundingDinoModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.helium.test_modeling_helium.GemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.helium.test_modeling_helium.HeliumModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.hiera.test_modeling_hiera.HieraModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.hubert.test_modeling_hubert.HubertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.hubert.test_modeling_hubert.HubertRobustModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.ibert.test_modeling_ibert.IBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.idefics.test_modeling_idefics.IdeficsForVisionText2TextTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.idefics.test_modeling_idefics.IdeficsModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.idefics2.test_modeling_idefics2.Idefics2ForConditionalGenerationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.idefics3.test_modeling_idefics3.Idefics3ForConditionalGenerationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.ijepa.test_modeling_ijepa.IJepaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.imagegpt.test_modeling_imagegpt.ImageGPTModelTest': {
        'test_beam_search_generate_dict_outputs_use_cache': {},  # subprocess pytest inherits xdist PYTEST_ADDOPTS
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.jamba.test_modeling_jamba.JambaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.jetmoe.test_modeling_jetmoe.JetMoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.kosmos2.test_modeling_kosmos2.Kosmos2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.layoutlm.test_modeling_layoutlm.LayoutLMModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.layoutlmv3.test_modeling_layoutlmv3.LayoutLMv3ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.led.test_modeling_led.LEDModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.levit.test_modeling_levit.LevitModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.lilt.test_modeling_lilt.LiltModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.llama.test_modeling_llama.LlamaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.llava.test_processor_llava.LlavaProcessorTest': {
        'test_chat_template': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.llava_next_video.test_processor_llava_next_video.LlavaNextVideoProcessorTest': {
        'test_chat_template_save_loading': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_doubly_passed_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_doubly_passed_kwargs_audio': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_image_chat_template_accepts_processing_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_processor_to_json_string': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_structured_kwargs_nested_from_dict_video': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_unstructured_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_unstructured_kwargs_audio': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_unstructured_kwargs_batched_video': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.llava_onevision.test_processor_llava_onevision.LlavaOnevisionProcessorTest': {
        'test_chat_template': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template_is_saved': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template_video_special_processing': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_doubly_passed_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_image_chat_template_accepts_processing_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_image_chat_template_batched': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_kwargs_overrides_default_tokenizer_kwargs_audio': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_kwargs_overrides_default_tokenizer_kwargs_video': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_prepare_and_validate_optional_call_args': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_structured_kwargs_nested': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_tokenizer_defaults_preserved_by_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_unstructured_kwargs_batched': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_unstructured_kwargs_video': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.longformer.test_modeling_longformer.LongformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.longt5.test_modeling_longt5.LongT5EncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.longt5.test_modeling_longt5.LongT5EncoderOnlyTGlobalModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.longt5.test_modeling_longt5.LongT5ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.longt5.test_modeling_longt5.LongT5TGlobalModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.luke.test_modeling_luke.LukeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.lxmert.test_modeling_lxmert.LxmertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.m2m_100.test_modeling_m2m_100.M2M100ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.m2m_100.test_tokenization_m2m_100.M2M100TokenizationTest': {
        'test_add_tokens_tokenizer': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_added_token_are_matched_longest_first': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_call': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template_file_priority': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_get_vocab': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_number_of_added_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_padding_to_multiple_of': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.m2m_100.test_tokenization_m2m_100.M2M100TokenizerIntegrationTest': {
        'test_tokenizer_target_mode': {},  # AttributeError: 'bool' object has no attribute 'tgt_lang'
    },
    'tests.models.mamba.test_modeling_mamba.MambaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mamba2.test_modeling_mamba2.Mamba2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.markuplm.test_modeling_markuplm.MarkupLMModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mask2former.test_modeling_mask2former.Mask2FormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.maskformer.test_modeling_maskformer.MaskFormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.maskformer.test_modeling_maskformer_swin.MaskFormerSwinModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mbart.test_modeling_mbart.MBartModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mbart.test_modeling_mbart.MBartStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.megatron_bert.test_modeling_megatron_bert.MegatronBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mistral.test_modeling_mistral.MistralModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mixtral.test_modeling_mixtral.MixtralModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mobilebert.test_modeling_mobilebert.MobileBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mobilenet_v1.test_modeling_mobilenet_v1.MobileNetV1ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mobilenet_v2.test_modeling_mobilenet_v2.MobileNetV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mobilevit.test_image_processing_mobilevit.MobileViTImageProcessingTest': {
        'test_call_segmentation_maps': {},  # segmentation fixture dataset has no 'file' column
    },
    'tests.models.mobilevit.test_modeling_mobilevit.MobileViTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mobilevitv2.test_modeling_mobilevitv2.MobileViTV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.modernbert.test_modeling_modernbert.ModernBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.moonshine.test_modeling_moonshine.MoonshineModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.moshi.test_modeling_moshi.MoshiDecoderTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.moshi.test_modeling_moshi.MoshiTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.moshi.test_tokenization_moshi.CommonSpmIntegrationTests': {
        'test_edge_case_tabulation': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.moshi.test_tokenization_moshi.MoshiIntegrationTest': {
        'test_fast_special_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_no_differences_decode': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_simple_encode_decode': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.moshi.test_tokenization_moshi.MoshiTokenizationTest': {
        'test_add_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_batch_encode_dynamic_overflowing': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template_return_assistant_tokens_mask': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_chat_template_return_assistant_tokens_mask_truncated': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_compare_add_special_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_fast_only_inputs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_is_fast': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_offsets_mapping': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_padding_side_in_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_rust_tokenizer_add_prefix_space_0': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_rust_tokenizer_add_prefix_space_1': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_saving_tokenizer_trainer': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_special_token_addition': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_special_tokens_initialization': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_tokenizer_mismatch_warning': {},  # expected warning not raised
        'test_truncation_side_in_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.mpnet.test_modeling_mpnet.MPNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mpt.test_modeling_mpt.MptModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mra.test_modeling_mra.MraModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mt5.test_modeling_mt5.MT5EncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mt5.test_modeling_mt5.MT5ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.musicgen.test_modeling_musicgen.MusicgenTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.musicgen_melody.test_modeling_musicgen_melody.MusicgenMelodyTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mvp.test_modeling_mvp.MvpModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.mvp.test_modeling_mvp.MvpStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.nemotron.test_modeling_nemotron.GemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.nemotron.test_modeling_nemotron.NemotronModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.nllb_moe.test_modeling_nllb_moe.NllbMoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.nougat.test_image_processing_nougat.NougatImageProcessingTest': {
        'test_crop_margin_equality_cv2_python': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_expected_output': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.nystromformer.test_modeling_nystromformer.NystromformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.olmo.test_modeling_olmo.OlmoModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.olmo2.test_modeling_olmo2.Olmo2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.olmoe.test_modeling_olmoe.OlmoeIntegrationTest': {
        'test_simple_encode_decode': {},  # tiktoken not installed
    },
    'tests.models.olmoe.test_modeling_olmoe.OlmoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.oneformer.test_image_processing_oneformer.OneFormerImageProcessingTest': {
        'test_call_pytorch': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_image_processor_to_json_string': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_post_process_semantic_segmentation': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.oneformer.test_modeling_oneformer.OneFormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.oneformer.test_processor_oneformer.OneFormerProcessingTest': {
        'test_call_pytorch': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_call_with_segmentation_maps': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_post_process_panoptic_segmentation': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.openai.test_modeling_openai.OpenAIGPTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.opt.test_modeling_opt.OPTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.owlv2.test_modeling_owlv2.Owlv2ForObjectDetectionTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.owlvit.test_modeling_owlvit.OwlViTForObjectDetectionTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.patchtsmixer.test_modeling_patchtsmixer.PatchTSMixerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.patchtst.test_modeling_patchtst.PatchTSTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pegasus.test_modeling_pegasus.PegasusModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pegasus.test_modeling_pegasus.PegasusStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pegasus_x.test_modeling_pegasus_x.PegasusXModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pegasus_x.test_modeling_pegasus_x.PegasusXStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.perceiver.test_modeling_perceiver.PerceiverModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.persimmon.test_modeling_persimmon.PersimmonModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.phi.test_modeling_phi.PhiModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.phi3.test_modeling_phi3.Phi3ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.phi4_multimodal.test_modeling_phi4_multimodal.Phi4MultimodalModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.phimoe.test_modeling_phimoe.PhimoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.plbart.test_modeling_plbart.PLBartModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.plbart.test_modeling_plbart.PLBartStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.poolformer.test_modeling_poolformer.PoolFormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetStandaloneEncoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pvt.test_modeling_pvt.PvtModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.pvt_v2.test_modeling_pvt_v2.PvtV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen2.test_modeling_qwen2.Qwen2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen2_5_vl.test_modeling_qwen2_5_vl.Qwen2_5_VLModelTest': {
        'test_constrained_beam_search_generate_dict_output': { 'flaky': True },  # worker crash
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen2_moe.test_modeling_qwen2_moe.Qwen2MoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen2_vl.test_image_processing_qwen2_vl.Qwen2VLImageProcessingTest': {
        'test_slow_fast_equivalence_batched': {},  # slow vs fast image processor mismatch
    },
    'tests.models.qwen2_vl.test_modeling_qwen2_vl.Qwen2VLModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen3.test_modeling_qwen3.Qwen3ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.qwen3_moe.test_modeling_qwen3_moe.Qwen3MoeModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.recurrent_gemma.test_modeling_recurrent_gemma.RecurrentGemmaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.reformer.test_modeling_reformer.ReformerLSHAttnModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.reformer.test_modeling_reformer.ReformerLocalAttnModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.reformer.test_tokenization_reformer.ReformerTokenizationTest': {
        'test_compare_prepare_for_model': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_save_slow_from_fast_and_reload_fast': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_special_tokens_map_equal': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.regnet.test_modeling_regnet.RegNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.rembert.test_modeling_rembert.RemBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.rembert.test_tokenization_rembert.RemBertTokenizationTest': {
        'test_add_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_build_inputs_with_special_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_compare_add_special_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_create_token_type_ids': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_embeded_special_tokens': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_padding_different_model_input_name': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.resnet.test_modeling_resnet.ResNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.roberta_prelayernorm.test_modeling_roberta_prelayernorm.RobertaPreLayerNormModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.roc_bert.test_modeling_roc_bert.RoCBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.roformer.test_modeling_roformer.RoFormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.rt_detr.test_modeling_rt_detr.RTDetrModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.rt_detr_v2.test_modeling_rt_detr_v2.RTDetrV2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.rwkv.test_modeling_rwkv.RwkvModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.seamless_m4t.test_modeling_seamless_m4t.SeamlessM4TModelWithSpeechInputTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.seamless_m4t.test_modeling_seamless_m4t.SeamlessM4TModelWithTextInputTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.seamless_m4t_v2.test_modeling_seamless_m4t_v2.SeamlessM4Tv2ModelWithSpeechInputTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.seamless_m4t_v2.test_modeling_seamless_m4t_v2.SeamlessM4Tv2ModelWithTextInputTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.segformer.test_image_processing_segformer.SegformerImageProcessingTest': {
        'test_call_segmentation_maps': {},  # segmentation fixture dataset has no 'file' column
        'test_reduce_labels': {},  # segmentation fixture dataset has no 'file' column
    },
    'tests.models.segformer.test_modeling_segformer.SegformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.seggpt.test_modeling_seggpt.SegGptModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.sew.test_modeling_sew.SEWModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.sew_d.test_modeling_sew_d.SEWDModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.siglip.test_modeling_siglip.SiglipForImageClassificationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.siglip2.test_modeling_siglip2.Siglip2ForImageClassificationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.smolvlm.test_modeling_smolvlm.SmolVLMForConditionalGenerationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.speech_to_text.test_modeling_speech_to_text.Speech2TextModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForSpeechToSpeechTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForSpeechToTextTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForTextToSpeechTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.splinter.test_modeling_splinter.SplinterModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.squeezebert.test_modeling_squeezebert.SqueezeBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.stablelm.test_modeling_stablelm.StableLmModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.starcoder2.test_modeling_starcoder2.Starcoder2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.swiftformer.test_modeling_swiftformer.SwiftFormerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.swin.test_modeling_swin.SwinModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.swin2sr.test_modeling_swin2sr.Swin2SRModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.swinv2.test_modeling_swinv2.Swinv2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.switch_transformers.test_modeling_switch_transformers.SwitchTransformersEncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.switch_transformers.test_modeling_switch_transformers.SwitchTransformersModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.t5.test_modeling_t5.T5EncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.t5.test_modeling_t5.T5ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.table_transformer.test_modeling_table_transformer.TableTransformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.tapas.test_modeling_tapas.TapasModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.textnet.test_modeling_textnet.TextNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.time_series_transformer.test_modeling_time_series_transformer.TimeSeriesTransformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.timesformer.test_modeling_timesformer.TimesformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.timm_wrapper.test_modeling_timm_wrapper.TimmWrapperModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.tvp.test_modeling_tvp.TVPModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.udop.test_modeling_udop.UdopEncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.udop.test_modeling_udop.UdopModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.umt5.test_modeling_umt5.UMT5EncoderOnlyModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.umt5.test_modeling_umt5.UMT5ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.unispeech.test_modeling_unispeech.UniSpeechRobustModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.unispeech_sat.test_modeling_unispeech_sat.UniSpeechSatModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.unispeech_sat.test_modeling_unispeech_sat.UniSpeechSatRobustModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.video_llava.test_modeling_video_llava.VideoLlavaForConditionalGenerationModelTest': {
        'test_mixed_input': {},  # subprocess pytest inherits xdist PYTEST_ADDOPTS
    },
    'tests.models.videomae.test_modeling_videomae.VideoMAEModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vilt.test_modeling_vilt.ViltForImagesAndTextClassificationModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vilt.test_modeling_vilt.ViltModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.visual_bert.test_modeling_visual_bert.VisualBertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vit.test_modeling_vit.ViTModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vit_mae.test_modeling_vit_mae.ViTMAEModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vit_msn.test_modeling_vit_msn.ViTMSNModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vitdet.test_modeling_vitdet.VitDetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.vivit.test_modeling_vivit.VivitModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.wav2vec2.test_modeling_wav2vec2.Wav2Vec2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.wav2vec2.test_modeling_wav2vec2.Wav2Vec2RobustModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.wav2vec2_bert.test_modeling_wav2vec2_bert.Wav2Vec2BertModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.wav2vec2_conformer.test_modeling_wav2vec2_conformer.Wav2Vec2ConformerModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.wavlm.test_modeling_wavlm.WavLMModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.whisper.test_modeling_whisper.WhisperEncoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.whisper.test_modeling_whisper.WhisperModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.whisper.test_modeling_whisper.WhisperStandaloneDecoderModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.xglm.test_modeling_xglm.XGLMModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.xlm.test_modeling_xlm.XLMModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.xlm_roberta_xl.test_modeling_xlm_roberta_xl.XLMRobertaXLModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.xlnet.test_modeling_xlnet.XLNetModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.xlnet.test_tokenization_xlnet.XLNetTokenizationTest': {
        'test_alignement_methods': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_batch_encode_dynamic_overflowing': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_num_special_tokens_to_add_equal': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_rust_tokenizer_add_prefix_space_0': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_special_tokens_initialization': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
        'test_truncation_side_in_kwargs': { 'flaky': True },  # Hub download (rate limit, removed or gated repo)
    },
    'tests.models.xmod.test_modeling_xmod.XmodModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.yolos.test_modeling_yolos.YolosModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.yoso.test_modeling_yoso.YosoModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.zamba.test_modeling_zamba.ZambaModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.models.zamba2.test_modeling_zamba2.Zamba2ModelTest': {
        'test_torch_save_load': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.AudioClassificationPipelineTests': {
        'test_small_model_pt_fp16': {},  # fp16 pipeline scores differ
    },
    'tests.test_pipeline_mixin.FillMaskPipelineTests': {
        'test_model_no_pad_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.QAPipelineTests': {
        'test_small_model_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_bf16': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_fp16': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_iterator': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_softmax_trick': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.Text2TextGenerationPipelineTests': {
        'test_small_model_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.TokenClassificationPipelineTests': {
        'test_aggregation_strategy': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_aggregation_strategy_example2': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_aggregation_strategy_no_b_i_prefix': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_gather_pre_entities': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.TranslationPipelineTests': {
        'test_en_to_de_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.test_pipeline_mixin.ZeroShotClassificationPipelineTests': {
        'test_small_model_pt': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_bf16': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_small_model_pt_fp16': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_truncation': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
    'tests.trainer.test_trainer.TrainerIntegrationTest': {
        'test_evaluate_with_jit': {},  # torch.jit.trace removed
        'test_predict_with_jit': {},  # torch.jit.trace removed
    },
    'tests.utils.test_generic.CanReturnTupleDecoratorTester': {
        'test_decorator_torchscript': {},  # torch.jit.trace removed
    },
    'tests.utils.test_modeling_utils.ModelUtilsTest': {
        'test_model_from_config_torch_dtype_str': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_model_from_pretrained_torch_dtype': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_model_from_pretrained_with_different_pretrained_model_name': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
        'test_save_and_load_config_with_custom_generation': {},  # legacy checkpoint with weights_only=True (pytorch#204437)
    },
}

new_failures = []
known_failures = []
new_passes = []
flakies = []
skipped_flakies = []

def get_classname(case):
    return ' '.join(case.classname.split())

def get_name(case):
    return ' '.join(case.name.split())

def get_result(case):
    result = "passed"
    if case.result:
        if isinstance(case.result[0], Error):
            result = "error"
        elif isinstance(case.result[0], Skipped):
            result = "skipped"
        elif isinstance(case.result[0], Failure):
            result = "failed"
    return result

def get_message(case):
    if not case.result:
        return ""
    return f"{case.result[0].message.splitlines()[0]}"

def is_known_failure(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        return True
    return False

def is_flaky(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None:
            return False
        return True if 'flaky' in _case and _case['flaky'] else False
    return False

def get_cuda_status(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None or 'cuda' not in _case:
            return ""
        return _case['cuda']
    return ""

def get_link(classname, name):
    if classname in failing_cases and name in failing_cases[classname]:
        _case = failing_cases[classname][name]
        if _case is None or 'link' not in _case:
            return ""
        link = _case['link']
        link = f"[link]({link})"
        return link
    return ""

xmls = [ JUnitXml.fromfile(f) for f in args.junitxml ]
for idx, xml in enumerate(xmls):
    for suite in xml:
        for case in suite:
            classname = get_classname(case)
            name = get_name(case)
            result = get_result(case)
            flaky = is_flaky(classname, name)
            if flaky:
                if result == "skipped":
                    skipped_flakies.append(case)
                else:
                    flakies.append(case)
            else:
                if result not in ["passed", "skipped"]:
                    if is_known_failure(classname, name):
                        known_failures.append(case)
                    else:
                        new_failures.append(case)
                else:
                    if is_known_failure(classname, name):
                        new_passes.append(case)

def print_md_row(row, print_header):
    if print_header:
        header = " | ".join([f"{key}" for key, _ in row.items()])
        print(f"| {header} |")
        header = " | ".join(["-"*len(key) for key, _ in row.items()])
        print(f"| {header} |")
    row = " | ".join([f"{value}" for _, value in row.items()])
    print(f"| {row} |")

def print_cases(cases):
    print_header = True
    for case in cases:
        classname = get_classname(case)
        name = get_name(case)
        result = get_result(case)
        message = get_message(case)
        row = {
            'Class name': classname,
            'Test name': name,
            'Status': result,
            'CUDA Status': get_cuda_status(classname, name),
            'Link': get_link(classname, name),
            'Message': message,
        }
        print_md_row(row, print_header)
        print_header = False

printed = False
def print_break(needed):
    if needed:
        print("")

if new_failures:
    print_break(printed)
    print("### New failures")
    print_cases(new_failures)
    printed = True

if known_failures:
    print_break(printed)
    print("### Known failures")
    print_cases(known_failures)
    printed = True

if new_passes:
    print_break(printed)
    print("### New passes")
    print_cases(new_passes)
    print("")
    print("> [!NOTE]")
    print("> Adjust baseline: some tests which previously failed now pass.")
    printed = True

if skipped_flakies:
    print_break(printed)
    print("### Skipped flaky tests")
    print_cases(skipped_flakies)
    print("")
    print("> [!NOTE]")
    print("> Adjust baseline: some flaky tests are now skipped.")
    printed = True

if flakies:
    print_break(printed)
    print("### Flaky tests")
    print_cases(flakies)
    printed = True

if new_failures:
    sys.exit(1)
elif new_passes:
    sys.exit(2)
elif skipped_flakies:
    sys.exit(3)

sys.exit(0)
