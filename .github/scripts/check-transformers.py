import argparse
import sys

from junitparser import JUnitXml, Error, Failure, Skipped

parser = argparse.ArgumentParser()
parser.add_argument('junitxml', nargs='+')
parser.add_argument('--known-issues', help='`class::test issue <link>` lines (ut_results.py issue-cases)')
args = parser.parse_args()

# Cases of open skip issues: known when they fail; passing ones are only listed.
issue_cases = {}
if args.known_issues:
    with open(args.known_issues) as f:
        for line in f:
            case, *flags = line.split() or ['']
            if case:
                issue_cases[case] = next((x for x in flags if x.startswith('http')), '')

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
        'test_custom_stopping_criteria': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # v4.50.0+ (regression)
        # https://github.com/huggingface/transformers/commit/fc8764c9a618add64c33e83720f974750bcd0978
        'test_custom_stopping_criteria_overload_error': {},
    },
    'tests.models.dpt.test_modeling_dpt_auto_backbone.DPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        'test_batching_equivalence': { 'flaky': True, 'cuda': 'passed' },
    },
    'tests.models.encoder_decoder.test_modeling_encoder_decoder.BartEncoderDecoderModelTest': {
        'test_save_and_load_from_pretrained': { 'flaky': True },
    },
    'tests.models.git.test_modeling_git.GitModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.informer.test_modeling_informer.InformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.roberta.test_modeling_roberta.RobertaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        'test_cpu_offload': { 'cuda': 'failed' },
        'test_disk_offload_safetensors': { 'cuda': 'failed' },
    },
    'tests.generation.test_logits_process.LogitsProcessorTest': {
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_0': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_bias_uniformity_across_vocab_1': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_distributional_convergence_0': {},  # watermark statistics outside tolerance
        'test_synthidtext_watermark_processor_distributional_convergence_2': {},  # watermark statistics outside tolerance
    },
    'tests.models.albert.test_modeling_albert.AlbertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.audio_spectrogram_transformer.test_modeling_audio_spectrogram_transformer.ASTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.autoformer.test_modeling_autoformer.AutoformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bamba.test_modeling_bamba.BambaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bart.test_modeling_bart.BartModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bart.test_modeling_bart.BartStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.beit.test_modeling_beit.BeitModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bert.test_modeling_bert.BertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bert_generation.test_modeling_bert_generation.BertGenerationEncoderTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.big_bird.test_modeling_big_bird.BigBirdModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bigbird_pegasus.test_modeling_bigbird_pegasus.BigBirdPegasusModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bigbird_pegasus.test_modeling_bigbird_pegasus.BigBirdPegasusStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.biogpt.test_modeling_biogpt.BioGptModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bit.test_modeling_bit.BitModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blenderbot.test_modeling_blenderbot.BlenderbotModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blenderbot.test_modeling_blenderbot.BlenderbotStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blenderbot_small.test_modeling_blenderbot_small.BlenderbotSmallModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blenderbot_small.test_modeling_blenderbot_small.BlenderbotSmallStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip.test_modeling_blip.BlipTextImageModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip.test_modeling_blip.BlipTextRetrievalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip.test_modeling_blip.BlipVQAModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2ForConditionalGenerationDecoderOnlyTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2TextModelWithProjectionTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2TextRetrievalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blip_2.test_modeling_blip_2.Blip2VisionModelWithProjectionTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bloom.test_modeling_bloom.BloomModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bridgetower.test_modeling_bridgetower.BridgeTowerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bros.test_modeling_bros.BrosModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.canine.test_modeling_canine.CanineModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.chameleon.test_modeling_chameleon.ChameleonModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.chameleon.test_modeling_chameleon.ChameleonVision2SeqModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.clip.test_modeling_clip.CLIPForImageClassificationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.clip.test_modeling_clip.CLIPTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.clip.test_modeling_clip.CLIPVisionModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.clipseg.test_modeling_clipseg.CLIPSegModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.codegen.test_modeling_codegen.CodeGenModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere.test_modeling_cohere.CohereModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere2.test_modeling_cohere2.Cohere2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.conditional_detr.test_modeling_conditional_detr.ConditionalDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.convbert.test_modeling_convbert.ConvBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.convnext.test_modeling_convnext.ConvNextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.convnextv2.test_modeling_convnextv2.ConvNextV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cpmant.test_modeling_cpmant.CpmAntModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ctrl.test_modeling_ctrl.CTRLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cvt.test_modeling_cvt.CvtModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dab_detr.test_modeling_dab_detr.DabDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.data2vec.test_modeling_data2vec_audio.Data2VecAudioModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.data2vec.test_modeling_data2vec_text.Data2VecTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.data2vec.test_modeling_data2vec_vision.Data2VecVisionModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dbrx.test_modeling_dbrx.DbrxModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deberta.test_modeling_deberta.DebertaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deberta_v2.test_modeling_deberta_v2.DebertaV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_v3.test_modeling_deepseek_v3.DeepseekV3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deformable_detr.test_modeling_deformable_detr.DeformableDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deit.test_modeling_deit.DeiTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.depth_pro.test_modeling_depth_pro.DepthProModelTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.detr.test_modeling_detr.DetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.diffllama.test_modeling_diffllama.DiffLlamaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dinov2.test_modeling_dinov2.Dinov2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dinov2_with_registers.test_modeling_dinov2_with_registers.Dinov2WithRegistersModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.distilbert.test_modeling_distilbert.DistilBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dpr.test_modeling_dpr.DPRModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dpt.test_modeling_dpt.DPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dpt.test_modeling_dpt_hybrid.DPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.efficientnet.test_modeling_efficientnet.EfficientNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.electra.test_modeling_electra.ElectraModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ernie.test_modeling_ernie.ErnieModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.esm.test_modeling_esm.EsmModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.esm.test_modeling_esmfold.EsmFoldModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.falcon.test_modeling_falcon.FalconModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.falcon_mamba.test_modeling_falcon_mamba.FalconMambaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.flaubert.test_modeling_flaubert.FlaubertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.flava.test_modeling_flava.FlavaForPreTrainingTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.fnet.test_modeling_fnet.FNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.focalnet.test_modeling_focalnet.FocalNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.fsmt.test_modeling_fsmt.FSMTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.funnel.test_modeling_funnel.FunnelBaseModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.funnel.test_modeling_funnel.FunnelModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma.test_modeling_gemma.GemmaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma2.test_modeling_gemma2.Gemma2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm.test_modeling_glm.GlmModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm4.test_modeling_glm4.Glm4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glpn.test_modeling_glpn.GLPNModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt2.test_modeling_gpt2.GPT2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_bigcode.test_modeling_gpt_bigcode.GPTBigCodeMHAModelTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_bigcode.test_modeling_gpt_bigcode.GPTBigCodeModelTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_neo.test_modeling_gpt_neo.GPTNeoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_neox.test_modeling_gpt_neox.GPTNeoXModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_neox_japanese.test_modeling_gpt_neox_japanese.GPTNeoXModelJapaneseTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gptj.test_modeling_gptj.GPTJModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite.test_modeling_granite.GraniteModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granitemoe.test_modeling_granitemoe.GraniteMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granitemoeshared.test_modeling_granitemoeshared.GraniteMoeSharedModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.grounding_dino.test_modeling_grounding_dino.GroundingDinoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.helium.test_modeling_helium.HeliumModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hiera.test_modeling_hiera.HieraModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hubert.test_modeling_hubert.HubertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hubert.test_modeling_hubert.HubertRobustModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ibert.test_modeling_ibert.IBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.idefics.test_modeling_idefics.IdeficsForVisionText2TextTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.idefics.test_modeling_idefics.IdeficsModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.idefics2.test_modeling_idefics2.Idefics2ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.idefics3.test_modeling_idefics3.Idefics3ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ijepa.test_modeling_ijepa.IJepaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.imagegpt.test_modeling_imagegpt.ImageGPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.jamba.test_modeling_jamba.JambaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.jetmoe.test_modeling_jetmoe.JetMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kosmos2.test_modeling_kosmos2.Kosmos2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.layoutlm.test_modeling_layoutlm.LayoutLMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.layoutlmv3.test_modeling_layoutlmv3.LayoutLMv3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.led.test_modeling_led.LEDModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.levit.test_modeling_levit.LevitModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lilt.test_modeling_lilt.LiltModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llama.test_modeling_llama.LlamaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longformer.test_modeling_longformer.LongformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longt5.test_modeling_longt5.LongT5EncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longt5.test_modeling_longt5.LongT5EncoderOnlyTGlobalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longt5.test_modeling_longt5.LongT5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longt5.test_modeling_longt5.LongT5TGlobalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.luke.test_modeling_luke.LukeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lxmert.test_modeling_lxmert.LxmertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.m2m_100.test_modeling_m2m_100.M2M100ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mamba.test_modeling_mamba.MambaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mamba2.test_modeling_mamba2.Mamba2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.markuplm.test_modeling_markuplm.MarkupLMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mask2former.test_modeling_mask2former.Mask2FormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.maskformer.test_modeling_maskformer.MaskFormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.maskformer.test_modeling_maskformer_swin.MaskFormerSwinModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mbart.test_modeling_mbart.MBartModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mbart.test_modeling_mbart.MBartStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.megatron_bert.test_modeling_megatron_bert.MegatronBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mistral.test_modeling_mistral.MistralModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mixtral.test_modeling_mixtral.MixtralModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mobilebert.test_modeling_mobilebert.MobileBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mobilenet_v1.test_modeling_mobilenet_v1.MobileNetV1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mobilenet_v2.test_modeling_mobilenet_v2.MobileNetV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mobilevit.test_modeling_mobilevit.MobileViTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mobilevitv2.test_modeling_mobilevitv2.MobileViTV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.modernbert.test_modeling_modernbert.ModernBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.moonshine.test_modeling_moonshine.MoonshineModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.moshi.test_modeling_moshi.MoshiDecoderTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.moshi.test_modeling_moshi.MoshiTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mpnet.test_modeling_mpnet.MPNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mpt.test_modeling_mpt.MptModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mra.test_modeling_mra.MraModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mt5.test_modeling_mt5.MT5EncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mt5.test_modeling_mt5.MT5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.musicgen.test_modeling_musicgen.MusicgenTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.musicgen_melody.test_modeling_musicgen_melody.MusicgenMelodyTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mvp.test_modeling_mvp.MvpModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mvp.test_modeling_mvp.MvpStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nemotron.test_modeling_nemotron.NemotronModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nllb_moe.test_modeling_nllb_moe.NllbMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nystromformer.test_modeling_nystromformer.NystromformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.olmo.test_modeling_olmo.OlmoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.olmo2.test_modeling_olmo2.Olmo2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.olmoe.test_modeling_olmoe.OlmoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.oneformer.test_modeling_oneformer.OneFormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.openai.test_modeling_openai.OpenAIGPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.opt.test_modeling_opt.OPTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.owlv2.test_modeling_owlv2.Owlv2ForObjectDetectionTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.owlvit.test_modeling_owlvit.OwlViTForObjectDetectionTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.patchtsmixer.test_modeling_patchtsmixer.PatchTSMixerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.patchtst.test_modeling_patchtst.PatchTSTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pegasus.test_modeling_pegasus.PegasusModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pegasus.test_modeling_pegasus.PegasusStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pegasus_x.test_modeling_pegasus_x.PegasusXModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pegasus_x.test_modeling_pegasus_x.PegasusXStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.perceiver.test_modeling_perceiver.PerceiverModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.persimmon.test_modeling_persimmon.PersimmonModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.phi.test_modeling_phi.PhiModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.phi3.test_modeling_phi3.Phi3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.phi4_multimodal.test_modeling_phi4_multimodal.Phi4MultimodalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.phimoe.test_modeling_phimoe.PhimoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.plbart.test_modeling_plbart.PLBartModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.plbart.test_modeling_plbart.PLBartStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.poolformer.test_modeling_poolformer.PoolFormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.prophetnet.test_modeling_prophetnet.ProphetNetStandaloneEncoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pvt.test_modeling_pvt.PvtModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pvt_v2.test_modeling_pvt_v2.PvtV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2.test_modeling_qwen2.Qwen2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2_5_vl.test_modeling_qwen2_5_vl.Qwen2_5_VLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2_moe.test_modeling_qwen2_moe.Qwen2MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2_vl.test_modeling_qwen2_vl.Qwen2VLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3.test_modeling_qwen3.Qwen3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_moe.test_modeling_qwen3_moe.Qwen3MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.recurrent_gemma.test_modeling_recurrent_gemma.RecurrentGemmaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.reformer.test_modeling_reformer.ReformerLSHAttnModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.reformer.test_modeling_reformer.ReformerLocalAttnModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.regnet.test_modeling_regnet.RegNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.rembert.test_modeling_rembert.RemBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.resnet.test_modeling_resnet.ResNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.roberta_prelayernorm.test_modeling_roberta_prelayernorm.RobertaPreLayerNormModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.roc_bert.test_modeling_roc_bert.RoCBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.roformer.test_modeling_roformer.RoFormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.rt_detr.test_modeling_rt_detr.RTDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.rt_detr_v2.test_modeling_rt_detr_v2.RTDetrV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.rwkv.test_modeling_rwkv.RwkvModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seamless_m4t.test_modeling_seamless_m4t.SeamlessM4TModelWithSpeechInputTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seamless_m4t.test_modeling_seamless_m4t.SeamlessM4TModelWithTextInputTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seamless_m4t_v2.test_modeling_seamless_m4t_v2.SeamlessM4Tv2ModelWithSpeechInputTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seamless_m4t_v2.test_modeling_seamless_m4t_v2.SeamlessM4Tv2ModelWithTextInputTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.segformer.test_modeling_segformer.SegformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seggpt.test_modeling_seggpt.SegGptModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.sew.test_modeling_sew.SEWModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.sew_d.test_modeling_sew_d.SEWDModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.siglip.test_modeling_siglip.SiglipForImageClassificationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.siglip2.test_modeling_siglip2.Siglip2ForImageClassificationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.smolvlm.test_modeling_smolvlm.SmolVLMForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.speech_to_text.test_modeling_speech_to_text.Speech2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForSpeechToSpeechTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForSpeechToTextTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.speecht5.test_modeling_speecht5.SpeechT5ForTextToSpeechTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.splinter.test_modeling_splinter.SplinterModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.squeezebert.test_modeling_squeezebert.SqueezeBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.stablelm.test_modeling_stablelm.StableLmModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.starcoder2.test_modeling_starcoder2.Starcoder2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.swiftformer.test_modeling_swiftformer.SwiftFormerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.swin.test_modeling_swin.SwinModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.swin2sr.test_modeling_swin2sr.Swin2SRModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.swinv2.test_modeling_swinv2.Swinv2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.switch_transformers.test_modeling_switch_transformers.SwitchTransformersEncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.switch_transformers.test_modeling_switch_transformers.SwitchTransformersModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.t5.test_modeling_t5.T5EncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.t5.test_modeling_t5.T5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.table_transformer.test_modeling_table_transformer.TableTransformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.tapas.test_modeling_tapas.TapasModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.textnet.test_modeling_textnet.TextNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.time_series_transformer.test_modeling_time_series_transformer.TimeSeriesTransformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.timesformer.test_modeling_timesformer.TimesformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.timm_wrapper.test_modeling_timm_wrapper.TimmWrapperModelTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.tvp.test_modeling_tvp.TVPModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.udop.test_modeling_udop.UdopEncoderOnlyModelTest': {
        # flex_attention backward under torch.compile on XPU
        'test_flex_attention_with_grads': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.udop.test_modeling_udop.UdopModelTest': {
        # flex_attention backward under torch.compile on XPU
        'test_flex_attention_with_grads': {},
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.umt5.test_modeling_umt5.UMT5EncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.umt5.test_modeling_umt5.UMT5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.unispeech.test_modeling_unispeech.UniSpeechRobustModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.unispeech_sat.test_modeling_unispeech_sat.UniSpeechSatModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.unispeech_sat.test_modeling_unispeech_sat.UniSpeechSatRobustModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.video_llava.test_modeling_video_llava.VideoLlavaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.videomae.test_modeling_videomae.VideoMAEModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vilt.test_modeling_vilt.ViltForImagesAndTextClassificationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vilt.test_modeling_vilt.ViltModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.visual_bert.test_modeling_visual_bert.VisualBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vit.test_modeling_vit.ViTModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vit_mae.test_modeling_vit_mae.ViTMAEModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vit_msn.test_modeling_vit_msn.ViTMSNModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vitdet.test_modeling_vitdet.VitDetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vivit.test_modeling_vivit.VivitModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wav2vec2.test_modeling_wav2vec2.Wav2Vec2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wav2vec2.test_modeling_wav2vec2.Wav2Vec2RobustModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wav2vec2_bert.test_modeling_wav2vec2_bert.Wav2Vec2BertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wav2vec2_conformer.test_modeling_wav2vec2_conformer.Wav2Vec2ConformerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wavlm.test_modeling_wavlm.WavLMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.whisper.test_modeling_whisper.WhisperEncoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.whisper.test_modeling_whisper.WhisperModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.whisper.test_modeling_whisper.WhisperStandaloneDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xglm.test_modeling_xglm.XGLMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xlm.test_modeling_xlm.XLMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xlm_roberta_xl.test_modeling_xlm_roberta_xl.XLMRobertaXLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xlnet.test_modeling_xlnet.XLNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xmod.test_modeling_xmod.XmodModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.yolos.test_modeling_yolos.YolosModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.yoso.test_modeling_yoso.YosoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.zamba.test_modeling_zamba.ZambaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.zamba2.test_modeling_zamba2.Zamba2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.utils.test_modeling_utils.ModelUtilsTest': {
        'test_model_from_config_dtype_str': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        'test_model_from_pretrained_dtype': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # kernels-community/flash-attn2 has no build for this torch nightly on XPU
        'test_model_from_config_attn_implementation': {},
        'test_model_from_pretrained_attn_implementation': {},
        'test_model_from_pretrained_with_different_pretrained_model_name': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        'test_save_and_load_config_with_custom_generation': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.generation.test_continuous_batching.ContinuousBatchingWithAcceleratorTest': {
        # Hub gated repo: fails without a Hub token that has access
        'test_block_sharing_with_hybrid_model': {},
        # continuous batching on XPU returns truncated generations
        'test_release_memory_during_generation_1_cuda_graphs': {},
        'test_release_memory_during_generation_2_async': {},
    },
    'tests.models.afmoe.test_modeling_afmoe.AfmoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.apertus.test_modeling_apertus.ApertusModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.apertus1p5.test_modeling_apertus1p5.Apertus1p5Audio2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.apertus1p5.test_modeling_apertus1p5.Apertus1p5TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.apertus1p5.test_modeling_apertus1p5.Apertus1p5Vision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.arcee.test_modeling_arcee.ArceeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.aria.test_modeling_aria.AriaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.audioflamingo3.test_modeling_audioflamingo3.AudioFlamingo3ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.auto.test_tokenization_auto.AutoTokenizerTest': {
        # Hub gated repo: fails without a Hub token that has access
        'test_byte_level_llama_tokenizer_class_uses_tokenizers_backend_08_facebook_chameleon_7b': {},
    },
    'tests.models.axk1.test_modeling_axk1.AXK1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.axk2.test_modeling_axk2.AXK2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.aya_vision.test_modeling_aya_vision.AyaVisionModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bailing_hybrid.test_modeling_bailing_hybrid.BailingHybridModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bart.test_modeling_bart.BartModelIntegrationTests': {
        'test_xsum_config_generation_params': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.beam.test_modeling_beam.BeamModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.bitnet.test_modeling_bitnet.BitNetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.blt.test_modeling_blt.BltModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.canary.test_modeling_canary.CanaryModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere2_moe.test_modeling_cohere2_moe.Cohere2MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere2_vision.test_modeling_cohere2_vision.Cohere2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere_asr.test_modeling_cohere_asr.CohereAsrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere_asr_v2.test_modeling_cohere_asr_v2.CohereAsrV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere_compass.test_modeling_cohere_compass.CohereCompassModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cohere_compass.test_modeling_cohere_compass.CohereCompassTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cosmos3_edge.test_modeling_cosmos3_edge.Cosmos3EdgeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cosmos3_omni.test_modeling_cosmos3_omni.Cosmos3OmniModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.cwm.test_modeling_cwm.CwmModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.d_fine.test_modeling_d_fine.DFineModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_ocr2.test_modeling_deepseek_ocr2.DeepseekOcr2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_v2.test_modeling_deepseek_v2.DeepseekV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_v32.test_modeling_deepseek_v32.DeepseekV32ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_v4.test_modeling_deepseek_v4.DeepseekV4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_vl.test_modeling_deepseek_vl.DeepseekVLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deepseek_vl_hybrid.test_modeling_deepseek_vl_hybrid.DeepseekVLHybridModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deimv2.test_modeling_deimv2.Deimv2DINOv3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deimv2.test_modeling_deimv2.Deimv2LiteEncoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.deimv2.test_modeling_deimv2.Deimv2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dia.test_modeling_dia.DiaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.diffusion_gemma.test_modeling_diffusion_gemma.DiffusionGemmaVisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # flex_attention backward under torch.compile on XPU
        'test_flex_attention_with_grads': {},
    },
    'tests.models.dinov3_vit.test_modeling_dinov3_vit.Dinov3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.doge.test_modeling_doge.DogeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.donut.test_modeling_donut_swin.DonutSwinModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dory.test_modeling_dory.DoryModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dots1.test_modeling_dots1.Dots1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dots3_note.test_modeling_dots3_note.Dots3NoteAudio2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dots3_note.test_modeling_dots3_note.Dots3NoteTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.dots3_note.test_modeling_dots3_note.Dots3NoteVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.efficientloftr.test_modeling_efficientloftr.EfficientLoFTRModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.emu3.test_modeling_emu3.Emu3Vision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ergo.test_modeling_ergo.ErgoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ernie4_5.test_modeling_ernie4_5.Ernie4_5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ernie4_5_moe.test_modeling_ernie4_5_moe.Ernie4_5_MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ernie4_5_vl_moe.test_modeling_ernie4_5_vl_moe.Ernie4_5_VLMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.esmc.test_modeling_esmc.EsmcModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.eurobert.test_modeling_eurobert.EuroBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.exaone4.test_modeling_exaone4.Exaone4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.exaone4_5.test_modeling_exaone4_5.Exaone4_5_ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.exaone_moe.test_modeling_exaone_moe.ExaoneMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.falcon_h1.test_modeling_falcon_h1.FalconH1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.fast_vlm.test_modeling_fast_vlm.FastVlmForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.flex_olmo.test_modeling_flex_olmo.FlexOlmoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.flint.test_modeling_flint.FlintModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.florence2.test_modeling_florence2.Florence2ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.fun_asr_nano.test_modeling_fun_asr_nano.FunAsrNanoForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.fuyu.test_modeling_fuyu.FuyuModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma3.test_modeling_gemma3.Gemma3TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma3.test_modeling_gemma3.Gemma3Vision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma3n.test_modeling_gemma3n.Gemma3nTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma3n.test_modeling_gemma3n.Gemma3nVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma4.test_modeling_gemma4.Gemma4Audio2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma4.test_modeling_gemma4.Gemma4TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma4.test_modeling_gemma4.Gemma4Vision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # kernels-community/flash-attn2 has no build for this torch nightly on XPU
        'test_no_vision_bidirectional_attention_supports_flash_attention': {},
    },
    'tests.models.gemma4_unified.test_modeling_gemma4_unified.Gemma4UnifiedAudio2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma4_unified.test_modeling_gemma4_unified.Gemma4UnifiedTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gemma4_unified.test_modeling_gemma4_unified.Gemma4UnifiedVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm46v.test_modeling_glm46v.Glm46VModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm4_moe.test_modeling_glm4_moe.Glm4MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm4_moe_lite.test_modeling_glm4_moe_lite.Glm4MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm4v.test_modeling_glm4v.Glm4vModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm4v_moe.test_modeling_glm4v_moe.Glm4vMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
        # flex_attention backward under torch.compile on XPU
        'test_flex_attention_with_grads': {},
    },
    'tests.models.glm5_next.test_modeling_glm5_next.Glm5NextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm_image.test_modeling_glm_image.GlmImageModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm_moe_dsa.test_modeling_glm_moe_dsa.GlmMoeDsaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glm_ocr.test_modeling_glm_ocr.GlmOcrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.glmasr.test_modeling_glmasr.GlmAsrForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.got_ocr2.test_modeling_got_ocr2.GotOcr2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gpt_oss.test_modeling_gpt_oss.GptOssModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gradium_phonon_tts.test_modeling_gradium_phonon_tts.GradiumPhononTTSModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite4_vision.test_modeling_granite4_vision.Granite4VisionModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite_docling.test_modeling_granite_docling.GraniteDoclingModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite_speech.test_modeling_granite_speech.GraniteSpeechForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite_speech.test_processing_granite_speech.GraniteSpeechProcessorTest': {
        # test hard-codes a CUDA device
        'test_device_placement_1_cuda': {},
    },
    'tests.models.granite_speech_plus.test_modeling_granite_speech_plus.GraniteSpeechPlusForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granite_swa.test_modeling_granite_swa.GraniteSWAModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granitemoe_swa.test_modeling_granitemoe_swa.GraniteMoeSWAModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.granitemoehybrid.test_modeling_granitemoehybrid.GraniteMoeHybridIntegrationTest': {
        # integration logits differ from the expected values
        'test_model_logits_0_cpu': {},
    },
    'tests.models.granitemoehybrid.test_modeling_granitemoehybrid.GraniteMoeHybridModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.gte.test_modeling_gte.GteModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hgnet_v2.test_modeling_hgnet_v2.HGNetV2ForImageClassificationTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.higgs_audio_v2.test_modeling_higgs_audio_v2.HiggsAudioV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hrm_text.test_modeling_hrm_text.HrmTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hunyuan_v1_dense.test_modeling_hunyuan_v1_dense.HunYuanDenseV1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hunyuan_v1_moe.test_modeling_hunyuan_v1_moe.HunYuanMoEV1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hunyuan_vl.test_modeling_hunyuan_vl.HunYuanVLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hy_v3.test_modeling_hy_v3.HYV3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hy_v4.test_modeling_hy_v4.HYV4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hy_v4_vl.test_modeling_hy_v4_vl.HYV4VLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hyperclovax.test_modeling_hyperclovax.HyperCLOVAXModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.hyperclovax_vision_v2.test_modeling_hyperclovax_vision_v2.HyperCLOVAXVisionV2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling.test_modeling_inkling.InklingAudio2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling.test_modeling_inkling.InklingTextModelTests': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling.test_modeling_inkling.InklingVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling2.test_modeling_inkling2.Inkling2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling2.test_modeling_inkling2.Inkling2VisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling2_loop.test_modeling_inkling2_loop.Inkling2LoopTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.inkling2_loop.test_modeling_inkling2_loop.Inkling2LoopVisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.instructblip.test_modeling_instructblip.InstructBlipForConditionalGenerationDecoderOnlyTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.instructblipvideo.test_modeling_instructblipvideo.InstructBlipVideoForConditionalGenerationDecoderOnlyTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.internvl.test_modeling_internvl.InternVLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.jais2.test_modeling_jais2.Jais2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.janus.test_modeling_janus.JanusVisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.jina_embeddings_v3.test_modeling_jina_embeddings_v3.JinaEmbeddingsV3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kimi_k25.test_modeling_kimi_k25.Kimi_K25ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kimi_linear.test_modeling_kimi_linear.KimiLinearModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kolibri1.test_modeling_kolibri1.Kolibri1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kolibri1_1.test_modeling_kolibri1_1.Kolibri1_1ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kosmos2_5.test_modeling_kosmos2_5.Kosmos2_5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.kyutai_speech_to_text.test_modeling_kyutai_speech_to_text.KyutaiSpeechToTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.laguna.test_modeling_laguna.LagunaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lara_mini.test_modeling_lara_mini.LaraMiniModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lfm2.test_modeling_lfm2.Lfm2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lfm2_moe.test_modeling_lfm2_moe.Lfm2MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lfm2_vl.test_modeling_lfm2_vl.Lfm2VlModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lfm3.test_modeling_lfm3.Lfm3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lfm3_vl.test_modeling_lfm3_vl.Lfm3VlModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lighton_ocr.test_modeling_lighton_ocr.LightOnOcrForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llama.test_tokenization_llama.LlamaTokenizationTest': {
        # Hub gated repo: fails without a Hub token that has access
        'test_added_tokens_serialization': {},
        'test_chat_template_return_assistant_tokens_mask': {},
        'test_chat_template_return_assistant_tokens_mask_truncated': {},
        'test_local_files_only': {},
        'test_padding_side_in_kwargs': {},
        'test_truncation_side_in_kwargs': {},
    },
    'tests.models.llava.test_modeling_llava.LlavaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llava_next.test_modeling_llava_next.LlavaNextForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llava_next_video.test_modeling_llava_next_video.LlavaNextVideoForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llava_onevision.test_modeling_llava_onevision.LlavaOnevisionForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.llava_onevision1_5.test_modeling_llava_onevision1_5.LlavaOnevision15ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.longcat_flash.test_modeling_longcat_flash.LongcatFlashModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.lw_detr.test_modeling_lw_detr.LwDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mellum.test_modeling_mellum.MellumModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.metaclip_2.test_modeling_metaclip_2.MetaClip2ForImageClassificationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mimo_v2_flash.test_modeling_mimo_v2_flash.MiMoV2FlashModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minicpm3.test_modeling_minicpm3.MiniCPM3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minicpm5_moe.test_modeling_minicpm5_moe.MiniCPM5MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minicpm_ocr.test_modeling_minicpm_ocr.MiniCPMOcrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minicpmv4_6.test_modeling_minicpmv4_6.MiniCPMV4_6ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minicpmv4_7.test_modeling_minicpmv4_7.MiniCPMV4_7ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minimax.test_modeling_minimax.MiniMaxModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minimax_m2.test_modeling_minimax_m2.MiniMaxM2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.minimax_m3_vl.test_modeling_minimax_m3_vl.MiniMaxM3VLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ministral.test_modeling_ministral.MinistralModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ministral3.test_modeling_ministral3.Ministral3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mistral3.test_modeling_mistral3.Mistral3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mistral_large4.test_modeling_mistral_large4.MistralLarge4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mllama.test_modeling_mllama.MllamaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.mm_grounding_dino.test_modeling_mm_grounding_dino.MMGroundingDinoModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.modernbert_decoder.test_modeling_modernbert_decoder.ModernBertDecoderModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.modernvbert.test_modeling_modernvbert.ModernVBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.molmo2.test_modeling_molmo2.Molmo2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.molmo3.test_modeling_molmo3.Molmo3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.moonshine_streaming.test_modeling_moonshine_streaming.MoonshineStreamingModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.moss_transcribe_diarize.test_modeling_moss_transcribe_diarize.MossTranscribeDiarizeForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.muse_glimmer.test_modeling_muse_glimmer.MuseGlimmerVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.muse_spark.test_modeling_muse_spark.MuseSparkVision2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.musicflamingo.test_modeling_musicflamingo.MusicFlamingoForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nanochat.test_modeling_nanochat.NanoChatModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nemotron3_5_transcribe.test_modeling_nemotron3_5_transcribe.Nemotron3_5TranscribeForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nemotron3_diarization.test_modeling_nemotron3_diarization.Nemotron3DiarizationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nemotron_h.test_modeling_nemotron_h.NemotronHModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.neomme.test_modeling_neomme.NeoMMEForRetrievalModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.neomme.test_modeling_neomme.NeoMMEModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.nomic_bert.test_modeling_nomic_bert.NomicBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.olmo3.test_modeling_olmo3.Olmo3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.olmo_hybrid.test_modeling_olmo_hybrid.OlmoHybridModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.omniasr.test_modeling_omniasr.OmniASRForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.omniasr_ctc.test_modeling_omniasr_ctc.OmniASRForCTCModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.openai_privacy_filter.test_modeling_openai_privacy_filter.OpenAIPrivacyFilterModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ovis2.test_modeling_ovis2.Ovis2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ovis2_5.test_modeling_ovis2_5.Ovis2_5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.paddleocr_vl.test_modeling_paddleocr_vl.PaddleOCRVLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.paligemma.test_modeling_paligemma.PaliGemmaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.paligemma2.test_modeling_paligemma2.PaliGemma2ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pe_audio_video.test_modeling_pe_audio_video.PeAudioVideoEncoderTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
    },
    'tests.models.pe_video.test_modeling_pe_video.PeVideoEncoderTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
    },
    'tests.models.pe_video.test_modeling_pe_video.PeVideoModelTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_cpu_offload': {},
        'test_disk_offload_bin': {},
        'test_disk_offload_safetensors': {},
    },
    'tests.models.perception_lm.test_modeling_perception_lm.PerceptionLMForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pi0.test_modeling_pi0.PI0ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pi05.test_modeling_pi05.PI05ForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pixio.test_modeling_pixio.PixioModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pocket_tts.test_modeling_pocket_tts.PocketTTSModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_doclayout_v3.test_modeling_pp_doclayout_v3.PPDocLayoutV3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_doclayout_v4.test_modeling_pp_doclayout_v4.PPDocLayoutV4ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv5_mobile_rec.test_modeling_pp_ocrv5_mobile_rec.PPOCRV5MobileRecModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv5_server_rec.test_modeling_pp_ocrv5_server_rec.PPOCRV5ServerRecModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv6_medium_det.test_modeling_pp_ocrv6_medium_det.PPOCRV6MediumDetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv6_small_det.test_modeling_pp_ocrv6_small_det.PPOCRV6SmallDetModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv6_small_rec.test_modeling_pp_ocrv6_small_rec.PPOCRV6SmallRecModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.pp_ocrv6_tiny_rec.test_modeling_pp_ocrv6_tiny_rec.PPOCRV6TinyRecModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qianfan_ocr.test_modeling_qianfan_ocr.QianfanOCRModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2_5_omni.test_modeling_qwen2_5_omni.Qwen2_5OmniThinkerForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen2_audio.test_modeling_qwen2_audio.Qwen2AudioForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_5.test_modeling_qwen3_5.Qwen3_5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_5.test_modeling_qwen3_5.Qwen3_5TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_5_moe.test_modeling_qwen3_5_moe.Qwen3_5MoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_5_moe.test_modeling_qwen3_5_moe.Qwen3_5MoeTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_asr.test_modeling_qwen3_asr.Qwen3ASRForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_next.test_modeling_qwen3_next.Qwen3NextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_omni_moe.test_modeling_qwen3_omni_moe.Qwen3OmniMoeThinkerForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_vl.test_modeling_qwen3_vl.Qwen3VLModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen3_vl_moe.test_modeling_qwen3_vl_moe.Qwen3VLMoeModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen4.test_modeling_qwen4.Qwen4TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen4.test_modeling_qwen4.Qwen4VisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen4_exp.test_modeling_qwen4_exp.Qwen4ExpTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # padding-free path needs causal_conv1d, which has no XPU build
        'test_padding_free_matches_padded': {},
    },
    'tests.models.qwen4_exp.test_modeling_qwen4_exp.Qwen4ExpVisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.qwen4_moe.test_modeling_qwen4_moe.Qwen4MoeTextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
        # padding-free path needs causal_conv1d, which has no XPU build
        'test_padding_free_matches_padded': {},
    },
    'tests.models.qwen4_moe.test_modeling_qwen4_moe.Qwen4MoeVisionText2TextModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.rf_detr.test_modeling_rf_detr.RfDetrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.sapiens2.test_modeling_sapiens2.Sapiens2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.seed_oss.test_modeling_seed_oss.SeedOssModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.smollm3.test_modeling_smollm3.SmolLM3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.solar_open.test_modeling_solar_open.SolarOpenModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.step3p7.test_modeling_step3p7.Step3p7ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.t5gemma.test_modeling_t5gemma.T5GemmaEncoderOnlyModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.t5gemma.test_modeling_t5gemma.T5GemmaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.t5gemma2.test_modeling_t5gemma2.T5Gemma2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.timesfm.test_modeling_timesfm.TimesFmModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.timesfm2_5.test_modeling_timesfm2_5.TimesFm2_5ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ultrabert.test_modeling_ultrabert.UltrabertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.ultravbert.test_modeling_ultravbert.UltraVBertModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.unlimited_ocr.test_modeling_unlimited_ocr.UnlimitedOcrModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vaultgemma.test_modeling_vaultgemma.VaultGemmaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vibevoice.test_modeling_vibevoice.VibeVoiceForConditionalGenerationTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vibevoice_asr.test_modeling_vibevoice_asr.VibeVoiceAsrForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.video_llama_3.test_modeling_video_llama_3.VideoLlama3ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.videoprism.test_modeling_videoprism.VideoPrismForVideoClassificationTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.videoprism.test_modeling_videoprism.VideoPrismVisionModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vipllava.test_modeling_vipllava.VipLlavaForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.vjepa2.test_modeling_vjepa2.VJEPA2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.voxtral.test_modeling_voxtral.VoxtralForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.voxtral_realtime.test_modeling_voxtral_realtime.VoxtralRealtimeForConditionalGenerationModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.wavtokenizer.test_modeling_wavtokenizer.WavTokenizerModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.weathernext2.test_modeling_weathernext2.WeatherNext2ModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.xlstm.test_modeling_xlstm.xLSTMModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.youtu.test_modeling_youtu.YoutuModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.models.zaya.test_modeling_zaya.ZayaModelTest': {
        'test_torch_save_load': { 'link': 'https://github.com/pytorch/pytorch/pull/204437' },
    },
    'tests.test_tokenization_mistral_common.TestMistralCommonBackend': {
        # mistral-common load_image() no longer accepts url=
        'test_apply_chat_template_with_image': {},
        'test_batch_apply_chat_template': {},
        'test_batch_apply_chat_template_images': {},
    },
    'tests.utils.test_cache_utils.CacheHardIntegrationTest': {
        # static cache with CUDA graphs on XPU
        'test_chunked_prefill_initializes_static_cache_eagerly': {},
    },
    'tests.utils.test_cache_utils.CacheTest': {
        # CPU/disk offload (accelerate hooks) with an XPU model
        'test_offloaded_cache_prefetches_across_linear_attention_layers': {},
    },
    'tests.utils.test_core_model_loading.TestConvertAndLoadStateDict': {
        # fp8-quantized qkv/rope weight conversion leaves extra keys
        'test_qkv_chunk_rope_permute_with_fp8_quantization': {},
    },
    'tests.utils.test_modeling_rope_utils.RopeTest': {
        # RoPE tensors stay on CPU while the model runs on XPU
        'test_dynamic_rope_resets_after_long_sequence_nested_0': {},
        'test_dynamic_rope_resets_after_long_sequence_nested_1': {},
        'test_longrope_rope_numerically': {},
        'test_longrope_rope_numerically_nested_0': {},
        'test_longrope_rope_numerically_nested_1': {},
    },
    'tests.utils.test_modeling_utils.TestAttentionImplementation': {
        # kernels-community/flash-attn2 has no build for this torch nightly on XPU
        'test_kernels_fallback': {},
    },
}

new_failures = []
known_failures = []
new_passes = []
issue_passes = []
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
    if f"{classname}::{name}" in issue_cases and not is_known_failure(classname, name):
        return f"[issue]({issue_cases[f'{classname}::{name}']})"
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
                in_issue = f"{classname}::{name}" in issue_cases
                if result not in ["passed", "skipped"]:
                    if is_known_failure(classname, name) or in_issue:
                        known_failures.append(case)
                    else:
                        new_failures.append(case)
                else:
                    if is_known_failure(classname, name):
                        new_passes.append(case)
                    elif in_issue and result == "passed":
                        issue_passes.append(case)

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

if issue_passes:
    print_break(printed)
    print("### Passing cases of open skip issues")
    print_cases(issue_passes)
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
