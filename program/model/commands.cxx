// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz speech command programs: talker prefill, per-frame code
// predictor + talker decode, streaming codec decode, and voice upload.
// All dynamic request extents live in the 16-word work header.

#include "talker.cxx"
#include "prefill.cxx"
#include "codec.cxx"
#include "base.cxx"

#include <loomcxx/command.h>

// --- Prefill stage -------------------------------------------------------

[[loom::command_program, loom::symbol("qwen_tts_prefill")]]
void qwen_tts_prefill(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  auto* hidden_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* text_in_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * kTalkerDim});
  auto text_in = loom::buffer::root(text_in_storage);
  auto* proj1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * kTalkerDim});
  auto proj1 = loom::buffer::root(proj1_storage);
  auto* proj2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{1024 * kTalkerDim});
  auto proj2 = loom::buffer::root(proj2_storage);
  auto* normed_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim});
  auto q_proj = loom::buffer::root(q_storage);
  auto* qp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim});
  auto q_prepared = loom::buffer::root(qp_storage);
  auto* attn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerDim});
  auto attn_out = loom::buffer::root(attn_storage);
  auto* k_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerKvHeads * kHeadDim});
  auto k_proj = loom::buffer::root(k_storage);
  auto* v_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerKvHeads * kHeadDim});
  auto v_proj = loom::buffer::root(v_storage);
  auto* gate_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn});
  auto gate_buf = loom::buffer::root(gate_storage);
  auto* up_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn});
  auto up_buf = loom::buffer::root(up_storage);
  auto* fc_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerFfn});
  auto fc_buf = loom::buffer::root(fc_storage);
  auto* last_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto last_hidden = loom::buffer::root(last_storage);
  auto* logits_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerVocab});
  auto logits = loom::buffer::root(logits_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kMaxPromptTokens * kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);

  auto text_w = loom::command::parameter<
      loom::type::shape<151936, 2048>, const BFloat>(
      parameters, "talker.model.text_embedding.weight");
  auto fc1w = loom::command::parameter<
      loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc1.weight");
  auto fc1b = loom::command::parameter<
      loom::type::shape<2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc1.bias");
  auto fc2w = loom::command::parameter<
      loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc2.weight");
  auto fc2b = loom::command::parameter<
      loom::type::shape<2048>, const BFloat>(
      parameters, "talker.text_projection.linear_fc2.bias");
  auto codec_embed = loom::command::parameter<
      loom::type::shape<3072, 2048>, const BFloat>(
      parameters, "talker.model.codec_embedding.weight");
  auto text_w_base = loom::command::base(text_w);
  auto codec_embed_base = loom::command::base(codec_embed);
  auto fc1w_base = loom::command::base(fc1w);
  auto fc1b_base = loom::command::base(fc1b);
  auto fc2w_base = loom::command::base(fc2w);
  auto fc2b_base = loom::command::base(fc2b);

  loom::kernel::launch<tts_prefill_embed_tokens>(
      work, loom::buffer::cast<const unsigned char>(requests), text_w_base,
      text_in);
  loom::kernel::launch<qwen_tts_lin_tp1>(
      work, loom::buffer::cast<const BFloat>(text_in), fc1w_base, fc1b_base,
      fc1w_base, proj1, -2);
  loom::kernel::launch<qwen_tts_lin_tp2>(
      work, loom::buffer::cast<const BFloat>(proj1), fc2w_base, fc2b_base,
      fc2w_base, proj2, -2);
  loom::kernel::launch<tts_prefill_assemble>(
      work, loom::buffer::cast<const unsigned char>(requests), streams,
      conditioning, loom::buffer::cast<const BFloat>(proj2),
      codec_embed_base, hidden);

  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kTalkerLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "talker.model.layers.{}.input_layernorm.weight", layer);
    auto qw = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
    auto ow = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "talker.model.layers.{}.post_attention_layernorm.weight", layer);
    auto gw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
    auto uw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
    auto dw = loom::command::parameter<loom::type::shape<2048, 6144>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
    Offset layer_offset = loom::index::scale(
        layer, Offset{static_cast<unsigned long long>(kTalkerKvLayerBytes)});
    auto qw_base = loom::command::base(qw);
    auto kw_base = loom::command::base(kw);
    auto vw_base = loom::command::base(vw);
    auto ow_base = loom::command::base(ow);
    auto gw_base = loom::command::base(gw);
    auto uw_base = loom::command::base(uw);
    auto dw_base = loom::command::base(dw);
    auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
    auto normed_const = loom::buffer::cast<const BFloat>(normed);

    loom::kernel::launch<qwen_tts_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln1), normed, -1);
    loom::kernel::launch<qwen_tts_lin_q>(
        work, normed_const, qw_base, qw_base, qw_base, q_proj, -1);
    loom::kernel::launch<qwen_tts_lin_kv>(
        work, normed_const, kw_base, kw_base, kw_base, k_proj, -1);
    loom::kernel::launch<qwen_tts_lin_kv>(
        work, normed_const, vw_base, vw_base, vw_base, v_proj, -1);
    loom::kernel::launch<qwen_tts_dec_q_prepare>(
        work, q_proj, loom::command::base(qn), q_prepared, -1, -1);
    loom::kernel::launch<qwen_tts_dec_kv_prepare>(
        work, k_proj, v_proj, loom::command::base(kn), streams, layer_offset,
        -1, -1);
    loom::kernel::launch<qwen_tts_dec_attn_weights>(
        work, q_prepared, streams, layer_offset, attn_weights, -1, -1);
    loom::kernel::launch<qwen_tts_dec_attn_values>(
        work, loom::buffer::cast<const float>(attn_weights), streams,
        layer_offset, attn_out, -1, -1);
    loom::kernel::launch<qwen_tts_lin_o>(
        work, loom::buffer::cast<const BFloat>(attn_out), ow_base, ow_base,
        hidden_const, hidden, -1);
    loom::kernel::launch<qwen_tts_dec_rmsnorm>(
        work, hidden_const, loom::command::base(ln2), normed, -1);
    loom::kernel::launch<qwen_tts_lin_gate>(
        work, normed_const, gw_base, gw_base, gw_base, gate_buf, -1);
    loom::kernel::launch<qwen_tts_lin_up>(
        work, normed_const, uw_base, uw_base, uw_base, up_buf, -1);
    loom::kernel::launch<qwen_tts_dec_swiglu>(
        work, loom::buffer::cast<const BFloat>(gate_buf),
        loom::buffer::cast<const BFloat>(up_buf), fc_buf, -1);
    loom::kernel::launch<qwen_tts_lin_down>(
        work, loom::buffer::cast<const BFloat>(fc_buf), dw_base, dw_base,
        hidden_const, hidden, -1);
  }

  auto final_norm = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "talker.model.norm.weight");
  auto codec_head = loom::command::parameter<loom::type::shape<3072, 2048>, const BFloat>(
      parameters, "talker.codec_head.weight");
  auto head_base = loom::command::base(codec_head);
  loom::kernel::launch<qwen_tts_dec_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(hidden),
      loom::command::base(final_norm), normed, -1);
  loom::kernel::launch<qwen_tts_select_last>(
      work, loom::buffer::cast<const BFloat>(normed), last_hidden, -1, 2048);
  loom::kernel::launch<tts_store_past_hidden>(
      work, streams, loom::buffer::cast<const BFloat>(last_hidden));
  loom::kernel::launch<qwen_tts_lin_codec_head>(
      work, loom::buffer::cast<const BFloat>(last_hidden), head_base, head_base,
      head_base, logits, 1);
  loom::kernel::launch<tts_sample_talker>(
      work, loom::buffer::cast<const unsigned char>(requests), streams,
      loom::buffer::cast<const BFloat>(logits), output, 0);
  loom::kernel::launch<tts_store_output_embedding>(
      work, streams, codec_embed_base,
      loom::buffer::cast<const unsigned char>(output));
}

// --- Per-frame code predictor + talker decode stage ---------------------

[[loom::command_program, loom::symbol("qwen_tts_predictor")]]
void qwen_tts_predictor(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)conditioning;
  // Predictor prefill (2 tokens).
  auto* pin_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerDim});
  auto pred_in = loom::buffer::root(pin_storage);
  auto* ph2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorDim});
  auto pred_h2 = loom::buffer::root(ph2_storage);
  auto* pn2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorDim});
  auto pred_n2 = loom::buffer::root(pn2_storage);
  auto* pq2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerDim});
  auto pred_q2 = loom::buffer::root(pq2_storage);
  auto* pk2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerKvHeads * kHeadDim});
  auto pred_k2 = loom::buffer::root(pk2_storage);
  auto* pv2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerKvHeads * kHeadDim});
  auto pred_v2 = loom::buffer::root(pv2_storage);
  auto* pqp2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerDim});
  auto pred_qp2 = loom::buffer::root(pqp2_storage);
  auto* pa2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kTalkerDim});
  auto pred_a2 = loom::buffer::root(pa2_storage);
  auto* pg2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_gate2 = loom::buffer::root(pg2_storage);
  auto* pu2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_up2 = loom::buffer::root(pu2_storage);
  auto* pf2_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{2 * kPredictorFfn});
  auto pred_fc2 = loom::buffer::root(pf2_storage);
  auto* paw2_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{2 * kTalkerHeads * kContextCapacity});
  auto pred_aw2 = loom::buffer::root(paw2_storage);
  // Single-token predictor step buffers.
  auto* pe_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto pred_emb = loom::buffer::root(pe_storage);
  auto* ph1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_h1 = loom::buffer::root(ph1_storage);
  auto* pn1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_n1 = loom::buffer::root(pn1_storage);
  auto* pq1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto pred_q1 = loom::buffer::root(pq1_storage);
  auto* pk1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto pred_k1 = loom::buffer::root(pk1_storage);
  auto* pv1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto pred_v1 = loom::buffer::root(pv1_storage);
  auto* pqp1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto pred_qp1 = loom::buffer::root(pqp1_storage);
  auto* pa1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto pred_a1 = loom::buffer::root(pa1_storage);
  auto* pg1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorFfn});
  auto pred_gate1 = loom::buffer::root(pg1_storage);
  auto* pu1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorFfn});
  auto pred_up1 = loom::buffer::root(pu1_storage);
  auto* pf1_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorFfn});
  auto pred_fc1 = loom::buffer::root(pf1_storage);
  auto* plast_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kPredictorDim});
  auto pred_last = loom::buffer::root(plast_storage);
  auto* plog_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kCodecVocab});
  auto pred_logits = loom::buffer::root(plog_storage);
  auto* partial_out_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks * kHeadDim});
  auto partial_out = loom::buffer::root(partial_out_storage);
  auto* partial_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_max = loom::buffer::root(partial_max_storage);
  auto* partial_sum_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_sum = loom::buffer::root(partial_sum_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);
  auto* tsum_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_sum = loom::buffer::root(tsum_storage);
  auto requests_const = loom::buffer::cast<const unsigned char>(requests);
  auto mtp_w = loom::command::parameter<
      loom::type::shape<1024, 2048>, const BFloat>(
      parameters, "talker.code_predictor.small_to_mtp_projection.weight");
  auto mtp_b = loom::command::parameter<
      loom::type::shape<1024>, const BFloat>(
      parameters, "talker.code_predictor.small_to_mtp_projection.bias");
  auto mtp_w_base = loom::command::base(mtp_w);
  auto mtp_b_base = loom::command::base(mtp_b);
  auto pred_norm_w = loom::command::parameter<
      loom::type::shape<1024>, const BFloat>(
      parameters, "talker.code_predictor.model.norm.weight");
  auto pred_norm_base = loom::command::base(pred_norm_w);

  // 1. Code predictor prefill: [past_hidden, codec_embedding[t_f]] -> 2 tokens.
  loom::kernel::launch<tts_build_pred_input>(work, streams, pred_in);
  loom::kernel::launch<qwen_tts_lin_mtp>(
      work, loom::buffer::cast<const BFloat>(pred_in), mtp_w_base, mtp_b_base,
      mtp_w_base, pred_h2, 2);
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kPredictorLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.input_layernorm.weight",
        layer);
    auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
        parameters,
        "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight",
        layer);
    auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight",
        layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight",
        layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight",
        layer);
    auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight",
        layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight",
        layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight",
        layer);
    auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight",
        layer);
    auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.mlp.up_proj.weight",
        layer);
    auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
        parameters, "talker.code_predictor.model.layers.{}.mlp.down_proj.weight",
        layer);
    Offset layer_offset =
        Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
        loom::index::scale(layer,
                           Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
    auto qw_base = loom::command::base(qw);
    auto kw_base = loom::command::base(kw);
    auto vw_base = loom::command::base(vw);
    auto ow_base = loom::command::base(ow);
    auto gw_base = loom::command::base(gw);
    auto uw_base = loom::command::base(uw);
    auto dw_base = loom::command::base(dw);
    auto h_const = loom::buffer::cast<const BFloat>(pred_h2);
    auto n_const = loom::buffer::cast<const BFloat>(pred_n2);
    loom::kernel::launch<qwen_tts_pred_rmsnorm>(
        work, h_const, loom::command::base(ln1), pred_n2, 2);
    loom::kernel::launch<qwen_tts_lin_pq>(
        work, n_const, qw_base, qw_base, qw_base, pred_q2, 2);
    loom::kernel::launch<qwen_tts_lin_pkv>(
        work, n_const, kw_base, kw_base, kw_base, pred_k2, 2);
    loom::kernel::launch<qwen_tts_lin_pkv>(
        work, n_const, vw_base, vw_base, vw_base, pred_v2, 2);
    loom::kernel::launch<qwen_tts_dec_q_prepare>(
        work, pred_q2, loom::command::base(qn), pred_qp2, 2, 0);
    loom::kernel::launch<qwen_tts_dec_kv_prepare>(
        work, pred_k2, pred_v2, loom::command::base(kn), streams,
        layer_offset, 2, 0);
    loom::kernel::launch<qwen_tts_dec_attn_weights>(
        work, pred_qp2, streams, layer_offset, pred_aw2, 2, 0);
    loom::kernel::launch<qwen_tts_dec_attn_values>(
        work, loom::buffer::cast<const float>(pred_aw2), streams,
        layer_offset, pred_a2, 2, 0);
    loom::kernel::launch<qwen_tts_lin_po>(
        work, loom::buffer::cast<const BFloat>(pred_a2), ow_base, ow_base,
        h_const, pred_h2, 2);
    loom::kernel::launch<qwen_tts_pred_rmsnorm>(
        work, h_const, loom::command::base(ln2), pred_n2, 2);
    loom::kernel::launch<qwen_tts_lin_pgate>(
        work, n_const, gw_base, gw_base, gw_base, pred_gate2, 2);
    loom::kernel::launch<qwen_tts_lin_pgate>(
        work, n_const, uw_base, uw_base, uw_base, pred_up2, 2);
    loom::kernel::launch<qwen_tts_pred_swiglu>(
        work, loom::buffer::cast<const BFloat>(pred_gate2),
        loom::buffer::cast<const BFloat>(pred_up2), pred_fc2, 2);
    loom::kernel::launch<qwen_tts_lin_pdown>(
        work, loom::buffer::cast<const BFloat>(pred_fc2), dw_base, dw_base,
        h_const, pred_h2, 2);
  }
  auto lm0 = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
      parameters, "talker.code_predictor.lm_head.0.weight");
  auto lm0_base = loom::command::base(lm0);
  loom::kernel::launch<qwen_tts_pred_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(pred_h2), pred_norm_base, pred_n2,
      2);
  loom::kernel::launch<qwen_tts_select_last>(
      work, loom::buffer::cast<const BFloat>(pred_n2), pred_last, 2, 1024);
  loom::kernel::launch<qwen_tts_lin_plm>(
      work, loom::buffer::cast<const BFloat>(pred_last), lm0_base, lm0_base,
      lm0_base, pred_logits, 1);
  loom::kernel::launch<tts_sample_predictor>(
      work, requests_const, streams, loom::buffer::cast<const BFloat>(pred_logits),
      1);

  // 2. Remaining 14 codebook steps.
  [[loom::unroll]] for (Index g = Index{1}; g < Index{15}; g = g + Index{1}) {
    auto embed_w = loom::command::parameter<
        loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "talker.code_predictor.model.codec_embedding.{}.weight",
        g - Index{1});
    auto embed_base = loom::command::base(embed_w);
    auto lm = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
        parameters, "talker.code_predictor.lm_head.{}.weight", g);
    auto lm_base = loom::command::base(lm);
    int code_slot_i = loom::index::cast<int>(g);
    int pos_i = loom::index::cast<int>(g + Index{1});
    int next_slot_i = loom::index::cast<int>(g + Index{1});
    loom::kernel::launch<tts_pred_embed_token>(
        work, streams, embed_base, pred_emb, code_slot_i);
    loom::kernel::launch<qwen_tts_lin_mtp>(
        work, loom::buffer::cast<const BFloat>(pred_emb), mtp_w_base,
        mtp_b_base, mtp_w_base, pred_h1, 1);
    [[loom::unroll]] for (Index layer = Index{0};
                          layer < Index{kPredictorLayers};
                          layer = layer + Index{1}) {
      auto ln1 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.input_layernorm.weight", layer);
      auto ln2 = loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.post_attention_layernorm.weight",
          layer);
      auto qw = loom::command::parameter<loom::type::shape<2048, 1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.q_proj.weight", layer);
      auto kw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.k_proj.weight", layer);
      auto vw = loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.v_proj.weight", layer);
      auto ow = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.o_proj.weight", layer);
      auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.q_norm.weight", layer);
      auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.self_attn.k_norm.weight", layer);
      auto gw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.mlp.gate_proj.weight", layer);
      auto uw = loom::command::parameter<loom::type::shape<3072, 1024>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.mlp.up_proj.weight", layer);
      auto dw = loom::command::parameter<loom::type::shape<1024, 3072>, const BFloat>(
          parameters,
          "talker.code_predictor.model.layers.{}.mlp.down_proj.weight", layer);
      Offset layer_offset =
          Offset{static_cast<unsigned long long>(kPredictorKvOffset)} +
          loom::index::scale(layer,
                             Offset{static_cast<unsigned long long>(kPredictorKvLayerBytes)});
      auto qw_base = loom::command::base(qw);
      auto kw_base = loom::command::base(kw);
      auto vw_base = loom::command::base(vw);
      auto ow_base = loom::command::base(ow);
      auto gw_base = loom::command::base(gw);
      auto uw_base = loom::command::base(uw);
      auto dw_base = loom::command::base(dw);
      auto h_const = loom::buffer::cast<const BFloat>(pred_h1);
      auto n_const = loom::buffer::cast<const BFloat>(pred_n1);
      loom::kernel::launch<qwen_tts_pred_rmsnorm>(
          work, h_const, loom::command::base(ln1), pred_n1, 1);
      loom::kernel::launch<qwen_tts_lin_pq>(
          work, n_const, qw_base, qw_base, qw_base, pred_q1, 1);
      loom::kernel::launch<qwen_tts_lin_pkv>(
          work, n_const, kw_base, kw_base, kw_base, pred_k1, 1);
      loom::kernel::launch<qwen_tts_lin_pkv>(
          work, n_const, vw_base, vw_base, vw_base, pred_v1, 1);
      loom::kernel::launch<qwen_tts_dec_q_prepare>(
          work, pred_q1, loom::command::base(qn), pred_qp1, 1, pos_i);
      loom::kernel::launch<qwen_tts_dec_kv_prepare>(
          work, pred_k1, pred_v1, loom::command::base(kn), streams,
          layer_offset, 1, pos_i);
      loom::kernel::launch<qwen_tts_dec_decode_attn_stage1>(
          work, pred_qp1, streams, layer_offset, partial_out, partial_max,
          partial_sum, attn_weights, pos_i);
      loom::kernel::launch<qwen_tts_dec_decode_attn_stage2>(
          work, streams, layer_offset, partial_out, partial_max, partial_sum,
          attn_weights, pred_a1, pos_i);
      loom::kernel::launch<qwen_tts_lin_po>(
          work, loom::buffer::cast<const BFloat>(pred_a1), ow_base, ow_base,
          h_const, pred_h1, 1);
      loom::kernel::launch<qwen_tts_pred_rmsnorm>(
          work, h_const, loom::command::base(ln2), pred_n1, 1);
      loom::kernel::launch<qwen_tts_lin_pgate>(
          work, n_const, gw_base, gw_base, gw_base, pred_gate1, 1);
      loom::kernel::launch<qwen_tts_lin_pgate>(
          work, n_const, uw_base, uw_base, uw_base, pred_up1, 1);
      loom::kernel::launch<qwen_tts_pred_swiglu>(
          work, loom::buffer::cast<const BFloat>(pred_gate1),
          loom::buffer::cast<const BFloat>(pred_up1), pred_fc1, 1);
      loom::kernel::launch<qwen_tts_lin_pdown>(
          work, loom::buffer::cast<const BFloat>(pred_fc1), dw_base, dw_base,
          h_const, pred_h1, 1);
    }
    loom::kernel::launch<qwen_tts_pred_rmsnorm>(
        work, loom::buffer::cast<const BFloat>(pred_h1), pred_norm_base,
        pred_n1, 1);
    loom::kernel::launch<qwen_tts_select_last>(
        work, loom::buffer::cast<const BFloat>(pred_n1), pred_last, 1, 1024);
    loom::kernel::launch<qwen_tts_lin_plm>(
        work, loom::buffer::cast<const BFloat>(pred_last), lm_base, lm_base,
        lm_base, pred_logits, 1);
    loom::kernel::launch<tts_sample_predictor>(
        work, requests_const, streams,
        loom::buffer::cast<const BFloat>(pred_logits), next_slot_i);
  }

  // 3. Sum all 16 codec embeddings plus tts_pad embedding.
  auto e0 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.0.weight");
  auto e1 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.1.weight");
  auto e2 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.2.weight");
  auto e3 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.3.weight");
  auto e4 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.4.weight");
  auto e5 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.5.weight");
  auto e6 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.6.weight");
  auto e7 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.7.weight");
  auto e8 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.8.weight");
  auto e9 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.9.weight");
  auto e10 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.10.weight");
  auto e11 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.11.weight");
  auto e12 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.12.weight");
  auto e13 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.13.weight");
  auto e14 = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
      parameters, "talker.code_predictor.model.codec_embedding.14.weight");
  loom::kernel::launch<tts_sum_codec_embeddings>(
      work, streams,
      loom::command::base(e0), loom::command::base(e1),
      loom::command::base(e2), loom::command::base(e3),
      loom::command::base(e4), loom::command::base(e5),
      loom::command::base(e6), loom::command::base(e7),
      loom::command::base(e8), loom::command::base(e9),
      loom::command::base(e10), loom::command::base(e11),
      loom::command::base(e12), loom::command::base(e13),
      loom::command::base(e14), talker_sum);
  loom::kernel::launch<tts_store_talker_input>(
      work, streams, loom::buffer::cast<const BFloat>(talker_sum));
}

// --- Talker single-token decode stage -----------------------------------

[[loom::command_program, loom::symbol("qwen_tts_talker")]]
void qwen_tts_talker(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)conditioning;
  auto* partial_out_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks * kHeadDim});
  auto partial_out = loom::buffer::root(partial_out_storage);
  auto* partial_max_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_max = loom::buffer::root(partial_max_storage);
  auto* partial_sum_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kDecoderAttnBlocks});
  auto partial_sum = loom::buffer::root(partial_sum_storage);
  auto* attn_w_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kTalkerHeads * kContextCapacity});
  auto attn_weights = loom::buffer::root(attn_w_storage);
  // Talker single-token buffers.
  auto* tin_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_in = loom::buffer::root(tin_storage);
  auto* th_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_hidden = loom::buffer::root(th_storage);
  auto* tn_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_normed = loom::buffer::root(tn_storage);
  auto* tq_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_q = loom::buffer::root(tq_storage);
  auto* tk_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto talker_k = loom::buffer::root(tk_storage);
  auto* tv_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerKvHeads * kHeadDim});
  auto talker_v = loom::buffer::root(tv_storage);
  auto* tqp_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_qp = loom::buffer::root(tqp_storage);
  auto* ta_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_attn = loom::buffer::root(ta_storage);
  auto* tg_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerFfn});
  auto talker_gate = loom::buffer::root(tg_storage);
  auto* tu_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerFfn});
  auto talker_up = loom::buffer::root(tu_storage);
  auto* tf_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerFfn});
  auto talker_fc = loom::buffer::root(tf_storage);
  auto* tlast_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerDim});
  auto talker_last = loom::buffer::root(tlast_storage);
  auto* tlog_storage = loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
      Index{kTalkerVocab});
  auto talker_logits = loom::buffer::root(tlog_storage);

  auto requests_const = loom::buffer::cast<const unsigned char>(requests);
  auto talker_codec_embed = loom::command::parameter<
      loom::type::shape<3072, 2048>, const BFloat>(
      parameters, "talker.model.codec_embedding.weight");
  auto talker_codec_embed_base = loom::command::base(talker_codec_embed);
  // Talker single-token decode with codec head sampling.
  loom::kernel::launch<tts_copy_talker_input_from_stream>(
      work, streams, talker_hidden);
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kTalkerLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "talker.model.layers.{}.input_layernorm.weight", layer);
    auto qw = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_proj.weight", layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_proj.weight", layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.v_proj.weight", layer);
    auto ow = loom::command::parameter<loom::type::shape<2048, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.o_proj.weight", layer);
    auto qn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.q_norm.weight", layer);
    auto kn = loom::command::parameter<loom::type::shape<128>, const BFloat>(
        parameters, "talker.model.layers.{}.self_attn.k_norm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
        parameters, "talker.model.layers.{}.post_attention_layernorm.weight",
        layer);
    auto gw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.gate_proj.weight", layer);
    auto uw = loom::command::parameter<loom::type::shape<6144, 2048>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.up_proj.weight", layer);
    auto dw = loom::command::parameter<loom::type::shape<2048, 6144>, const BFloat>(
        parameters, "talker.model.layers.{}.mlp.down_proj.weight", layer);
    Offset layer_offset = loom::index::scale(
        layer, Offset{static_cast<unsigned long long>(kTalkerKvLayerBytes)});
    auto qw_base = loom::command::base(qw);
    auto kw_base = loom::command::base(kw);
    auto vw_base = loom::command::base(vw);
    auto ow_base = loom::command::base(ow);
    auto gw_base = loom::command::base(gw);
    auto uw_base = loom::command::base(uw);
    auto dw_base = loom::command::base(dw);
    auto h_const = loom::buffer::cast<const BFloat>(talker_hidden);
    auto n_const = loom::buffer::cast<const BFloat>(talker_normed);
    loom::kernel::launch<qwen_tts_dec_rmsnorm>(
        work, h_const, loom::command::base(ln1), talker_normed, 1);
    loom::kernel::launch<qwen_tts_lin_q>(
        work, n_const, qw_base, qw_base, qw_base, talker_q, 1);
    loom::kernel::launch<qwen_tts_lin_kv>(
        work, n_const, kw_base, kw_base, kw_base, talker_k, 1);
    loom::kernel::launch<qwen_tts_lin_kv>(
        work, n_const, vw_base, vw_base, vw_base, talker_v, 1);
    loom::kernel::launch<qwen_tts_dec_q_prepare>(
        work, talker_q, loom::command::base(qn), talker_qp, 1, -1);
    loom::kernel::launch<qwen_tts_dec_kv_prepare>(
        work, talker_k, talker_v, loom::command::base(kn), streams,
        layer_offset, 1, -1);
    loom::kernel::launch<qwen_tts_dec_decode_attn_stage1>(
        work, talker_qp, streams, layer_offset, partial_out, partial_max,
        partial_sum, attn_weights, -1);
    loom::kernel::launch<qwen_tts_dec_decode_attn_stage2>(
        work, streams, layer_offset, partial_out, partial_max, partial_sum,
        attn_weights, talker_attn, -1);
    loom::kernel::launch<qwen_tts_lin_o>(
        work, loom::buffer::cast<const BFloat>(talker_attn), ow_base, ow_base,
        h_const, talker_hidden, 1);
    loom::kernel::launch<qwen_tts_dec_rmsnorm>(
        work, h_const, loom::command::base(ln2), talker_normed, 1);
    loom::kernel::launch<qwen_tts_lin_gate>(
        work, n_const, gw_base, gw_base, gw_base, talker_gate, 1);
    loom::kernel::launch<qwen_tts_lin_up>(
        work, n_const, uw_base, uw_base, uw_base, talker_up, 1);
    loom::kernel::launch<qwen_tts_dec_swiglu>(
        work, loom::buffer::cast<const BFloat>(talker_gate),
        loom::buffer::cast<const BFloat>(talker_up), talker_fc, 1);
    loom::kernel::launch<qwen_tts_lin_down>(
        work, loom::buffer::cast<const BFloat>(talker_fc), dw_base, dw_base,
        h_const, talker_hidden, 1);
  }
  auto final_norm = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "talker.model.norm.weight");
  auto codec_head = loom::command::parameter<loom::type::shape<3072, 2048>, const BFloat>(
      parameters, "talker.codec_head.weight");
  auto head_base = loom::command::base(codec_head);
  loom::kernel::launch<qwen_tts_dec_rmsnorm>(
      work, loom::buffer::cast<const BFloat>(talker_hidden),
      loom::command::base(final_norm), talker_normed, 1);
  loom::kernel::launch<qwen_tts_select_last>(
      work, loom::buffer::cast<const BFloat>(talker_normed), talker_last, 1,
      2048);
  loom::kernel::launch<tts_store_past_hidden>(
      work, streams, loom::buffer::cast<const BFloat>(talker_last));
  loom::kernel::launch<qwen_tts_lin_codec_head>(
      work, loom::buffer::cast<const BFloat>(talker_last), head_base, head_base,
      head_base, talker_logits, 1);
  loom::kernel::launch<tts_sample_talker>(
      work, requests_const, streams,
      loom::buffer::cast<const BFloat>(talker_logits), output, 1);
  loom::kernel::launch<tts_store_output_embedding>(
      work, streams, talker_codec_embed_base,
      loom::buffer::cast<const unsigned char>(output));
}


// --- Streaming codec decode stage ---------------------------------------

[[loom::command_program, loom::symbol("qwen_tts_decode")]]
void qwen_tts_decode(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  constexpr long long kW = kDecodeMaxWindow;
  constexpr long long kC = kDecodeCompactMax;
  constexpr long long kT4 = kC * 4;
  // Quantizer and transformer scratch.
  auto* acc_first_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 256});
  auto acc_first = loom::buffer::root(acc_first_storage);
  auto* acc_rest_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 256});
  auto acc_rest = loom::buffer::root(acc_rest_storage);
  auto* quant_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 512});
  auto quant = loom::buffer::root(quant_storage);
  auto* pre_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto pre = loom::buffer::root(pre_storage);
  auto* th_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 512});
  auto t_hidden = loom::buffer::root(th_storage);
  auto* th2_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 512});
  auto t_hidden2 = loom::buffer::root(th2_storage);
  auto* tn_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 512});
  auto t_norm = loom::buffer::root(tn_storage);
  auto* tq_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_q = loom::buffer::root(tq_storage);
  auto* tk_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_k = loom::buffer::root(tk_storage);
  auto* tv_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_v = loom::buffer::root(tv_storage);
  auto* tqr_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_qr = loom::buffer::root(tqr_storage);
  auto* tkr_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_kr = loom::buffer::root(tkr_storage);
  auto* ta_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_attn = loom::buffer::root(ta_storage);
  auto* tbr_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 512});
  auto t_branch = loom::buffer::root(tbr_storage);
  auto* tgt_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_gate = loom::buffer::root(tgt_storage);
  auto* tup_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_up = loom::buffer::root(tup_storage);
  auto* tfc_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_fc = loom::buffer::root(tfc_storage);
  auto* taw_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 16 * kW});
  auto t_aw = loom::buffer::root(taw_storage);
  auto* tout_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kW * 1024});
  auto t_out = loom::buffer::root(tout_storage);
  auto* tout_red_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kC * 1024});
  auto t_out_red = loom::buffer::root(tout_red_storage);
  // Upsample scratch (compact decoder window only).
  auto* ur_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kT4 * 1024});
  auto u_res = loom::buffer::root(ur_storage);
  auto* ua_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kT4 * 1024});
  auto u_a = loom::buffer::root(ua_storage);
  auto* ub_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kT4 * 1024});
  auto u_b = loom::buffer::root(ub_storage);
  auto* upw_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kT4 * 4096});
  auto u_pw = loom::buffer::root(upw_storage);
  auto* d0_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kT4 * 1536});
  auto d0 = loom::buffer::root(d0_storage);
  // Three reusable channel-last scratch banks for the compact decoder stack.
  auto* big_a_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kC * 1920 * 96});
  auto big_a = loom::buffer::root(big_a_storage);
  auto* big_b_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kC * 1920 * 96});
  auto big_b = loom::buffer::root(big_b_storage);
  auto* big_c_storage = loom::buffer::alloca<float, loom::memory_space::global, 256>(
      Index{kC * 1920 * 96});
  auto big_c = loom::buffer::root(big_c_storage);

  // --- Quantizer decode ---
  auto qf_es = loom::command::parameter<loom::type::shape<2048, 256>, const float>(
      parameters, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum");
  auto qf_cu = loom::command::parameter<loom::type::shape<2048>, const float>(
      parameters, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage");
  auto qr0_es = loom::command::parameter<loom::type::shape<2048, 256>, const float>(
      parameters, "decoder.quantizer.rvq_rest.vq.layers.0._codebook.embedding_sum");
  auto qr0_cu = loom::command::parameter<loom::type::shape<2048>, const float>(
      parameters, "decoder.quantizer.rvq_rest.vq.layers.0._codebook.cluster_usage");
  auto qf_proj = loom::command::parameter<loom::type::shape<512, 256, 1>, const float>(
      parameters, "decoder.quantizer.rvq_first.output_proj.weight");
  auto qr_proj = loom::command::parameter<loom::type::shape<512, 256, 1>, const float>(
      parameters, "decoder.quantizer.rvq_rest.output_proj.weight");
  loom::kernel::launch<tts_codec_zero256>(work, acc_first);
  loom::kernel::launch<tts_codec_zero256>(work, acc_rest);
  loom::kernel::launch<tts_codec_codebook_acc>(
      work, streams, loom::command::base(qf_es), loom::command::base(qf_cu),
      acc_first, 0, 0);
  loom::kernel::launch<tts_codec_codebook_acc>(
      work, streams, loom::command::base(qr0_es), loom::command::base(qr0_cu),
      acc_rest, 1, 0);
  [[loom::unroll]] for (Index q = Index{1}; q < Index{15}; q = q + Index{1}) {
    auto es = loom::command::parameter<loom::type::shape<2048, 256>, const float>(
        parameters, "decoder.quantizer.rvq_rest.vq.layers.{}._codebook.embedding_sum", q);
    auto cu = loom::command::parameter<loom::type::shape<2048>, const float>(
        parameters, "decoder.quantizer.rvq_rest.vq.layers.{}._codebook.cluster_usage", q);
    int cb_idx = loom::index::cast<int>(q + Index{1});
    loom::kernel::launch<tts_codec_codebook_acc>(
        work, streams, loom::command::base(es), loom::command::base(cu),
        acc_rest, cb_idx, 1);
  }
  loom::kernel::launch<tts_codec_quantizer_out>(
      work, acc_first, acc_rest, loom::command::base(qf_proj),
      loom::command::base(qr_proj), quant);

  // --- Pre-conv and transformer ---
  auto pre_w = loom::command::parameter<loom::type::shape<1024, 512, 3>, const float>(
      parameters, "decoder.pre_conv.conv.weight");
  auto pre_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.pre_conv.conv.bias");
  loom::kernel::launch<tts_codec_pre_conv>(
      work, loom::buffer::cast<const float>(quant),
      loom::command::base(pre_w), loom::command::base(pre_b), pre);
  auto in_w = loom::command::parameter<loom::type::shape<512, 1024>, const float>(
      parameters, "decoder.pre_transformer.input_proj.weight");
  auto in_b = loom::command::parameter<loom::type::shape<512>, const float>(
      parameters, "decoder.pre_transformer.input_proj.bias");
  loom::kernel::launch<tts_codec_in_proj>(
      work, loom::buffer::cast<const float>(pre), loom::command::base(in_w),
      loom::command::base(in_b), t_hidden);
  [[loom::unroll]] for (Index layer = Index{0}; layer < Index{kCodecLayers};
                        layer = layer + Index{1}) {
    auto ln1 = loom::command::parameter<loom::type::shape<512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.input_layernorm.weight", layer);
    auto ln2 = loom::command::parameter<loom::type::shape<512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.post_attention_layernorm.weight", layer);
    auto qw = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.self_attn.q_proj.weight", layer);
    auto kw = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.self_attn.k_proj.weight", layer);
    auto vw = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.self_attn.v_proj.weight", layer);
    auto ow = loom::command::parameter<loom::type::shape<512, 1024>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.self_attn.o_proj.weight", layer);
    auto as = loom::command::parameter<loom::type::shape<512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.self_attn_layer_scale.scale", layer);
    auto gw = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.mlp.gate_proj.weight", layer);
    auto uw = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.mlp.up_proj.weight", layer);
    auto dw = loom::command::parameter<loom::type::shape<512, 1024>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.mlp.down_proj.weight", layer);
    auto ms = loom::command::parameter<loom::type::shape<512>, const float>(
        parameters, "decoder.pre_transformer.layers.{}.mlp_layer_scale.scale", layer);
    auto qw_b = loom::command::base(qw);
    auto kw_b = loom::command::base(kw);
    auto vw_b = loom::command::base(vw);
    auto ow_b = loom::command::base(ow);
    auto gw_b = loom::command::base(gw);
    auto uw_b = loom::command::base(uw);
    auto dw_b = loom::command::base(dw);
    loom::kernel::launch<tts_codec_rmsnorm>(
        work, loom::buffer::cast<const float>(t_hidden),
        loom::command::base(ln1), t_norm);
    loom::kernel::launch<tts_codec_q>(
        work, loom::buffer::cast<const float>(t_norm), qw_b, qw_b, t_q);
    loom::kernel::launch<tts_codec_k>(
        work, loom::buffer::cast<const float>(t_norm), kw_b, kw_b, t_k);
    loom::kernel::launch<tts_codec_v>(
        work, loom::buffer::cast<const float>(t_norm), vw_b, vw_b, t_v);
    loom::kernel::launch<tts_codec_rope>(work, t_q, t_qr);
    loom::kernel::launch<tts_codec_rope>(work, t_k, t_kr);
    loom::kernel::launch<tts_codec_attn_scores>(
        work, loom::buffer::cast<const float>(t_qr),
        loom::buffer::cast<const float>(t_kr), t_aw);
    loom::kernel::launch<tts_codec_attn_softmax>(work, t_aw);
    loom::kernel::launch<tts_codec_attn_values>(
        work, loom::buffer::cast<const float>(t_aw),
        loom::buffer::cast<const float>(t_v), t_attn);
    loom::kernel::launch<tts_codec_o>(
        work, loom::buffer::cast<const float>(t_attn), ow_b, ow_b, t_branch);
    loom::kernel::launch<tts_codec_residual_scale>(
        work, loom::buffer::cast<const float>(t_hidden),
        loom::buffer::cast<const float>(t_branch), loom::command::base(as),
        t_hidden2);
    loom::kernel::launch<tts_codec_rmsnorm>(
        work, loom::buffer::cast<const float>(t_hidden2),
        loom::command::base(ln2), t_norm);
    loom::kernel::launch<tts_codec_gate>(
        work, loom::buffer::cast<const float>(t_norm), gw_b, gw_b, t_gate);
    loom::kernel::launch<tts_codec_up>(
        work, loom::buffer::cast<const float>(t_norm), uw_b, uw_b, t_up);
    loom::kernel::launch<tts_codec_swiglu>(
        work, loom::buffer::cast<const float>(t_gate),
        loom::buffer::cast<const float>(t_up), t_fc);
    loom::kernel::launch<tts_codec_down>(
        work, loom::buffer::cast<const float>(t_fc), dw_b, dw_b, t_branch);
    loom::kernel::launch<tts_codec_residual_scale>(
        work, loom::buffer::cast<const float>(t_hidden2),
        loom::buffer::cast<const float>(t_branch), loom::command::base(ms),
        t_hidden);
  }
  auto post_norm = loom::command::parameter<loom::type::shape<512>, const float>(
      parameters, "decoder.pre_transformer.norm.weight");
  auto out_w = loom::command::parameter<loom::type::shape<1024, 512>, const float>(
      parameters, "decoder.pre_transformer.output_proj.weight");
  auto out_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.pre_transformer.output_proj.bias");
  loom::kernel::launch<tts_codec_rmsnorm>(
      work, loom::buffer::cast<const float>(t_hidden),
      loom::command::base(post_norm), t_norm);
  loom::kernel::launch<tts_codec_out_proj>(
      work, loom::buffer::cast<const float>(t_norm), loom::command::base(out_w),
      loom::command::base(out_b), t_out);
  loom::kernel::launch<tts_codec_slice_rows>(
      work, loom::buffer::cast<const float>(t_out), t_out_red);

  auto up0_w = loom::command::parameter<loom::type::shape<1024, 1024, 2>, const float>(
      parameters, "decoder.upsample.0.0.conv.weight");
  auto up0_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.0.conv.bias");
  loom::kernel::launch<tts_codec_up0>(
      work, loom::buffer::cast<const float>(t_out_red),
      loom::command::base(up0_w), loom::command::base(up0_b), u_res);
  auto cn0_dw_w = loom::command::parameter<loom::type::shape<1024, 1, 7>, const float>(
      parameters, "decoder.upsample.0.1.dwconv.conv.weight");
  auto cn0_dw_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.1.dwconv.conv.bias");
  auto cn0_nw = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.1.norm.weight");
  auto cn0_nb = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.1.norm.bias");
  auto cn0_pw1w = loom::command::parameter<loom::type::shape<4096, 1024>, const float>(
      parameters, "decoder.upsample.0.1.pwconv1.weight");
  auto cn0_pw1b = loom::command::parameter<loom::type::shape<4096>, const float>(
      parameters, "decoder.upsample.0.1.pwconv1.bias");
  auto cn0_pw2w = loom::command::parameter<loom::type::shape<1024, 4096>, const float>(
      parameters, "decoder.upsample.0.1.pwconv2.weight");
  auto cn0_pw2b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.1.pwconv2.bias");
  auto cn0_gamma = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.0.1.gamma");
  loom::kernel::launch<tts_codec_cn2_dw>(
      work, loom::buffer::cast<const float>(u_res),
      loom::command::base(cn0_dw_w), loom::command::base(cn0_dw_b), u_a);
  loom::kernel::launch<tts_codec_cn2_layernorm>(
      work, loom::buffer::cast<const float>(u_a),
      loom::command::base(cn0_nw), loom::command::base(cn0_nb), u_b);
  loom::kernel::launch<tts_codec_cn2_pw1>(
      work, loom::buffer::cast<const float>(u_b),
      loom::command::base(cn0_pw1w), loom::command::base(cn0_pw1b), u_pw);
  loom::kernel::launch<tts_codec_cn2_pw2>(
      work, loom::buffer::cast<const float>(u_pw),
      loom::command::base(cn0_pw2w), loom::command::base(cn0_pw2b), u_a);
  loom::kernel::launch<tts_codec_cn2_add>(
      work, loom::buffer::cast<const float>(u_res),
      loom::buffer::cast<const float>(u_a), loom::command::base(cn0_gamma), u_b);

  auto up1_w = loom::command::parameter<loom::type::shape<1024, 1024, 2>, const float>(
      parameters, "decoder.upsample.1.0.conv.weight");
  auto up1_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.0.conv.bias");
  loom::kernel::launch<tts_codec_up1>(
      work, loom::buffer::cast<const float>(u_b),
      loom::command::base(up1_w), loom::command::base(up1_b), u_res);
  auto cn1_dw_w = loom::command::parameter<loom::type::shape<1024, 1, 7>, const float>(
      parameters, "decoder.upsample.1.1.dwconv.conv.weight");
  auto cn1_dw_b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.1.dwconv.conv.bias");
  auto cn1_nw = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.1.norm.weight");
  auto cn1_nb = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.1.norm.bias");
  auto cn1_pw1w = loom::command::parameter<loom::type::shape<4096, 1024>, const float>(
      parameters, "decoder.upsample.1.1.pwconv1.weight");
  auto cn1_pw1b = loom::command::parameter<loom::type::shape<4096>, const float>(
      parameters, "decoder.upsample.1.1.pwconv1.bias");
  auto cn1_pw2w = loom::command::parameter<loom::type::shape<1024, 4096>, const float>(
      parameters, "decoder.upsample.1.1.pwconv2.weight");
  auto cn1_pw2b = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.1.pwconv2.bias");
  auto cn1_gamma = loom::command::parameter<loom::type::shape<1024>, const float>(
      parameters, "decoder.upsample.1.1.gamma");
  loom::kernel::launch<tts_codec_cn_dw>(
      work, loom::buffer::cast<const float>(u_res),
      loom::command::base(cn1_dw_w), loom::command::base(cn1_dw_b), u_a);
  loom::kernel::launch<tts_codec_layernorm>(
      work, loom::buffer::cast<const float>(u_a),
      loom::command::base(cn1_nw), loom::command::base(cn1_nb), u_b);
  loom::kernel::launch<tts_codec_cn_pw1>(
      work, loom::buffer::cast<const float>(u_b),
      loom::command::base(cn1_pw1w), loom::command::base(cn1_pw1b), u_pw);
  loom::kernel::launch<tts_codec_cn_pw2>(
      work, loom::buffer::cast<const float>(u_pw),
      loom::command::base(cn1_pw2w), loom::command::base(cn1_pw2b), u_a);
  loom::kernel::launch<tts_codec_convnext_add>(
      work, loom::buffer::cast<const float>(u_res),
      loom::buffer::cast<const float>(u_a), loom::command::base(cn1_gamma), u_b);

  auto dec0_w = loom::command::parameter<loom::type::shape<1536, 1024, 7>, const float>(
      parameters, "decoder.decoder.0.conv.weight");
  auto dec0_b = loom::command::parameter<loom::type::shape<1536>, const float>(
      parameters, "decoder.decoder.0.conv.bias");
  loom::kernel::launch<tts_codec_dec0>(
      work, loom::buffer::cast<const float>(u_b),
      loom::command::base(dec0_w), loom::command::base(dec0_b), d0);

  // Decoder block 1: 1536 -> 768, upsample x8.
  auto b1_s0a = loom::command::parameter<loom::type::shape<1536>, const float>(
      parameters, "decoder.decoder.1.block.0.alpha");
  auto b1_s0b = loom::command::parameter<loom::type::shape<1536>, const float>(
      parameters, "decoder.decoder.1.block.0.beta");
  auto b1_tcw = loom::command::parameter<loom::type::shape<1536, 768, 16>, const float>(
      parameters, "decoder.decoder.1.block.1.conv.weight");
  auto b1_tcb = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.1.conv.bias");
  loom::kernel::launch<tts_codec_snake_1536>(
      work, loom::buffer::cast<const float>(d0),
      loom::command::base(b1_s0a), loom::command::base(b1_s0b), big_a);
  loom::kernel::launch<tts_codec_b1_tc>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_tcw), loom::command::base(b1_tcb), big_b);

  auto b1_u2_a1a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.act1.alpha");
  auto b1_u2_a1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.act1.beta");
  auto b1_u2_c1w = loom::command::parameter<loom::type::shape<768, 768, 7>, const float>(
      parameters, "decoder.decoder.1.block.2.conv1.conv.weight");
  auto b1_u2_c1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.conv1.conv.bias");
  auto b1_u2_a2a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.act2.alpha");
  auto b1_u2_a2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.act2.beta");
  auto b1_u2_c2w = loom::command::parameter<loom::type::shape<768, 768, 1>, const float>(
      parameters, "decoder.decoder.1.block.2.conv2.conv.weight");
  auto b1_u2_c2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.2.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b1_u2_a1a), loom::command::base(b1_u2_a1b), big_a);
  loom::kernel::launch<tts_codec_b1_r_d1_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_u2_c1w), loom::command::base(b1_u2_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b1_u2_a2a), loom::command::base(b1_u2_a2b), big_a);
  loom::kernel::launch<tts_codec_b1_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_u2_c2w), loom::command::base(b1_u2_c2b), big_c);
  loom::kernel::launch<tts_codec_b1_resadd>(
      work, loom::buffer::cast<const float>(big_b),
      loom::buffer::cast<const float>(big_c), big_a);

  auto b1_u3_a1a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.act1.alpha");
  auto b1_u3_a1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.act1.beta");
  auto b1_u3_c1w = loom::command::parameter<loom::type::shape<768, 768, 7>, const float>(
      parameters, "decoder.decoder.1.block.3.conv1.conv.weight");
  auto b1_u3_c1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.conv1.conv.bias");
  auto b1_u3_a2a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.act2.alpha");
  auto b1_u3_a2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.act2.beta");
  auto b1_u3_c2w = loom::command::parameter<loom::type::shape<768, 768, 1>, const float>(
      parameters, "decoder.decoder.1.block.3.conv2.conv.weight");
  auto b1_u3_c2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.3.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_u3_a1a), loom::command::base(b1_u3_a1b), big_b);
  loom::kernel::launch<tts_codec_b1_r_d3_c1>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b1_u3_c1w), loom::command::base(b1_u3_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b1_u3_a2a), loom::command::base(b1_u3_a2b), big_b);
  loom::kernel::launch<tts_codec_b1_r_c2>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b1_u3_c2w), loom::command::base(b1_u3_c2b), big_c);
  loom::kernel::launch<tts_codec_b1_resadd>(
      work, loom::buffer::cast<const float>(big_a),
      loom::buffer::cast<const float>(big_c), big_b);

  auto b1_u4_a1a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.act1.alpha");
  auto b1_u4_a1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.act1.beta");
  auto b1_u4_c1w = loom::command::parameter<loom::type::shape<768, 768, 7>, const float>(
      parameters, "decoder.decoder.1.block.4.conv1.conv.weight");
  auto b1_u4_c1b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.conv1.conv.bias");
  auto b1_u4_a2a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.act2.alpha");
  auto b1_u4_a2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.act2.beta");
  auto b1_u4_c2w = loom::command::parameter<loom::type::shape<768, 768, 1>, const float>(
      parameters, "decoder.decoder.1.block.4.conv2.conv.weight");
  auto b1_u4_c2b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.1.block.4.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b1_u4_a1a), loom::command::base(b1_u4_a1b), big_a);
  loom::kernel::launch<tts_codec_b1_r_d9_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_u4_c1w), loom::command::base(b1_u4_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b1_u4_a2a), loom::command::base(b1_u4_a2b), big_a);
  loom::kernel::launch<tts_codec_b1_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b1_u4_c2w), loom::command::base(b1_u4_c2b), big_c);
  loom::kernel::launch<tts_codec_b1_resadd>(
      work, loom::buffer::cast<const float>(big_b),
      loom::buffer::cast<const float>(big_c), big_a);

  // Decoder block 2: 768 -> 384, upsample x5.
  auto b2_s0a = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.2.block.0.alpha");
  auto b2_s0b = loom::command::parameter<loom::type::shape<768>, const float>(
      parameters, "decoder.decoder.2.block.0.beta");
  auto b2_tcw = loom::command::parameter<loom::type::shape<768, 384, 10>, const float>(
      parameters, "decoder.decoder.2.block.1.conv.weight");
  auto b2_tcb = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.1.conv.bias");
  loom::kernel::launch<tts_codec_snake_768>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_s0a), loom::command::base(b2_s0b), big_b);
  loom::kernel::launch<tts_codec_b2_tc>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b2_tcw), loom::command::base(b2_tcb), big_c);

  auto b2_u2_a1a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.act1.alpha");
  auto b2_u2_a1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.act1.beta");
  auto b2_u2_c1w = loom::command::parameter<loom::type::shape<384, 384, 7>, const float>(
      parameters, "decoder.decoder.2.block.2.conv1.conv.weight");
  auto b2_u2_c1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.conv1.conv.bias");
  auto b2_u2_a2a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.act2.alpha");
  auto b2_u2_a2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.act2.beta");
  auto b2_u2_c2w = loom::command::parameter<loom::type::shape<384, 384, 1>, const float>(
      parameters, "decoder.decoder.2.block.2.conv2.conv.weight");
  auto b2_u2_c2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.2.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b2_u2_a1a), loom::command::base(b2_u2_a1b), big_a);
  loom::kernel::launch<tts_codec_b2_r_d1_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_u2_c1w), loom::command::base(b2_u2_c1b), big_b);
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b2_u2_a2a), loom::command::base(b2_u2_a2b), big_a);
  loom::kernel::launch<tts_codec_b2_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_u2_c2w), loom::command::base(b2_u2_c2b), big_b);
  loom::kernel::launch<tts_codec_b2_resadd>(
      work, loom::buffer::cast<const float>(big_c),
      loom::buffer::cast<const float>(big_b), big_a);

  auto b2_u3_a1a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.act1.alpha");
  auto b2_u3_a1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.act1.beta");
  auto b2_u3_c1w = loom::command::parameter<loom::type::shape<384, 384, 7>, const float>(
      parameters, "decoder.decoder.2.block.3.conv1.conv.weight");
  auto b2_u3_c1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.conv1.conv.bias");
  auto b2_u3_a2a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.act2.alpha");
  auto b2_u3_a2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.act2.beta");
  auto b2_u3_c2w = loom::command::parameter<loom::type::shape<384, 384, 1>, const float>(
      parameters, "decoder.decoder.2.block.3.conv2.conv.weight");
  auto b2_u3_c2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.3.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_u3_a1a), loom::command::base(b2_u3_a1b), big_b);
  loom::kernel::launch<tts_codec_b2_r_d3_c1>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b2_u3_c1w), loom::command::base(b2_u3_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b2_u3_a2a), loom::command::base(b2_u3_a2b), big_b);
  loom::kernel::launch<tts_codec_b2_r_c2>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b2_u3_c2w), loom::command::base(b2_u3_c2b), big_c);
  loom::kernel::launch<tts_codec_b2_resadd>(
      work, loom::buffer::cast<const float>(big_a),
      loom::buffer::cast<const float>(big_c), big_b);

  auto b2_u4_a1a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.act1.alpha");
  auto b2_u4_a1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.act1.beta");
  auto b2_u4_c1w = loom::command::parameter<loom::type::shape<384, 384, 7>, const float>(
      parameters, "decoder.decoder.2.block.4.conv1.conv.weight");
  auto b2_u4_c1b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.conv1.conv.bias");
  auto b2_u4_a2a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.act2.alpha");
  auto b2_u4_a2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.act2.beta");
  auto b2_u4_c2w = loom::command::parameter<loom::type::shape<384, 384, 1>, const float>(
      parameters, "decoder.decoder.2.block.4.conv2.conv.weight");
  auto b2_u4_c2b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.2.block.4.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b2_u4_a1a), loom::command::base(b2_u4_a1b), big_a);
  loom::kernel::launch<tts_codec_b2_r_d9_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_u4_c1w), loom::command::base(b2_u4_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b2_u4_a2a), loom::command::base(b2_u4_a2b), big_a);
  loom::kernel::launch<tts_codec_b2_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b2_u4_c2w), loom::command::base(b2_u4_c2b), big_c);
  loom::kernel::launch<tts_codec_b2_resadd>(
      work, loom::buffer::cast<const float>(big_b),
      loom::buffer::cast<const float>(big_c), big_a);

  // Decoder block 3: 384 -> 192, upsample x4.
  auto b3_s0a = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.3.block.0.alpha");
  auto b3_s0b = loom::command::parameter<loom::type::shape<384>, const float>(
      parameters, "decoder.decoder.3.block.0.beta");
  auto b3_tcw = loom::command::parameter<loom::type::shape<384, 192, 8>, const float>(
      parameters, "decoder.decoder.3.block.1.conv.weight");
  auto b3_tcb = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.1.conv.bias");
  loom::kernel::launch<tts_codec_snake_384>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_s0a), loom::command::base(b3_s0b), big_b);
  loom::kernel::launch<tts_codec_b3_tc>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b3_tcw), loom::command::base(b3_tcb), big_c);

  auto b3_u2_a1a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.act1.alpha");
  auto b3_u2_a1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.act1.beta");
  auto b3_u2_c1w = loom::command::parameter<loom::type::shape<192, 192, 7>, const float>(
      parameters, "decoder.decoder.3.block.2.conv1.conv.weight");
  auto b3_u2_c1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.conv1.conv.bias");
  auto b3_u2_a2a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.act2.alpha");
  auto b3_u2_a2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.act2.beta");
  auto b3_u2_c2w = loom::command::parameter<loom::type::shape<192, 192, 1>, const float>(
      parameters, "decoder.decoder.3.block.2.conv2.conv.weight");
  auto b3_u2_c2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.2.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b3_u2_a1a), loom::command::base(b3_u2_a1b), big_a);
  loom::kernel::launch<tts_codec_b3_r_d1_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_u2_c1w), loom::command::base(b3_u2_c1b), big_b);
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b3_u2_a2a), loom::command::base(b3_u2_a2b), big_a);
  loom::kernel::launch<tts_codec_b3_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_u2_c2w), loom::command::base(b3_u2_c2b), big_b);
  loom::kernel::launch<tts_codec_b3_resadd>(
      work, loom::buffer::cast<const float>(big_c),
      loom::buffer::cast<const float>(big_b), big_a);

  auto b3_u3_a1a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.act1.alpha");
  auto b3_u3_a1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.act1.beta");
  auto b3_u3_c1w = loom::command::parameter<loom::type::shape<192, 192, 7>, const float>(
      parameters, "decoder.decoder.3.block.3.conv1.conv.weight");
  auto b3_u3_c1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.conv1.conv.bias");
  auto b3_u3_a2a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.act2.alpha");
  auto b3_u3_a2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.act2.beta");
  auto b3_u3_c2w = loom::command::parameter<loom::type::shape<192, 192, 1>, const float>(
      parameters, "decoder.decoder.3.block.3.conv2.conv.weight");
  auto b3_u3_c2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.3.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_u3_a1a), loom::command::base(b3_u3_a1b), big_b);
  loom::kernel::launch<tts_codec_b3_r_d3_c1>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b3_u3_c1w), loom::command::base(b3_u3_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b3_u3_a2a), loom::command::base(b3_u3_a2b), big_b);
  loom::kernel::launch<tts_codec_b3_r_c2>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b3_u3_c2w), loom::command::base(b3_u3_c2b), big_c);
  loom::kernel::launch<tts_codec_b3_resadd>(
      work, loom::buffer::cast<const float>(big_a),
      loom::buffer::cast<const float>(big_c), big_b);

  auto b3_u4_a1a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.act1.alpha");
  auto b3_u4_a1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.act1.beta");
  auto b3_u4_c1w = loom::command::parameter<loom::type::shape<192, 192, 7>, const float>(
      parameters, "decoder.decoder.3.block.4.conv1.conv.weight");
  auto b3_u4_c1b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.conv1.conv.bias");
  auto b3_u4_a2a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.act2.alpha");
  auto b3_u4_a2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.act2.beta");
  auto b3_u4_c2w = loom::command::parameter<loom::type::shape<192, 192, 1>, const float>(
      parameters, "decoder.decoder.3.block.4.conv2.conv.weight");
  auto b3_u4_c2b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.3.block.4.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b3_u4_a1a), loom::command::base(b3_u4_a1b), big_a);
  loom::kernel::launch<tts_codec_b3_r_d9_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_u4_c1w), loom::command::base(b3_u4_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b3_u4_a2a), loom::command::base(b3_u4_a2b), big_a);
  loom::kernel::launch<tts_codec_b3_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b3_u4_c2w), loom::command::base(b3_u4_c2b), big_c);
  loom::kernel::launch<tts_codec_b3_resadd>(
      work, loom::buffer::cast<const float>(big_b),
      loom::buffer::cast<const float>(big_c), big_a);

  // Decoder block 4: 192 -> 96, upsample x3.
  auto b4_s0a = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.4.block.0.alpha");
  auto b4_s0b = loom::command::parameter<loom::type::shape<192>, const float>(
      parameters, "decoder.decoder.4.block.0.beta");
  auto b4_tcw = loom::command::parameter<loom::type::shape<192, 96, 6>, const float>(
      parameters, "decoder.decoder.4.block.1.conv.weight");
  auto b4_tcb = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.1.conv.bias");
  loom::kernel::launch<tts_codec_snake_192>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_s0a), loom::command::base(b4_s0b), big_b);
  loom::kernel::launch<tts_codec_b4_tc>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b4_tcw), loom::command::base(b4_tcb), big_c);

  auto b4_u2_a1a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.act1.alpha");
  auto b4_u2_a1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.act1.beta");
  auto b4_u2_c1w = loom::command::parameter<loom::type::shape<96, 96, 7>, const float>(
      parameters, "decoder.decoder.4.block.2.conv1.conv.weight");
  auto b4_u2_c1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.conv1.conv.bias");
  auto b4_u2_a2a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.act2.alpha");
  auto b4_u2_a2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.act2.beta");
  auto b4_u2_c2w = loom::command::parameter<loom::type::shape<96, 96, 1>, const float>(
      parameters, "decoder.decoder.4.block.2.conv2.conv.weight");
  auto b4_u2_c2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.2.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b4_u2_a1a), loom::command::base(b4_u2_a1b), big_a);
  loom::kernel::launch<tts_codec_b4_r_d1_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_u2_c1w), loom::command::base(b4_u2_c1b), big_b);
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b4_u2_a2a), loom::command::base(b4_u2_a2b), big_a);
  loom::kernel::launch<tts_codec_b4_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_u2_c2w), loom::command::base(b4_u2_c2b), big_b);
  loom::kernel::launch<tts_codec_b4_resadd>(
      work, loom::buffer::cast<const float>(big_c),
      loom::buffer::cast<const float>(big_b), big_a);

  auto b4_u3_a1a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.act1.alpha");
  auto b4_u3_a1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.act1.beta");
  auto b4_u3_c1w = loom::command::parameter<loom::type::shape<96, 96, 7>, const float>(
      parameters, "decoder.decoder.4.block.3.conv1.conv.weight");
  auto b4_u3_c1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.conv1.conv.bias");
  auto b4_u3_a2a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.act2.alpha");
  auto b4_u3_a2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.act2.beta");
  auto b4_u3_c2w = loom::command::parameter<loom::type::shape<96, 96, 1>, const float>(
      parameters, "decoder.decoder.4.block.3.conv2.conv.weight");
  auto b4_u3_c2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.3.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_u3_a1a), loom::command::base(b4_u3_a1b), big_b);
  loom::kernel::launch<tts_codec_b4_r_d3_c1>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b4_u3_c1w), loom::command::base(b4_u3_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b4_u3_a2a), loom::command::base(b4_u3_a2b), big_b);
  loom::kernel::launch<tts_codec_b4_r_c2>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b4_u3_c2w), loom::command::base(b4_u3_c2b), big_c);
  loom::kernel::launch<tts_codec_b4_resadd>(
      work, loom::buffer::cast<const float>(big_a),
      loom::buffer::cast<const float>(big_c), big_b);

  auto b4_u4_a1a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.act1.alpha");
  auto b4_u4_a1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.act1.beta");
  auto b4_u4_c1w = loom::command::parameter<loom::type::shape<96, 96, 7>, const float>(
      parameters, "decoder.decoder.4.block.4.conv1.conv.weight");
  auto b4_u4_c1b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.conv1.conv.bias");
  auto b4_u4_a2a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.act2.alpha");
  auto b4_u4_a2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.act2.beta");
  auto b4_u4_c2w = loom::command::parameter<loom::type::shape<96, 96, 1>, const float>(
      parameters, "decoder.decoder.4.block.4.conv2.conv.weight");
  auto b4_u4_c2b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.4.block.4.conv2.conv.bias");
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(b4_u4_a1a), loom::command::base(b4_u4_a1b), big_a);
  loom::kernel::launch<tts_codec_b4_r_d9_c1>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_u4_c1w), loom::command::base(b4_u4_c1b), big_c);
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_c),
      loom::command::base(b4_u4_a2a), loom::command::base(b4_u4_a2b), big_a);
  loom::kernel::launch<tts_codec_b4_r_c2>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(b4_u4_c2w), loom::command::base(b4_u4_c2b), big_c);
  loom::kernel::launch<tts_codec_b4_resadd>(
      work, loom::buffer::cast<const float>(big_b),
      loom::buffer::cast<const float>(big_c), big_a);

  // Final SnakeBeta(96) and waveform convolution (writes output PCM block).
  auto d5_a = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.5.alpha");
  auto d5_b = loom::command::parameter<loom::type::shape<96>, const float>(
      parameters, "decoder.decoder.5.beta");
  auto d6_w = loom::command::parameter<loom::type::shape<1, 96, 7>, const float>(
      parameters, "decoder.decoder.6.conv.weight");
  auto d6_b = loom::command::parameter<loom::type::shape<1>, const float>(
      parameters, "decoder.decoder.6.conv.bias");
  loom::kernel::launch<tts_codec_snake_96>(
      work, loom::buffer::cast<const float>(big_a),
      loom::command::base(d5_a), loom::command::base(d5_b), big_b);
  loom::kernel::launch<tts_codec_readout>(
      work, loom::buffer::cast<const float>(big_b),
      loom::command::base(d6_w), loom::command::base(d6_b), output);
}


// --- Voice upload stage (CustomVoice/VoiceDesign tag voices) -------------

[[loom::command_program, loom::symbol("qwen_tts_voice_upload")]]
void qwen_tts_voice_upload(
    [[loom::launch]] loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  (void)streams;
  (void)output;
  loom::kernel::launch<tts_noop_upload>(work);
}

// --- Voice upload stage (Base ECAPA-TDNN speaker encoder) ----------------

[[loom::command_program, loom::symbol("qwen_tts_voice_upload_base")]]
void qwen_tts_voice_upload_base(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)output;
  loom::kernel::launch<tts_base_init_tables>(work, streams);
  loom::kernel::launch<tts_base_init_basis>(work, streams);
  loom::kernel::launch<tts_base_stft_prep>(work, streams);
  loom::kernel::launch<tts_base_dft>(work, streams);
  loom::kernel::launch<tts_base_mel>(work, streams);
  auto w0 = loom::command::parameter<loom::type::shape<512, 128, 5>, const BFloat>(
      parameters, "speaker_encoder.blocks.0.conv.weight");
  auto b0 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.0.conv.bias");
  loom::kernel::launch<tts_base_conv0>(
      work, streams, loom::command::base(w0), loom::command::base(b0),
      Offset{kBaseMelsOffset}, Offset{kBaseX0Offset});
  // SE-Res2Net block 1 (dilation 2).
  auto w1 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.tdnn1.conv.weight");
  auto b1 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.tdnn1.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w1), loom::command::base(b1),
      Offset{kBaseX0Offset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_res_copy>(work, streams);
  auto w2 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.0.conv.weight");
  auto b2 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.0.conv.bias");
  {
    int chunk_i = 1;
    loom::kernel::launch<tts_base_res_d2_noadd>(
        work, streams, loom::command::base(w2), loom::command::base(b2),
        chunk_i);
  }
  auto w3 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.1.conv.weight");
  auto b3 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.1.conv.bias");
  {
    int chunk_i = 2;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w3), loom::command::base(b3),
        chunk_i);
  }
  auto w4 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.2.conv.weight");
  auto b4 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.2.conv.bias");
  {
    int chunk_i = 3;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w4), loom::command::base(b4),
        chunk_i);
  }
  auto w5 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.3.conv.weight");
  auto b5 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.3.conv.bias");
  {
    int chunk_i = 4;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w5), loom::command::base(b5),
        chunk_i);
  }
  auto w6 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.4.conv.weight");
  auto b6 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.4.conv.bias");
  {
    int chunk_i = 5;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w6), loom::command::base(b6),
        chunk_i);
  }
  auto w7 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.5.conv.weight");
  auto b7 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.5.conv.bias");
  {
    int chunk_i = 6;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w7), loom::command::base(b7),
        chunk_i);
  }
  auto w8 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.6.conv.weight");
  auto b8 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.res2net_block.blocks.6.conv.bias");
  {
    int chunk_i = 7;
    loom::kernel::launch<tts_base_res_d2_add>(
        work, streams, loom::command::base(w8), loom::command::base(b8),
        chunk_i);
  }
  auto w9 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.tdnn2.conv.weight");
  auto b9 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.tdnn2.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w9), loom::command::base(b9),
      Offset{kBaseTmpBOffset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_se_mean>(work, streams);
  auto w10 = loom::command::parameter<loom::type::shape<128, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.se_block.conv1.weight");
  auto b10 = loom::command::parameter<loom::type::shape<128>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.se_block.conv1.bias");
  loom::kernel::launch<tts_base_se_fc1>(
      work, streams, loom::command::base(w10), loom::command::base(b10));
  auto w11 = loom::command::parameter<loom::type::shape<512, 128, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.se_block.conv2.weight");
  auto b11 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.1.se_block.conv2.bias");
  loom::kernel::launch<tts_base_se_fc2>(
      work, streams, loom::command::base(w11), loom::command::base(b11));
  loom::kernel::launch<tts_base_se_combine>(
      work, streams, Offset{kBaseX0Offset}, Offset{kBaseX1Offset});
  // SE-Res2Net block 2 (dilation 3).
  auto w12 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.tdnn1.conv.weight");
  auto b12 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.tdnn1.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w12), loom::command::base(b12),
      Offset{kBaseX1Offset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_res_copy>(work, streams);
  auto w13 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.0.conv.weight");
  auto b13 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.0.conv.bias");
  {
    int chunk_i = 1;
    loom::kernel::launch<tts_base_res_d3_noadd>(
        work, streams, loom::command::base(w13), loom::command::base(b13),
        chunk_i);
  }
  auto w14 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.1.conv.weight");
  auto b14 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.1.conv.bias");
  {
    int chunk_i = 2;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w14), loom::command::base(b14),
        chunk_i);
  }
  auto w15 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.2.conv.weight");
  auto b15 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.2.conv.bias");
  {
    int chunk_i = 3;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w15), loom::command::base(b15),
        chunk_i);
  }
  auto w16 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.3.conv.weight");
  auto b16 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.3.conv.bias");
  {
    int chunk_i = 4;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w16), loom::command::base(b16),
        chunk_i);
  }
  auto w17 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.4.conv.weight");
  auto b17 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.4.conv.bias");
  {
    int chunk_i = 5;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w17), loom::command::base(b17),
        chunk_i);
  }
  auto w18 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.5.conv.weight");
  auto b18 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.5.conv.bias");
  {
    int chunk_i = 6;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w18), loom::command::base(b18),
        chunk_i);
  }
  auto w19 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.6.conv.weight");
  auto b19 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.res2net_block.blocks.6.conv.bias");
  {
    int chunk_i = 7;
    loom::kernel::launch<tts_base_res_d3_add>(
        work, streams, loom::command::base(w19), loom::command::base(b19),
        chunk_i);
  }
  auto w20 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.tdnn2.conv.weight");
  auto b20 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.tdnn2.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w20), loom::command::base(b20),
      Offset{kBaseTmpBOffset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_se_mean>(work, streams);
  auto w21 = loom::command::parameter<loom::type::shape<128, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.se_block.conv1.weight");
  auto b21 = loom::command::parameter<loom::type::shape<128>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.se_block.conv1.bias");
  loom::kernel::launch<tts_base_se_fc1>(
      work, streams, loom::command::base(w21), loom::command::base(b21));
  auto w22 = loom::command::parameter<loom::type::shape<512, 128, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.se_block.conv2.weight");
  auto b22 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.2.se_block.conv2.bias");
  loom::kernel::launch<tts_base_se_fc2>(
      work, streams, loom::command::base(w22), loom::command::base(b22));
  loom::kernel::launch<tts_base_se_combine>(
      work, streams, Offset{kBaseX1Offset}, Offset{kBaseX2Offset});
  // SE-Res2Net block 3 (dilation 4).
  auto w23 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.tdnn1.conv.weight");
  auto b23 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.tdnn1.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w23), loom::command::base(b23),
      Offset{kBaseX2Offset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_res_copy>(work, streams);
  auto w24 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.0.conv.weight");
  auto b24 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.0.conv.bias");
  {
    int chunk_i = 1;
    loom::kernel::launch<tts_base_res_d4_noadd>(
        work, streams, loom::command::base(w24), loom::command::base(b24),
        chunk_i);
  }
  auto w25 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.1.conv.weight");
  auto b25 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.1.conv.bias");
  {
    int chunk_i = 2;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w25), loom::command::base(b25),
        chunk_i);
  }
  auto w26 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.2.conv.weight");
  auto b26 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.2.conv.bias");
  {
    int chunk_i = 3;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w26), loom::command::base(b26),
        chunk_i);
  }
  auto w27 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.3.conv.weight");
  auto b27 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.3.conv.bias");
  {
    int chunk_i = 4;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w27), loom::command::base(b27),
        chunk_i);
  }
  auto w28 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.4.conv.weight");
  auto b28 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.4.conv.bias");
  {
    int chunk_i = 5;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w28), loom::command::base(b28),
        chunk_i);
  }
  auto w29 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.5.conv.weight");
  auto b29 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.5.conv.bias");
  {
    int chunk_i = 6;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w29), loom::command::base(b29),
        chunk_i);
  }
  auto w30 = loom::command::parameter<loom::type::shape<64, 64, 3>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.6.conv.weight");
  auto b30 = loom::command::parameter<loom::type::shape<64>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.res2net_block.blocks.6.conv.bias");
  {
    int chunk_i = 7;
    loom::kernel::launch<tts_base_res_d4_add>(
        work, streams, loom::command::base(w30), loom::command::base(b30),
        chunk_i);
  }
  auto w31 = loom::command::parameter<loom::type::shape<512, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.tdnn2.conv.weight");
  auto b31 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.tdnn2.conv.bias");
  loom::kernel::launch<tts_base_pw512>(
      work, streams, loom::command::base(w31), loom::command::base(b31),
      Offset{kBaseTmpBOffset}, Offset{kBaseTmpAOffset});
  loom::kernel::launch<tts_base_se_mean>(work, streams);
  auto w32 = loom::command::parameter<loom::type::shape<128, 512, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.se_block.conv1.weight");
  auto b32 = loom::command::parameter<loom::type::shape<128>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.se_block.conv1.bias");
  loom::kernel::launch<tts_base_se_fc1>(
      work, streams, loom::command::base(w32), loom::command::base(b32));
  auto w33 = loom::command::parameter<loom::type::shape<512, 128, 1>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.se_block.conv2.weight");
  auto b33 = loom::command::parameter<loom::type::shape<512>, const BFloat>(
      parameters, "speaker_encoder.blocks.3.se_block.conv2.bias");
  loom::kernel::launch<tts_base_se_fc2>(
      work, streams, loom::command::base(w33), loom::command::base(b33));
  loom::kernel::launch<tts_base_se_combine>(
      work, streams, Offset{kBaseX2Offset}, Offset{kBaseX3Offset});
  auto w34 = loom::command::parameter<loom::type::shape<1536, 1536, 1>, const BFloat>(
      parameters, "speaker_encoder.mfa.conv.weight");
  auto b34 = loom::command::parameter<loom::type::shape<1536>, const BFloat>(
      parameters, "speaker_encoder.mfa.conv.bias");
  loom::kernel::launch<tts_base_mfa>(
      work, streams, loom::command::base(w34), loom::command::base(b34));
  loom::kernel::launch<tts_base_asp_stats>(work, streams);
  auto w35 = loom::command::parameter<loom::type::shape<128, 4608, 1>, const BFloat>(
      parameters, "speaker_encoder.asp.tdnn.conv.weight");
  auto b35 = loom::command::parameter<loom::type::shape<128>, const BFloat>(
      parameters, "speaker_encoder.asp.tdnn.conv.bias");
  loom::kernel::launch<tts_base_asp_tdnn>(
      work, streams, loom::command::base(w35), loom::command::base(b35));
  auto w36 = loom::command::parameter<loom::type::shape<1536, 128, 1>, const BFloat>(
      parameters, "speaker_encoder.asp.conv.weight");
  auto b36 = loom::command::parameter<loom::type::shape<1536>, const BFloat>(
      parameters, "speaker_encoder.asp.conv.bias");
  loom::kernel::launch<tts_base_asp_conv>(
      work, streams, loom::command::base(w36), loom::command::base(b36), Offset{kBaseAspTdnnOffset}, Offset{kBaseAspAttnOffset});
  loom::kernel::launch<tts_base_asp_softmax>(work, streams);
  loom::kernel::launch<tts_base_asp_pool>(work, streams);
  auto w37 = loom::command::parameter<loom::type::shape<2048, 3072, 1>, const BFloat>(
      parameters, "speaker_encoder.fc.weight");
  auto b37 = loom::command::parameter<loom::type::shape<2048>, const BFloat>(
      parameters, "speaker_encoder.fc.bias");
  loom::kernel::launch<tts_base_fc>(
      work, streams, loom::command::base(w37), loom::command::base(b37),
      conditioning);
}
