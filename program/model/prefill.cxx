// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS prompt embedding, code-predictor input assembly, codec-embedding
// summation, and deterministic/seeded token sampling kernels.

#include "model_math.h"

static loom::kernel::configuration config_tts_noop() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_tts_noop), loom::symbol("tts_noop_upload")]]
void tts_noop_upload(loom::type::buffer<unsigned char> work) {
  (void)work;
}

// --- Small vector copy helpers ------------------------------------------

static loom::kernel::configuration config_tts_1024() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_tts_1024), loom::symbol("tts_prefill_embed_tokens")]]
void tts_prefill_embed_tokens(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const unsigned char> requests,
                              loom::type::buffer<const BFloat> text_weight,
                              loom::type::buffer<BFloat> output) {
  int row_i = work_word(work, kWorkRow0);
  Index row = loom::index::cast(row_i);
  int instruct = payload_word(requests, row, kPayInstructCount);
  int text_count = payload_word(requests, row, kPayTextCount);
  int total_i = work_word(work, kWorkExtra);
  Index total = loom::index::cast(total_i);
  loom::assume(loom::predicate::range(total, 1, 1024));
  loom::assume(loom::predicate::range(instruct, 0, kMaxInstructTokens));
  loom::assume(loom::predicate::range(text_count, 0, kMaxPromptTokens - 8));
  Index instruct_n = loom::index::cast(instruct);
  Index text_n = loom::index::cast(text_count);
  auto main_v = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(requests),
      payload_row_offset(row) + Offset{kPayloadMainOffset},
      loom::type::indices{Index{kMaxPromptTokens}});
  auto instr_v = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(requests),
      payload_row_offset(row) + Offset{kPayloadInstructOffset},
      loom::type::indices{Index{kMaxInstructTokens}});
  auto wv = loom::buffer::view<kTextVocab, kTalkerDim>(text_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kTalkerDim>(
      output, loom::type::indices{total});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index t = static_cast<Index>(loom::kernel::workgroup::id.x); t < total;
       t = t + task_stride) {
    loom::assume(loom::predicate::lt(t, total));
    int id = 0;
    if (t < instruct_n) {
      loom::assume(loom::predicate::lt(t, instruct_n));
      id = loom::view::load(instr_v, t);
    } else if (t < instruct_n + Index{3}) {
      Index k = t - instruct_n;
      loom::assume(loom::predicate::range(k, 0, 2));
      id = loom::view::load(main_v, k);
    } else if (t < instruct_n + Index{3} + text_n) {
      Index k = Index{3} + (t - instruct_n - Index{3});
      loom::assume(loom::predicate::lt(k, Index{kMaxPromptTokens}));
      id = loom::view::load(main_v, k);
    } else {
      Index k = t - (instruct_n + Index{3} + text_n);
      loom::assume(loom::predicate::range(k, 0, 2));
      if (k == Index{0}) {
        id = static_cast<int>(kTtsBosToken);
      } else if (k == Index{1}) {
        id = static_cast<int>(kTtsEosToken);
      } else {
        id = static_cast<int>(kTtsPadToken);
      }
    }
    loom::assume(loom::predicate::range(id, 0, kTextVocab - 1));
    Index row_id = loom::index::cast(id);
    for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
      BFloat v = loom::view::load(wv, row_id, d);
      loom::view::store(v, ov, t, d);
    }
  }
}

// --- Prefill prompt assembly --------------------------------------------

[[loom::kernel(config_tts_1024), loom::symbol("tts_prefill_assemble")]]
void tts_prefill_assemble(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const unsigned char> requests,
                          loom::type::buffer<unsigned char> streams,
                          loom::type::buffer<unsigned char> conditioning,
                          loom::type::buffer<const BFloat> projected,
                          loom::type::buffer<const BFloat> codec_weight,
                          loom::type::buffer<BFloat> output) {
  int row_i = work_word(work, kWorkRow0);
  Index row = loom::index::cast(row_i);
  int prompt_i = work_word(work, kWorkTalkerTokens);
  Index prompt_n = loom::index::cast(prompt_i);
  loom::assume(loom::predicate::range(prompt_n, 1, kMaxPromptTokens));
  int instruct_i = payload_word(requests, row, kPayInstructCount);
  int text_i = payload_word(requests, row, kPayTextCount);
  int lang_id = payload_word(requests, row, kPayLanguage);
  int speaker_id = payload_word(requests, row, kPaySpeaker);
  int flags = payload_word(requests, row, kPayFlags);
  int voice_slot = payload_word(requests, row, kPayVoiceSlot);
  loom::assume(loom::predicate::range(instruct_i, 0, kMaxInstructTokens));
  loom::assume(loom::predicate::range(text_i, 0, kMaxPromptTokens - 8));
  Index I = loom::index::cast(instruct_i);
  Index T = loom::index::cast(text_i);
  int prefix_len_i = lang_id >= 0 ? 4 : 3;
  bool base_speaker = (flags & 1) != 0;
  bool has_speaker = speaker_id >= 0 || base_speaker;
  int codec_len_i = prefix_len_i + (has_speaker ? 1 : 0) + 2;
  Index C = loom::index::cast(codec_len_i);
  Index bos_idx = I + Index{3} + T;
  Index pad_idx = bos_idx + Index{2};
  auto pv = loom::buffer::view<loom::type::dynamic, kTalkerDim>(
      projected, loom::type::indices{Index{1024}});
  auto codec_v = loom::buffer::view<kTalkerVocab, kTalkerDim>(codec_weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kTalkerDim>(
      output, loom::type::indices{prompt_n});
  Offset stream_row =
      loom::index::scale(row, Offset{kStreamBytes});
  auto pad_stream = loom::buffer::view<kTalkerDim>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamTtsPadOffset}, {});
  auto cond_v = loom::buffer::view<loom::type::dynamic, kTalkerDim>(
      loom::buffer::cast<const BFloat>(conditioning),
      loom::index::scale(loom::index::cast(voice_slot),
                         Offset{static_cast<unsigned long long>(8192)}),
      loom::type::indices{Index{1}});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index r = static_cast<Index>(loom::kernel::workgroup::id.x);
       r < prompt_n; r = r + task_stride) {
    loom::assume(loom::predicate::lt(r, prompt_n));
    // Determine which source row/term drives output row r.
    // kind: 0 projected copy, 1 projected + codec vector, 2 projected + pad,
    // 3 pad + codec_bos.
    Index proj_row = Index{0};
    Index codec_token = Index{kCodecPadId};
    int kind = 0;
    if (r < I + Index{3}) {
      proj_row = r;
      kind = 0;
    } else if (r < I + Index{3} + (C - Index{1})) {
      Index j = r - (I + Index{3});
      if (j == C - Index{2}) {
        proj_row = bos_idx;
      } else {
        proj_row = pad_idx;
      }
      if (j < Index{prefix_len_i}) {
        if (lang_id < 0) {
          if (j == Index{0}) codec_token = Index{kCodecNothinkId};
          else if (j == Index{1}) codec_token = Index{kCodecThinkBosId};
          else codec_token = Index{kCodecThinkEosId};
        } else {
          if (j == Index{0}) codec_token = Index{kCodecThinkId};
          else if (j == Index{1}) codec_token = Index{kCodecThinkBosId};
          else if (j == Index{2}) codec_token = loom::index::cast(lang_id);
          else codec_token = Index{kCodecThinkEosId};
        }
      } else if (has_speaker && j == Index{prefix_len_i}) {
        codec_token = Index{0};  // marker for speaker vector
      } else {
        codec_token = Index{kCodecPadId};
      }
      kind = 1;
      if (has_speaker && j == Index{prefix_len_i}) {
        kind = 4;
      }
    } else if (r < I + Index{3} + (C - Index{1}) + (T + Index{1})) {
      Index k = r - (I + Index{3} + (C - Index{1}));
      proj_row = (k == T) ? (bos_idx + Index{1}) : (Index{3} + k + I);
      kind = 2;
    } else {
      proj_row = pad_idx;
      kind = 3;
    }
    loom::assume(loom::predicate::range(proj_row, 0, 1023));
    loom::assume(loom::predicate::range(codec_token, 0, kTalkerVocab - 1));
    if (speaker_id >= 0) {
      loom::assume(loom::predicate::range(speaker_id, 0, kTalkerVocab - 1));
    }
    for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
      BFloat base_bf = loom::view::load(pv, proj_row, d);
      float base_f = static_cast<float>(base_bf);
      float other_f = 0.0f;
      if (kind == 1) {
        BFloat cv = loom::view::load(codec_v, codec_token, d);
        other_f = static_cast<float>(cv);
      } else if (kind == 2) {
        BFloat cv = loom::view::load(codec_v, Index{kCodecPadId}, d);
        other_f = static_cast<float>(cv);
      } else if (kind == 3) {
        BFloat cv = loom::view::load(codec_v, Index{kCodecBosId}, d);
        other_f = static_cast<float>(cv);
      } else if (kind == 4) {
        if (base_speaker) {
          BFloat sv = loom::view::load(cond_v, Index{0}, d);
          other_f = static_cast<float>(sv);
        } else {
          Index spk_i = loom::index::cast(speaker_id);
          loom::assume(loom::predicate::range(spk_i, 0, kTalkerVocab - 1));
          BFloat cv = loom::view::load(codec_v, spk_i, d);
          other_f = static_cast<float>(cv);
        }
      }
      float y = kind == 0 ? base_f : bf16_round(base_f + other_f);
      loom::view::store(static_cast<BFloat>(y), ov, r, d);
    }
  }
  // Publish tts_pad embedding once for the frame stage.
  Index group0 = static_cast<Index>(loom::kernel::workgroup::id.x);
  if (group0 == Index{0}) {
    for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
      BFloat v = loom::view::load(pv, pad_idx, d);
      loom::view::store(v, pad_stream, d);
    }
  }
}

static loom::kernel::configuration config_tts_copy_vec() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_tts_copy_vec), loom::symbol("tts_copy_vec2048")]]
void tts_copy_vec2048(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<BFloat> output) {
  auto src = loom::buffer::view<1, kTalkerDim>(input, {});
  auto dst = loom::buffer::view<1, kTalkerDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_1024), loom::symbol("tts_store_talker_input")]]
void tts_store_talker_input(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<unsigned char> streams,
                            loom::type::buffer<const BFloat> input) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamTalkerInputOffset}, {});
  auto src = loom::buffer::view<1, kTalkerDim>(input, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_1024),
  loom::symbol("tts_copy_talker_input_from_stream")]]
void tts_copy_talker_input_from_stream(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto src = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamTalkerInputOffset}, {});
  auto dst = loom::buffer::view<1, kTalkerDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    loom::view::store(loom::view::load(src, Index{0}, d), dst, Index{0}, d);
  }
}

[[loom::kernel(config_tts_1024), loom::symbol("tts_store_past_hidden")]]
void tts_store_past_hidden(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<unsigned char> streams,
                           loom::type::buffer<const BFloat> input) {
  Index row = work_row(work);
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamPastHiddenOffset}, {});
  auto src = loom::buffer::view<1, kTalkerDim>(input, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    BFloat v = loom::view::load(src, Index{0}, d);
    loom::view::store(v, dst, Index{0}, d);
  }
}

// --- Code predictor input / codec embedding assembly --------------------

[[loom::kernel(config_tts_1024), loom::symbol("tts_build_pred_input")]]
void tts_build_pred_input(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<unsigned char> streams,
                          loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  int current = work_word(work, kWorkCurrentToken);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  loom::assume(loom::predicate::range(current, 0, kCodecVocab - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto past = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamPastHiddenOffset}, {});
  auto next_emb = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto ov = loom::buffer::view<2, kTalkerDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if (lane == Index{0}) {
    Index code_index = frame * Index{kCodebooks};
    loom::assume(loom::predicate::range(code_index, 0,
                                        kMaxFrames * kCodebooks - 1));
    loom::view::store(current, codes, code_index);
  }
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    BFloat p = loom::view::load(past, Index{0}, d);
    loom::view::store(p, ov, Index{0}, d);
    BFloat e = loom::view::load(next_emb, Index{0}, d);
    loom::view::store(e, ov, Index{1}, d);
  }
}

[[loom::kernel(config_tts_1024), loom::symbol("tts_pred_embed_token")]]
void tts_pred_embed_token(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<unsigned char> streams,
                          loom::type::buffer<const BFloat> codec_weight,
                          loom::type::buffer<BFloat> output, int code_slot) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  loom::assume(loom::predicate::range(code_slot, 0, kCodebooks - 1));
  Index slot_i = loom::index::cast(code_slot);
  loom::assume(loom::predicate::range(slot_i, 0, kCodebooks - 1));
  Index code_index = frame * Index{kCodebooks} + slot_i;
  loom::assume(loom::predicate::range(code_index, 0,
                                      kMaxFrames * kCodebooks - 1));
  int token = loom::view::load(codes, code_index);
  loom::assume(loom::predicate::range(token, 0, kCodecVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kCodecVocab - 1));
  auto wv = loom::buffer::view<kCodecVocab, kTalkerDim>(codec_weight, {});
  auto ov = loom::buffer::view<1, kTalkerDim>(output, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    BFloat v = loom::view::load(wv, token_i, d);
    loom::view::store(v, ov, Index{0}, d);
  }
}

[[loom::kernel(config_tts_1024), loom::symbol("tts_sum_codec_embeddings")]]
void tts_sum_codec_embeddings(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> w1, loom::type::buffer<const BFloat> w2,
    loom::type::buffer<const BFloat> w3, loom::type::buffer<const BFloat> w4,
    loom::type::buffer<const BFloat> w5, loom::type::buffer<const BFloat> w6,
    loom::type::buffer<const BFloat> w7, loom::type::buffer<const BFloat> w8,
    loom::type::buffer<const BFloat> w9, loom::type::buffer<const BFloat> w10,
    loom::type::buffer<const BFloat> w11,
    loom::type::buffer<const BFloat> w12,
    loom::type::buffer<const BFloat> w13,
    loom::type::buffer<const BFloat> w14,
    loom::type::buffer<const BFloat> w15,
    loom::type::buffer<BFloat> output) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto next_emb = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto pad = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<const BFloat>(streams),
      stream_row + Offset{kStreamTtsPadOffset}, {});
  auto ov = loom::buffer::view<1, kTalkerDim>(output, {});
  auto m1 = loom::buffer::view<kCodecVocab, kTalkerDim>(w1, {});
  auto m2 = loom::buffer::view<kCodecVocab, kTalkerDim>(w2, {});
  auto m3 = loom::buffer::view<kCodecVocab, kTalkerDim>(w3, {});
  auto m4 = loom::buffer::view<kCodecVocab, kTalkerDim>(w4, {});
  auto m5 = loom::buffer::view<kCodecVocab, kTalkerDim>(w5, {});
  auto m6 = loom::buffer::view<kCodecVocab, kTalkerDim>(w6, {});
  auto m7 = loom::buffer::view<kCodecVocab, kTalkerDim>(w7, {});
  auto m8 = loom::buffer::view<kCodecVocab, kTalkerDim>(w8, {});
  auto m9 = loom::buffer::view<kCodecVocab, kTalkerDim>(w9, {});
  auto m10 = loom::buffer::view<kCodecVocab, kTalkerDim>(w10, {});
  auto m11 = loom::buffer::view<kCodecVocab, kTalkerDim>(w11, {});
  auto m12 = loom::buffer::view<kCodecVocab, kTalkerDim>(w12, {});
  auto m13 = loom::buffer::view<kCodecVocab, kTalkerDim>(w13, {});
  auto m14 = loom::buffer::view<kCodecVocab, kTalkerDim>(w14, {});
  auto m15 = loom::buffer::view<kCodecVocab, kTalkerDim>(w15, {});
  Index base = frame * Index{kCodebooks};
  loom::assume(loom::predicate::range(base, 0, kMaxFrames * kCodebooks - 16));
  Index t1 = loom::index::cast(loom::view::load(codes, base + Index{1}));
  Index t2 = loom::index::cast(loom::view::load(codes, base + Index{2}));
  Index t3 = loom::index::cast(loom::view::load(codes, base + Index{3}));
  Index t4 = loom::index::cast(loom::view::load(codes, base + Index{4}));
  Index t5 = loom::index::cast(loom::view::load(codes, base + Index{5}));
  Index t6 = loom::index::cast(loom::view::load(codes, base + Index{6}));
  Index t7 = loom::index::cast(loom::view::load(codes, base + Index{7}));
  Index t8 = loom::index::cast(loom::view::load(codes, base + Index{8}));
  Index t9 = loom::index::cast(loom::view::load(codes, base + Index{9}));
  Index t10 = loom::index::cast(loom::view::load(codes, base + Index{10}));
  Index t11 = loom::index::cast(loom::view::load(codes, base + Index{11}));
  Index t12 = loom::index::cast(loom::view::load(codes, base + Index{12}));
  Index t13 = loom::index::cast(loom::view::load(codes, base + Index{13}));
  Index t14 = loom::index::cast(loom::view::load(codes, base + Index{14}));
  Index t15 = loom::index::cast(loom::view::load(codes, base + Index{15}));
  loom::assume(loom::predicate::range(t1, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t2, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t3, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t4, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t5, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t6, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t7, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t8, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t9, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t10, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t11, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t12, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t13, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t14, 0, kCodecVocab - 1));
  loom::assume(loom::predicate::range(t15, 0, kCodecVocab - 1));
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    float sum = static_cast<float>(loom::view::load(next_emb, Index{0}, d));
    sum = sum + static_cast<float>(loom::view::load(m1, t1, d));
    sum = sum + static_cast<float>(loom::view::load(m2, t2, d));
    sum = sum + static_cast<float>(loom::view::load(m3, t3, d));
    sum = sum + static_cast<float>(loom::view::load(m4, t4, d));
    sum = sum + static_cast<float>(loom::view::load(m5, t5, d));
    sum = sum + static_cast<float>(loom::view::load(m6, t6, d));
    sum = sum + static_cast<float>(loom::view::load(m7, t7, d));
    sum = sum + static_cast<float>(loom::view::load(m8, t8, d));
    sum = sum + static_cast<float>(loom::view::load(m9, t9, d));
    sum = sum + static_cast<float>(loom::view::load(m10, t10, d));
    sum = sum + static_cast<float>(loom::view::load(m11, t11, d));
    sum = sum + static_cast<float>(loom::view::load(m12, t12, d));
    sum = sum + static_cast<float>(loom::view::load(m13, t13, d));
    sum = sum + static_cast<float>(loom::view::load(m14, t14, d));
    sum = sum + static_cast<float>(loom::view::load(m15, t15, d));
    float rounded = bf16_round(sum);
    float pad_f = static_cast<float>(loom::view::load(pad, Index{0}, d));
    float y = bf16_round(rounded + pad_f);
    loom::view::store(static_cast<BFloat>(y), ov, Index{0}, d);
  }
}

// Store the embedding of the token just sampled into output[0] for the next
// code-predictor frame.
[[loom::kernel(config_tts_1024), loom::symbol("tts_store_output_embedding")]]
void tts_store_output_embedding(loom::type::buffer<unsigned char> work,
                                loom::type::buffer<unsigned char> streams,
                                loom::type::buffer<const BFloat> codec_weight,
                                loom::type::buffer<const unsigned char> output) {
  Index row = work_row(work);
  auto outv = loom::buffer::view<1>(loom::buffer::cast<const int>(output), {});
  int token = loom::view::load(outv, Index{0});
  loom::assume(loom::predicate::range(token, 0, kTalkerVocab - 1));
  Index token_i = loom::index::cast(token);
  loom::assume(loom::predicate::range(token_i, 0, kTalkerVocab - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto dst = loom::buffer::view<1, kTalkerDim>(
      loom::buffer::cast<BFloat>(streams),
      stream_row + Offset{kStreamNextTokenEmbedOffset}, {});
  auto wv = loom::buffer::view<kTalkerVocab, kTalkerDim>(codec_weight, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index d = lane; d < Index{kTalkerDim}; d = d + lanes) {
    loom::assume(loom::predicate::range(d, 0, kTalkerDim - 1));
    loom::view::store(loom::view::load(wv, token_i, d), dst, Index{0}, d);
  }
}

// --- Sampling ------------------------------------------------------------

inline constexpr float kTalkerTemperature = 0.9f;
inline constexpr float kTalkerRepetitionPenalty = 1.05f;
inline constexpr int kSamplingTopK = 50;

struct PhiloxResult {
  int a;
  int b;
  int c;
  int d;
};

[[loom::inline]] PhiloxResult philox4x32(int c0, int c1, int c2, int c3,
                                         int k0, int k1) {
  int a = c0;
  int b = c1;
  int c = c2;
  int d = c3;
  int key0 = k0;
  int key1 = k1;
  constexpr long long kLeftMul = 0xD2511F53LL;
  constexpr long long kRightMul = 0xCD9E8D57LL;
  constexpr int kStep0 = 0x9E3779B9;
  constexpr int kStep1 = 0xBB67AE85;
  [[loom::unroll(10)]] for (int round = 0; round < 10; ++round) {
    long long left = static_cast<long long>(static_cast<unsigned>(a)) *
                     kLeftMul;
    long long right = static_cast<long long>(static_cast<unsigned>(c)) *
                      kRightMul;
    int lh = static_cast<int>(static_cast<unsigned long long>(left) >> 32);
    int rh = static_cast<int>(static_cast<unsigned long long>(right) >> 32);
    int ll = static_cast<int>(static_cast<unsigned>(left));
    int rl = static_cast<int>(static_cast<unsigned>(right));
    int na = rh ^ b ^ key0;
    int nc = lh ^ d ^ key1;
    a = na;
    b = rl;
    c = nc;
    d = ll;
    key0 = key0 + kStep0;
    key1 = key1 + kStep1;
  }
  return {a, b, c, d};
}

[[loom::inline]] int sample_uniform_bits(int seed_lo, int seed_hi, int c0,
                                         int c1, int c2) {
  PhiloxResult r = philox4x32(c0, c1, c2, 0, seed_lo, seed_hi);
  return r.a & 0x7FFFFF;
}

// Portable scalar fallback (single lane per workgroup on CPU task target).
template <int VocabN, bool TalkerMode>
[[loom::inline]] void sampling_fallback_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits,
    loom::type::buffer<unsigned char> output, int arg) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  int greedy = payload_word(requests, row, kPayGreedy);
  int seed_lo = payload_word(requests, row, kPaySeedLo);
  int seed_hi = payload_word(requests, row, kPaySeedHi);
  int current = work_word(work, kWorkCurrentToken);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto history = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamHistoryOffset},
      loom::type::indices{Index{kMaxFrames}});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto lv = loom::buffer::view<VocabN>(logits, {});
  float scores[VocabN];
  float topv[kSamplingTopK];
  int topi[kSamplingTopK];
  if constexpr (TalkerMode) {
    if (arg == 1) {
      loom::view::store(current, history, frame);
    }
  }
  for (int i = 0; i < VocabN; ++i) {
    Index ii = loom::index::cast(i);
    float v = bf16_round(static_cast<float>(loom::view::load(lv, ii)));
    bool suppress = false;
    if constexpr (TalkerMode) {
      suppress = i >= 2048 && i != static_cast<int>(kCodecEosId);
      if (suppress) {
        v = -3.0e38f;
      } else if (arg == 1) {
        bool seen = false;
        for (int j = 0; j <= frame_i; ++j) {
          Index jj = loom::index::cast(j);
          loom::assume(loom::predicate::range(jj, 0, kMaxFrames - 1));
          int tok = loom::view::load(history, jj);
          if (tok == i) {
            bool earlier = false;
            for (int k = 0; k < j; ++k) {
              Index kk = loom::index::cast(k);
              loom::assume(loom::predicate::range(kk, 0, kMaxFrames - 1));
              if (loom::view::load(history, kk) == i) {
                earlier = true;
              }
            }
            if (!earlier) seen = true;
          }
        }
        if (seen) {
          if (v > 0.0f) v = v / kTalkerRepetitionPenalty;
          else v = v * kTalkerRepetitionPenalty;
        }
      }
    }
    if (greedy == 0 && !suppress) {
      v = v / kTalkerTemperature;
    }
    scores[i] = v;
  }
  int chosen = 0;
  if (greedy != 0) {
    float best = -3.0e38f;
    int best_i = 0;
    for (int i = 0; i < VocabN; ++i) {
      if (scores[i] > best) {
        best = scores[i];
        best_i = i;
      }
    }
    chosen = best_i;
  } else {
    for (int j = 0; j < kSamplingTopK; ++j) {
      float best = -3.0e38f;
      int best_i = 0;
      for (int i = 0; i < VocabN; ++i) {
        if (scores[i] > best) {
          best = scores[i];
          best_i = i;
        }
      }
      topv[j] = best;
      topi[j] = best_i;
      scores[best_i] = -3.0e38f;
    }
    float max_v = topv[0];
    for (int j = 1; j < kSamplingTopK; ++j) {
      if (topv[j] > max_v) max_v = topv[j];
    }
    float sum = 0.0f;
    for (int j = 0; j < kSamplingTopK; ++j) {
      sum = sum + loom::scalar::approximate::expf(topv[j] - max_v);
    }
    int c0 = TalkerMode ? 1 : (2 + arg);
    int c2 = TalkerMode ? 0 : 1;
    int bits = sample_uniform_bits(seed_lo, seed_hi, c0, frame_i, c2);
    float u = static_cast<float>(bits) * (1.0f / 8388608.0f);
    float target = u * sum;
    float cumulative = 0.0f;
    int pick = topi[0];
    bool found = false;
    for (int j = 0; j < kSamplingTopK; ++j) {
      float w = loom::scalar::approximate::expf(topv[j] - max_v);
      cumulative = cumulative + w;
      if (!found && cumulative >= target) {
        pick = topi[j];
        found = true;
      }
    }
    chosen = pick;
  }
  if constexpr (TalkerMode) {
    auto outv = loom::buffer::view<1>(loom::buffer::cast<int>(output), {});
    loom::view::store(chosen, outv, Index{0});
    if (arg == 0) {
      loom::view::store(chosen, history, Index{0});
    }
  } else {
    loom::assume(loom::predicate::range(arg, 0, kCodebooks - 1));
    Index slot_i = loom::index::cast(arg);
    loom::assume(loom::predicate::range(slot_i, 0, kCodebooks - 1));
    Index code_index = frame * Index{kCodebooks} + slot_i;
    loom::assume(loom::predicate::range(code_index, 0,
                                        kMaxFrames * kCodebooks - 1));
    loom::view::store(chosen, codes, code_index);
  }
}

// gfx11 wave32 path uses workgroup memory and barriers for parallel scoring.
template <int VocabN, bool TalkerMode>
[[loom::inline]] void sampling_wave_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits,
    loom::type::buffer<unsigned char> output, int arg) {
  Index row = work_row(work);
  int frame_i = work_word(work, kWorkFrame);
  Index frame = loom::index::cast(frame_i);
  int greedy = payload_word(requests, row, kPayGreedy);
  int seed_lo = payload_word(requests, row, kPaySeedLo);
  int seed_hi = payload_word(requests, row, kPaySeedHi);
  int current = work_word(work, kWorkCurrentToken);
  loom::assume(loom::predicate::range(frame, 0, kMaxFrames - 1));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto history = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamHistoryOffset},
      loom::type::indices{Index{kMaxFrames}});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto lv = loom::buffer::view<VocabN>(logits, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if constexpr (TalkerMode) {
    if (arg == 1 && lane == Index{0}) {
      loom::view::store(current, history, frame);
    }
  }
  auto* scores_storage = loom::buffer::alloca<float,
                                               loom::memory_space::workgroup,
                                               16>(Index{VocabN});
  auto scores = loom::buffer::view<VocabN>(scores_storage, {});
  auto* topv_storage = loom::buffer::alloca<float,
                                              loom::memory_space::workgroup,
                                              16>(Index{64});
  auto topv = loom::buffer::view<64>(topv_storage, {});
  auto* topi_storage = loom::buffer::alloca<int,
                                              loom::memory_space::workgroup,
                                              16>(Index{64});
  auto topi = loom::buffer::view<64>(topi_storage, {});
  loom::kernel::workgroup::barrier();
  for (Index i = lane; i < Index{VocabN}; i = i + lanes) {
    loom::assume(loom::predicate::range(i, 0, VocabN - 1));
    float v = bf16_round(static_cast<float>(loom::view::load(lv, i)));
    int id = loom::index::cast<int>(i);
    bool suppress = false;
    if constexpr (TalkerMode) {
      suppress = id >= 2048 && id != static_cast<int>(kCodecEosId);
      if (suppress) {
        v = -3.0e38f;
      } else if (arg == 1) {
        bool seen = false;
        for (Index j = Index{0}; j <= frame; j = j + Index{1}) {
          loom::assume(loom::predicate::lt(j, Index{kMaxFrames}));
          int tok = loom::view::load(history, j);
          if (tok == id) {
            bool earlier = false;
            for (Index k = Index{0}; k < j; k = k + Index{1}) {
              loom::assume(loom::predicate::lt(k, Index{kMaxFrames}));
              if (loom::view::load(history, k) == id) earlier = true;
            }
            if (!earlier) seen = true;
          }
        }
        if (seen) {
          if (v > 0.0f) v = v / kTalkerRepetitionPenalty;
          else v = v * kTalkerRepetitionPenalty;
        }
      }
    }
    if (greedy == 0 && !suppress) {
      v = v / kTalkerTemperature;
    }
    loom::view::store(v, scores, i);
  }
  loom::kernel::workgroup::barrier();
  int chosen = 0;
  if (greedy != 0) {
    float local_max = -3.0e38f;
    for (Index i = lane; i < Index{VocabN}; i = i + lanes) {
      loom::assume(loom::predicate::range(i, 0, VocabN - 1));
      float v = loom::view::load(scores, i);
      if (v > local_max) local_max = v;
    }
    float gmax = loom::kernel::workgroup::reduce::maxnumf(local_max);
    unsigned local_idx = static_cast<unsigned>(VocabN);
    for (Index i = lane; i < Index{VocabN}; i = i + lanes) {
      loom::assume(loom::predicate::range(i, 0, VocabN - 1));
      float v = loom::view::load(scores, i);
      if (v == gmax) {
        unsigned idx = static_cast<unsigned>(loom::index::cast<int>(i));
        if (idx < local_idx) local_idx = idx;
      }
    }
    unsigned best = loom::kernel::workgroup::reduce::minui(local_idx);
    chosen = static_cast<int>(best);
  } else {
    for (int j = 0; j < kSamplingTopK; ++j) {
      float local_max = -3.0e38f;
      for (Index i = lane; i < Index{VocabN}; i = i + lanes) {
        loom::assume(loom::predicate::range(i, 0, VocabN - 1));
        float v = loom::view::load(scores, i);
        if (v > local_max) local_max = v;
      }
      float gmax = loom::kernel::workgroup::reduce::maxnumf(local_max);
      unsigned local_idx = static_cast<unsigned>(VocabN);
      for (Index i = lane; i < Index{VocabN}; i = i + lanes) {
        loom::assume(loom::predicate::range(i, 0, VocabN - 1));
        float v = loom::view::load(scores, i);
        if (v == gmax) {
          unsigned idx = loom::index::cast<unsigned>(i);
          if (idx < local_idx) local_idx = idx;
        }
      }
      unsigned best = loom::kernel::workgroup::reduce::minui(local_idx);
      if (lane == Index{0}) {
        loom::view::store(gmax, topv, loom::index::cast(j));
        loom::view::store(static_cast<int>(best), topi, loom::index::cast(j));
        Index best_i = loom::index::cast(best);
        loom::assume(loom::predicate::range(best_i, 0, VocabN - 1));
        loom::view::store(-3.0e38f, scores, best_i);
      }
      loom::kernel::workgroup::barrier();
    }
    if (lane == Index{0}) {
      float max_v = -3.0e38f;
      for (int j = 0; j < kSamplingTopK; ++j) {
        float v = loom::view::load(topv, loom::index::cast(j));
        if (v > max_v) max_v = v;
      }
      float sum = 0.0f;
      for (int j = 0; j < kSamplingTopK; ++j) {
        float v = loom::view::load(topv, loom::index::cast(j));
        sum = sum + loom::scalar::approximate::expf(v - max_v);
      }
      int c0 = TalkerMode ? 1 : (2 + arg);
      int c2 = TalkerMode ? 0 : 1;
      int bits = sample_uniform_bits(seed_lo, seed_hi, c0, frame_i, c2);
      float u = static_cast<float>(bits) * (1.0f / 8388608.0f);
      float target = u * sum;
      float cumulative = 0.0f;
      int pick = loom::view::load(topi, Index{0});
      bool found = false;
      for (int j = 0; j < kSamplingTopK; ++j) {
        float v = loom::view::load(topv, loom::index::cast(j));
        float w = loom::scalar::approximate::expf(v - max_v);
        cumulative = cumulative + w;
        if (!found && cumulative >= target) {
          pick = loom::view::load(topi, loom::index::cast(j));
          found = true;
        }
      }
      chosen = pick;
    }
  }
  if constexpr (TalkerMode) {
    if (lane == Index{0}) {
      auto outv = loom::buffer::view<1>(loom::buffer::cast<int>(output), {});
      loom::view::store(chosen, outv, Index{0});
      if (arg == 0) {
        loom::view::store(chosen, history, Index{0});
      }
    }
  } else {
    if (lane == Index{0}) {
      loom::assume(loom::predicate::range(arg, 0, kCodebooks - 1));
      Index slot_i = loom::index::cast(arg);
      loom::assume(loom::predicate::range(slot_i, 0, kCodebooks - 1));
      Index code_index = frame * Index{kCodebooks} + slot_i;
      loom::assume(loom::predicate::range(code_index, 0,
                                          kMaxFrames * kCodebooks - 1));
      loom::view::store(chosen, codes, code_index);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.sample_talker")
void tts_sample_talker_impl(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const unsigned char> requests,
                            loom::type::buffer<unsigned char> streams,
                            loom::type::buffer<const BFloat> logits,
                            loom::type::buffer<unsigned char> output,
                            int phase_arg);

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_sample_talker_impl)
[[loom::priority(1)]]
void tts_sample_talker_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits,
    loom::type::buffer<unsigned char> output, int phase_arg) {
  sampling_fallback_body<kTalkerVocab, true>(work, requests, streams, logits,
                                             output, phase_arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_sample_talker_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void tts_sample_talker_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits,
    loom::type::buffer<unsigned char> output, int phase_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  sampling_wave_body<kTalkerVocab, true>(work, requests, streams, logits,
                                         output, phase_arg);
}

static loom::kernel::configuration config_tts_sample() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_tts_sample), loom::symbol("tts_sample_talker")]]
void tts_sample_talker(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const unsigned char> requests,
                       loom::type::buffer<unsigned char> streams,
                       loom::type::buffer<const BFloat> logits,
                       loom::type::buffer<unsigned char> output,
                       int phase_arg) {
  loom::template_apply<tts_sample_talker_impl>(work, requests, streams,
                                               logits, output, phase_arg);
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("tts.sample_predictor")
void tts_sample_predictor_impl(loom::type::buffer<unsigned char> work,
                               loom::type::buffer<const unsigned char> requests,
                               loom::type::buffer<unsigned char> streams,
                               loom::type::buffer<const BFloat> logits,
                               int code_slot);

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_sample_predictor_impl)
[[loom::priority(1)]]
void tts_sample_predictor_fallback(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits, int code_slot) {
  sampling_fallback_body<kCodecVocab, false>(work, requests, streams, logits,
                                             streams, code_slot);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(tts_sample_predictor_impl)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void tts_sample_predictor_wave32(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const unsigned char> requests,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> logits, int code_slot)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  sampling_wave_body<kCodecVocab, false>(work, requests, streams, logits,
                                         streams, code_slot);
}

[[loom::kernel(config_tts_sample), loom::symbol("tts_sample_predictor")]]
void tts_sample_predictor(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const unsigned char> requests,
                          loom::type::buffer<unsigned char> streams,
                          loom::type::buffer<const BFloat> logits,
                          int code_slot) {
  loom::template_apply<tts_sample_predictor_impl>(work, requests, streams,
                                                  logits, code_slot);
}
