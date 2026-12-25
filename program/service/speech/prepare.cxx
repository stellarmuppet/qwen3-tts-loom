// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Cold preparation for the Qwen3-TTS-12Hz speech service (ABI 2).

#include "service.h"

struct SpeechPrepareValue {
  long long request_capacity;
  long long batch_units;
  long long input_stride;
  long long conditioning_capacity;
  long long stream_stride;
  long long batch_input_capacity;
  long long output_capacity;
  long long feedback_capacity;
  long long block_frames;
  long long sample_rate;
  long long channels;
  long long voice_capacity;
  long long voice_audio_capacity;
  ConstBytes tokenizer;
  ConstBytes name;
  Bytes model_state;
  Bytes initial_conditioning;
};

[[loom::import("prepare")]] int stage(ConstBytes root, long long tag);
[[loom::import("prepare")]] int source_scope(ConstBytes scope);
[[loom::import("prepare")]] void parameter(int stage, int binding, int input,
                                           int source, ConstBytes policy);
[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);

[[loom::symbol("speech_prepare_v2")]]
SpeechPrepareValue speech_prepare_v2(ConstBytes directory,
                                     ConstBytes options) {
  (void)directory;
  (void)options;
  int c0 = 0;
  ConstBytes prefill_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_prefill"));
  ConstBytes predictor_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_predictor"));
  ConstBytes talker_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_talker"));
  ConstBytes decode_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_decode"));
  ConstBytes upload_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_voice_upload"));
  ConstBytes upload_base_root =
      loom::buffer::root(loom::buffer::constant("qwen_tts_voice_upload_base"));
  int prefill_stage = stage(prefill_root, 0);
  int predictor_stage = stage(predictor_root, 1);
  int talker_stage = stage(talker_root, 2);
  int decode_stage = stage(decode_root, 3);
  int variant = loom::index::cast<int>(tts_variant_type);
  int upload_stage = 0;

  ConstBytes model_scope =
      loom::buffer::root(loom::buffer::constant("model"));
  int model_source = source_scope(model_scope);
  ConstBytes policy =
      loom::buffer::root(loom::buffer::constant("weights.loom"));
  parameter(prefill_stage, c0, c0, model_source, policy);
  parameter(predictor_stage, c0, c0, model_source, policy);
  parameter(talker_stage, c0, c0, model_source, policy);
  parameter(decode_stage, c0, c0, model_source, policy);
  if (variant == 2) {
    upload_stage = stage(upload_base_root, 4);
    parameter(upload_stage, c0, c0, model_source, policy);
  } else {
    upload_stage = stage(upload_root, 4);
  }

  auto* model_state_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(
          Offset{kModelStateBytes});
  Bytes model_state = loom::buffer::root(model_state_storage);
  loom::buffer::fill(0, model_state, Offset{0}, Offset{kModelStateBytes});
  auto stage_view = loom::buffer::view<kModelStateWords>(
      loom::buffer::cast<int>(model_state), {});
  loom::view::store(prefill_stage, stage_view, Index{0});
  loom::view::store(predictor_stage, stage_view, Index{1});
  loom::view::store(talker_stage, stage_view, Index{2});
  loom::view::store(decode_stage, stage_view, Index{3});
  loom::view::store(upload_stage, stage_view, Index{4});

  auto* initial_storage =
      loom::buffer::alloca<loom::memory_space::private_, 8>(Offset{16});
  Bytes initial_conditioning = loom::buffer::root(initial_storage);
  loom::buffer::fill(0, initial_conditioning, Offset{0}, Offset{16});

  ConstBytes tokenizer =
      loom::buffer::root(loom::buffer::constant("text"));
  ConstBytes name =
      loom::buffer::root(loom::buffer::constant("qwen3-tts-12hz"));

  long long output_capacity =
      kOutputHeaderBytes + kOutputBlockFrames * 4;
  return {
      2,                              // request_capacity
      1,                              // batch_units
      kInputStride,                   // input_stride
      16 * kCondStride,               // conditioning_capacity (16 voice slots)
      kStreamBytes,                   // stream_stride
      4 * 1024 * 1024,                // batch_input_capacity (Base PCM upload)
      output_capacity,                // output_capacity
      output_capacity,                // feedback_capacity
      kOutputBlockFrames,             // block_frames
      kSampleRate,                    // sample_rate
      1,                              // channels
      16,                             // voice_capacity
      2 * 1024 * 1024,                // voice_audio_capacity (bytes)
      tokenizer,
      name,
      model_state,
      initial_conditioning,
  };
}
