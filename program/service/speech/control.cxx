// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz speech service ABI 2 host control program: voice tag
// validation, request prompt construction and tokenization, work/cohort
// packing, stage submission, feedback interpretation and PCM block
// publication.

#include "service.h"

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("input")]] EncodeResult encode(ConstBytes text, int flags,
                                              long long capacity);
[[loom::import("runner")]] long long execute_5(
    int stage, HalBufferPtr work, HalBufferPtr requests,
    HalBufferPtr conditioning, HalBufferPtr streams, HalBufferPtr output);
[[loom::import("runner")]] long long feedback(int slot, HalBufferPtr source,
                                              long long offset,
                                              long long length);

using ByteView = loom::type::view<loom::type::shape<loom::type::dynamic>,
                                  const unsigned char>;
using MutableByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, unsigned char>;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static Offset offset_from(long long value) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  return loom::offset::cast(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static MutableByteView mutable_byte_view(Bytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static int load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return static_cast<int>(loom::view::load(view, at));
}

static void store_byte(MutableByteView view, long long position, int value) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  loom::view::store(static_cast<unsigned char>(value), view, at);
}

static int byte_at(ConstBytes buffer, long long position) {
  return load_byte(byte_view(buffer), position);
}

static void put_byte(Bytes buffer, long long position, int value) {
  store_byte(mutable_byte_view(buffer), position, value);
}

static int read_i32(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  int b0 = byte_at(buffer, offset);
  int b1 = byte_at(buffer, offset + 1);
  int b2 = byte_at(buffer, offset + 2);
  int b3 = byte_at(buffer, offset + 3);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static long long read_i64(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long lo = 0;
  unsigned long long hi = 0;
  int shift = 0;
  for (int i = 0; i < 4; i = i + 1) {
    unsigned long long byte =
        static_cast<unsigned long long>(byte_at(buffer, offset + i));
    lo = lo | (byte << shift);
    shift = shift + 8;
  }
  shift = 0;
  for (int i = 4; i < 8; i = i + 1) {
    unsigned long long byte =
        static_cast<unsigned long long>(byte_at(buffer, offset + i));
    hi = hi | (byte << shift);
    shift = shift + 8;
  }
  unsigned long long bits = lo | (hi << 32);
  return static_cast<long long>(bits);
}

static void put_i32(Bytes buffer, long long offset, int value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  put_byte(buffer, offset, value & 255);
  put_byte(buffer, offset + 1, (value >> 8) & 255);
  put_byte(buffer, offset + 2, (value >> 16) & 255);
  put_byte(buffer, offset + 3, (value >> 24) & 255);
}

static void put_i64(Bytes buffer, long long offset, long long value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long bits = static_cast<unsigned long long>(value);
  for (int i = 0; i < 8; i = i + 1) {
    unsigned long long byte = (bits >> (i * 8)) & 255ULL;
    put_byte(buffer, offset + i, static_cast<int>(byte));
  }
}

static Bytes alloc_bytes(long long size) {
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 8>(offset_from(size));
  Bytes result = loom::buffer::root(pointer);
  loom::buffer::fill(0, result, Offset{0}, offset_from(size));
  return result;
}

static Bytes copy_range(ConstBytes source, long long begin,
                        long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Bytes result = alloc_bytes(length);
  if (length > 0) {
    loom::buffer::copy(source, offset_from(begin), result, Offset{0},
                       offset_from(length));
  }
  return result;
}

static void copy_into(Bytes target, long long target_offset,
                      ConstBytes source, long long source_offset,
                      long long length) {
  if (length > 0) {
    loom::assume(loom::predicate::range(target_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(source_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(length, 0,
                                        9223372036854775807LL));
    loom::buffer::copy(source, offset_from(source_offset), target,
                       offset_from(target_offset), offset_from(length));
  }
}

static void append_literal(Bytes target, long long* cursor,
                           ConstBytes literal) {
  long long length = byte_length(literal);
  copy_into(target, *cursor, literal, 0, length);
  *cursor = *cursor + length;
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

static int state_get(ConstBytes state, int word) {
  return read_i32(state, static_cast<long long>(word) * 4);
}

static void state_set(Bytes state, int word, int value) {
  put_i32(state, static_cast<long long>(word) * 4, value);
}

static long long clamp_frame_chunk(long long frames) {
  if (frames > kDecodeChunkFrames) return kDecodeChunkFrames;
  return frames;
}

// --- Cold model state helpers -------------------------------------------

static int variant_from_config() {
  return loom::index::cast<int>(tts_variant_type);
}

// --- Voice upload -------------------------------------------------------

[[loom::symbol("speech_prepare_voice_v2")]]
VoiceValue speech_prepare_voice_v2(Bytes model, long long slot,
                                   Bytes samples, long long rate,
                                   long long channels) {
  int variant = variant_from_config();
  if (variant == 2) {
    check_valid(slot >= 0 && slot < 16,
                loom::buffer::constant("Qwen3-TTS Base voice slot is invalid"));
    check_valid(rate >= 4000 && rate <= 192000 && channels >= 1 &&
                    channels <= 8,
                loom::buffer::constant(
                    "Qwen3-TTS Base reference audio geometry is unsupported"));
    long long sample_bytes = byte_length(as_const(samples));
    long long frame_bytes = 4 * channels;
    check_valid(sample_bytes > 0 && sample_bytes % frame_bytes == 0,
                loom::buffer::constant(
                    "Qwen3-TTS Base reference audio is malformed"));
    long long frames = sample_bytes / frame_bytes;
    long long out_frames =
        rate == kSampleRate ? frames : (frames * kSampleRate) / rate;
    check_valid(out_frames >= 2048 && out_frames <= 480000,
                loom::buffer::constant(
                    "Qwen3-TTS Base reference audio must be 0.085..20 seconds"));
    Bytes pcm = alloc_bytes(out_frames * 4);
    Index source_count = loom::index::cast(frames * channels);
    Index out_count = loom::index::cast(out_frames);
    auto src = loom::buffer::view<loom::type::dynamic>(
        loom::buffer::cast<const float>(as_const(samples)),
        loom::type::indices{source_count});
    auto dst = loom::buffer::view<loom::type::dynamic>(
        loom::buffer::cast<float>(pcm), loom::type::indices{out_count});
    if (rate == kSampleRate) {
      for (long long i = 0; i < out_frames; i = i + 1) {
        float sum = 0.0f;
        for (long long c = 0; c < channels; c = c + 1) {
          Index si = loom::index::cast(i * channels + c);
          loom::assume(loom::predicate::ge(si, Index{0}));
          loom::assume(loom::predicate::lt(si, source_count));
          sum = sum + loom::view::load(src, si);
        }
        sum = sum / static_cast<float>(channels);
        Index di = loom::index::cast(i);
        loom::assume(loom::predicate::ge(di, Index{0}));
        loom::assume(loom::predicate::lt(di, out_count));
        loom::view::store(sum, dst, di);
      }
    } else {
      for (long long i = 0; i < out_frames; i = i + 1) {
        long long pos_num = i * rate;
        long long idx = pos_num / kSampleRate;
        long long rem = pos_num - idx * kSampleRate;
        long long i0 = idx < frames ? idx : frames - 1;
        long long i1 = idx + 1 < frames ? idx + 1 : frames - 1;
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (long long c = 0; c < channels; c = c + 1) {
          Index a = loom::index::cast(i0 * channels + c);
          Index b = loom::index::cast(i1 * channels + c);
          loom::assume(loom::predicate::ge(a, Index{0}));
          loom::assume(loom::predicate::ge(b, Index{0}));
          loom::assume(loom::predicate::lt(a, source_count));
          loom::assume(loom::predicate::lt(b, source_count));
          s0 = s0 + loom::view::load(src, a);
          s1 = s1 + loom::view::load(src, b);
        }
        s0 = s0 / static_cast<float>(channels);
        s1 = s1 / static_cast<float>(channels);
        float frac = static_cast<float>(rem) / static_cast<float>(kSampleRate);
        float value = s0 + (s1 - s0) * frac;
        Index di = loom::index::cast(i);
        loom::assume(loom::predicate::ge(di, Index{0}));
        loom::assume(loom::predicate::lt(di, out_count));
        loom::view::store(value, dst, di);
      }
    }
    long long pcm_bytes = out_frames * 4;
    Bytes state = alloc_bytes(kStateBytes + pcm_bytes);
    copy_into(state, kStateBytes, as_const(pcm), 0, pcm_bytes);
    state_set(state, kStatePhase, static_cast<int>(kPhaseVoiceUpload));
    state_set(state, kStateVariant, variant);
    state_set(state, kStateStagePrefill, read_i32(as_const(model), 0));
    state_set(state, kStateStagePredictor, read_i32(as_const(model), 4));
    state_set(state, kStateStageTalker, read_i32(as_const(model), 8));
    state_set(state, kStateStageDecode, read_i32(as_const(model), 12));
    state_set(state, kStateStageUpload, read_i32(as_const(model), 16));
    state_set(state, kStateVoiceSlot, static_cast<int>(slot));
    state_set(state, kStateUploadBytes, static_cast<int>(pcm_bytes));
    Bytes voice = alloc_bytes(kVoiceStateBytes);
    put_i32(voice, kVoiceVariant * 4, variant);
    put_i32(voice, kVoiceSpeaker * 4, -1);
    put_i32(voice, kVoiceLanguage * 4, -1);
    put_i32(voice, kVoiceSlot * 4, static_cast<int>(slot));
    Bytes payload = alloc_bytes(0);
    return {voice, state, payload};
  }
  check_valid(rate == kSampleRate && channels == 1,
              loom::buffer::constant(
                  "Qwen3-TTS voice tags require 24000 Hz mono audio"));
  long long sample_bytes = byte_length(as_const(samples));
  check_valid(sample_bytes == 4,
              loom::buffer::constant(
                  "Qwen3-TTS built-in voices use synthetic one-sample tags; "
                  "upload cloning is available only in the Base variant"));
  auto sv = loom::buffer::view<1>(loom::buffer::cast<const float>(samples),
                                  {});
  float value = loom::view::load(sv, Index{0});
  float f = value * 16.0f - 1.0f;
  int idx = static_cast<int>(f + 0.5f);
  float expected = static_cast<float>(idx + 1) / 16.0f;
  float diff = value - expected;
  if (diff < 0.0f) diff = -diff;
  int max_voices = variant == 0 ? 11 : 2;
  check_valid(idx >= 0 && idx < max_voices && diff < 1.0e-4f,
              loom::buffer::constant(
                  "Qwen3-TTS voice tag does not match a built-in voice"));
  int speaker = -1;
  int language = static_cast<int>(kLangEnglish);
  if (variant == 0) {
    static const int speakers[11] = {3066, 3065, 3010, 3061, 2861,
                                     2873, 2864, 2875, 2878, 3065, 3061};
    speaker = speakers[idx];
    if (idx >= 9) language = static_cast<int>(kLangChinese);
  } else {
    if (idx == 1) language = static_cast<int>(kLangChinese);
  }
  Bytes voice = alloc_bytes(kVoiceStateBytes);
  put_i32(voice, kVoiceVariant * 4, variant);
  put_i32(voice, kVoiceSpeaker * 4, speaker);
  put_i32(voice, kVoiceLanguage * 4, language);
  put_i32(voice, kVoiceSlot * 4, static_cast<int>(slot));

  Bytes state = alloc_bytes(kStateBytes);
  state_set(state, kStatePhase, static_cast<int>(kPhaseVoiceUpload));
  state_set(state, kStateVariant, variant);
  state_set(state, kStateStagePrefill, read_i32(as_const(model), 0));
  state_set(state, kStateStagePredictor, read_i32(as_const(model), 4));
  state_set(state, kStateStageTalker, read_i32(as_const(model), 8));
  state_set(state, kStateStageDecode, read_i32(as_const(model), 12));
  state_set(state, kStateStageUpload, read_i32(as_const(model), 16));
  state_set(state, kStateVoiceSlot, static_cast<int>(slot));
  Bytes payload = alloc_bytes(0);
  return {voice, state, payload};
}

// --- Request preparation ------------------------------------------------

[[loom::symbol("speech_prepare_request_v2")]]
RequestValue speech_prepare_request_v2(Bytes model, Bytes text, Bytes voice,
                                       Bytes instructions, long long seed,
                                       float speed) {
  float one = 1.0f;
  check_valid(speed == one,
              loom::buffer::constant("Qwen3-TTS supports speed 1 only"));
  long long voice_len = byte_length(as_const(voice));
  check_valid(voice_len == kVoiceStateBytes,
              loom::buffer::constant("Qwen3-TTS voice state is invalid"));
  int kind = read_i32(as_const(voice), 0);
  int speaker = read_i32(as_const(voice), 4);
  int language = read_i32(as_const(voice), 8);
  int slot = read_i32(as_const(voice), 12);
  int variant = variant_from_config();
  check_valid(kind == variant,
              loom::buffer::constant(
                  "Qwen3-TTS voice does not match the loaded variant"));

  long long text_len = byte_length(as_const(text));
  check_valid(text_len > 0 && text_len <= 4096,
              loom::buffer::constant(
                  "Qwen3-TTS input text must be 1..4096 UTF-8 bytes"));
  long long instr_len = byte_length(as_const(instructions));
  check_valid(instr_len <= 1024,
              loom::buffer::constant(
                  "Qwen3-TTS instructions exceed 1024 UTF-8 bytes"));
  bool base_speaker = variant == 2;
  if (variant == 1) {
    check_valid(instr_len > 0,
                loom::buffer::constant(
                    "Qwen3-TTS VoiceDesign requires a voice description in "
                    "instructions"));
  }
  if (base_speaker) {
    check_valid(instr_len == 0 && speaker == -1 && language == -1,
                loom::buffer::constant(
                    "Qwen3-TTS Base voices are reference-audio embeddings and "
                    "do not take instructions or tag speakers"));
  }

  // Main assistant prompt.
  Bytes main_text = alloc_bytes(8192);
  long long cursor = 0;
  append_literal(main_text, &cursor,
                 lit(loom::buffer::constant("<|im_start|>assistant\n")));
  copy_into(main_text, cursor, as_const(text), 0, text_len);
  cursor = cursor + text_len;
  append_literal(main_text, &cursor,
                 lit(loom::buffer::constant(
                     "<|im_end|>\n<|im_start|>assistant\n")));
  check_valid(cursor <= 8192,
              loom::buffer::constant("Qwen3-TTS prompt exceeds capacity"));
  Bytes token_text = copy_range(as_const(main_text), 0, cursor);
  EncodeResult main_enc =
      encode(as_const(token_text), 0, kMaxPromptTokens + 1);
  long long main_count = main_enc.count;
  check_valid(main_count <= kMaxPromptTokens,
              loom::buffer::constant(
                  "Qwen3-TTS prompt exceeds token capacity (over)"));
  check_valid(main_count >= 8,
              loom::buffer::constant(
                  "Qwen3-TTS prompt exceeds token capacity (short)"));
  check_valid(read_i32(as_const(main_enc.tokens), 0) ==
                      static_cast<int>(kImStartToken) &&
                  read_i32(as_const(main_enc.tokens), 4) ==
                      static_cast<int>(kAssistantToken) &&
                  read_i32(as_const(main_enc.tokens), 8) == 198,
              loom::buffer::constant("Qwen3-TTS prompt prefix mismatch"));
  long long tail = main_count - 5;
  check_valid(read_i32(as_const(main_enc.tokens), tail * 4) ==
                      static_cast<int>(kImEndToken) &&
                  read_i32(as_const(main_enc.tokens), (tail + 1) * 4) ==
                      198 &&
                  read_i32(as_const(main_enc.tokens), (tail + 2) * 4) ==
                      static_cast<int>(kImStartToken) &&
                  read_i32(as_const(main_enc.tokens), (tail + 3) * 4) ==
                      static_cast<int>(kAssistantToken) &&
                  read_i32(as_const(main_enc.tokens), (tail + 4) * 4) == 198,
              loom::buffer::constant(
                  "Qwen3-TTS prompt suffix mismatch (unsupported special "
                  "tokens in input text?)"));
  long long text_count = main_count - 8;
  check_valid(text_count >= 1,
              loom::buffer::constant("Qwen3-TTS input produced no text tokens"));
  for (long long i = 0; i < main_count; i = i + 1) {
    int tok = read_i32(as_const(main_enc.tokens), i * 4);
    check_valid(tok >= 0 && tok < kTextVocab,
                loom::buffer::constant(
                    "Qwen3-TTS prompt token outside vocabulary"));
  }

  // Optional instruction prompt (already includes its role wrapper).
  Bytes instr_text = alloc_bytes(4096);
  long long instr_tokens = 0;
  EncodeResult instr_enc = {alloc_bytes(0), 0};
  if (instr_len > 0) {
    long long icursor = 0;
    append_literal(instr_text, &icursor,
                   lit(loom::buffer::constant("<|im_start|>user\n")));
    copy_into(instr_text, icursor, as_const(instructions), 0, instr_len);
    icursor = icursor + instr_len;
    append_literal(instr_text, &icursor,
                   lit(loom::buffer::constant("<|im_end|>\n")));
    check_valid(icursor <= 4096,
                loom::buffer::constant(
                    "Qwen3-TTS instruction template exceeds capacity"));
    Bytes instr_live = copy_range(as_const(instr_text), 0, icursor);
    instr_enc = encode(as_const(instr_live), 0, kMaxInstructTokens + 1);
    instr_tokens = instr_enc.count;
    check_valid(instr_tokens <= kMaxInstructTokens && instr_tokens > 0,
                loom::buffer::constant(
                    "Qwen3-TTS instruction exceeds token capacity"));
    for (long long i = 0; i < instr_tokens; i = i + 1) {
      int tok = read_i32(as_const(instr_enc.tokens), i * 4);
      check_valid(tok >= 0 && tok < kTextVocab,
                  loom::buffer::constant(
                      "Qwen3-TTS instruction token outside vocabulary"));
    }
  }

  int prefix_len = language >= 0 ? 4 : 3;
  bool has_speaker = speaker >= 0 || base_speaker;
  int codec_len = prefix_len + (has_speaker ? 1 : 0) + 2;
  long long prompt_tokens =
      instr_tokens + 4 + text_count + static_cast<long long>(codec_len);
  check_valid(prompt_tokens <= kMaxPromptTokens,
              loom::buffer::constant(
                  "Qwen3-TTS combined prompt exceeds 768 tokens"));
  check_valid(prompt_tokens < kContextCapacity,
              loom::buffer::constant(
                  "Qwen3-TTS prompt consumes the full talker context"));
  long long max_frames = kContextCapacity - prompt_tokens;
  if (max_frames > kMaxFrames) max_frames = kMaxFrames;
  check_valid(max_frames >= 1,
              loom::buffer::constant("Qwen3-TTS no generation budget"));

  int greedy = 0;
  int seed_lo = 0;
  int seed_hi = 0;
  if (seed == -1LL) {
    greedy = 1;
  } else {
    unsigned long long bits = static_cast<unsigned long long>(seed);
    seed_lo = static_cast<int>(bits & 0xffffffffULL);
    seed_hi = static_cast<int>(bits >> 32);
  }

  // Build the immutable request payload.
  Bytes payload = alloc_bytes(kInputStride);
  put_i32(payload, kPayVariant * 4, variant);
  put_i32(payload, kPayMode * 4, 0);
  put_i32(payload, kPaySpeaker * 4, speaker);
  put_i32(payload, kPayLanguage * 4, language);
  put_i32(payload, kPayMainCount * 4, static_cast<int>(main_count));
  put_i32(payload, kPayTextCount * 4, static_cast<int>(text_count));
  put_i32(payload, kPayInstructCount * 4, static_cast<int>(instr_tokens));
  put_i32(payload, kPayRefCount * 4, 0);
  put_i32(payload, kPayRefCodeCount * 4, 0);
  put_i32(payload, kPaySeedLo * 4, seed_lo);
  put_i32(payload, kPaySeedHi * 4, seed_hi);
  put_i32(payload, kPayGreedy * 4, greedy);
  int codec_count = prefix_len + 2;
  put_i32(payload, kPayCodecCount * 4, codec_count);
  put_i32(payload, kPayVoiceSlot * 4, slot);
  put_i32(payload, kPayFlags * 4, base_speaker ? 1 : 0);
  copy_into(payload, kPayloadMainOffset, as_const(main_enc.tokens), 0,
            main_count * 4);
  if (instr_tokens > 0) {
    copy_into(payload, kPayloadInstructOffset, as_const(instr_enc.tokens), 0,
              instr_tokens * 4);
  }
  // Codec prefix token list: [think/nothink setup ... pad, bos].
  int cpos = 0;
  if (language >= 0) {
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecThinkId));
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecThinkBosId));
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4, language);
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecThinkEosId));
  } else {
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecNothinkId));
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecThinkBosId));
    put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
            static_cast<int>(kCodecThinkEosId));
  }
  put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
          static_cast<int>(kCodecPadId));
  put_i32(payload, kPayloadCodecOffset + (cpos++) * 4,
          static_cast<int>(kCodecBosId));
  check_valid(cpos == codec_count,
              loom::buffer::constant("Qwen3-TTS codec prefix mismatch"));

  Bytes state = alloc_bytes(kStateBytes);
  state_set(state, kStatePhase, static_cast<int>(kPhasePrefill));
  state_set(state, kStateVariant, variant);
  state_set(state, kStateSpeaker, speaker);
  state_set(state, kStateLanguage, language);
  state_set(state, kStateMainCount, static_cast<int>(main_count));
  state_set(state, kStateTextCount, static_cast<int>(text_count));
  state_set(state, kStateInstructCount, static_cast<int>(instr_tokens));
  state_set(state, kStatePrefixLen, prefix_len);
  state_set(state, kStatePromptTokens, static_cast<int>(prompt_tokens));
  state_set(state, kStateMaxFrames, static_cast<int>(max_frames));
  state_set(state, kStateFrameIndex, 0);
  state_set(state, kStateCurrentToken, 0);
  state_set(state, kStateGenerated, 0);
  state_set(state, kStateDecoded, 0);
  state_set(state, kStateFinished, 0);
  state_set(state, kStateGreedy, greedy);
  state_set(state, kStateSeedLo, seed_lo);
  state_set(state, kStateSeedHi, seed_hi);
  state_set(state, kStateStagePrefill, read_i32(as_const(model), 0));
  state_set(state, kStateStagePredictor, read_i32(as_const(model), 4));
  state_set(state, kStateStageTalker, read_i32(as_const(model), 8));
  state_set(state, kStateStageDecode, read_i32(as_const(model), 12));
  state_set(state, kStateStageUpload, read_i32(as_const(model), 16));
  state_set(state, kStateVoiceSlot, slot);
  state_set(state, kStateFlags, 0);
  return {state, payload};
}

// --- Work offer ---------------------------------------------------------

[[loom::symbol("speech_prepare_work_v2")]]
WorkValue speech_prepare_work_v2(Bytes model, Bytes state) {
  (void)model;
  int phase = state_get(as_const(state), kStatePhase);
  Bytes work = alloc_bytes(kWorkHeaderBytes);
  if (phase == kPhaseVoiceUpload) {
    int stage = state_get(as_const(state), kStateStageUpload);
    int pcm_bytes = state_get(as_const(state), kStateUploadBytes);
    if (pcm_bytes > 0) {
      check_valid(pcm_bytes > 0 && pcm_bytes <= 480000 * 4 &&
                      pcm_bytes % 4 == 0,
                  loom::buffer::constant(
                      "Qwen3-TTS Base upload PCM exceeds capacity"));
      work = alloc_bytes(kWorkHeaderBytes + pcm_bytes);
      put_i32(work, kWorkStage * 4, stage);
      put_i32(work, kWorkTalkerTokens * 4, pcm_bytes / 4);
      put_i32(work, kWorkExtra * 4,
              state_get(as_const(state), kStateVoiceSlot));
      copy_into(work, kWorkHeaderBytes, as_const(state), kStateBytes,
                pcm_bytes);
    } else {
      put_i32(work, kWorkStage * 4, stage);
    }
    return {work, 1, static_cast<long long>(stage)};
  }
  if (phase == kPhasePrefill) {
    int stage = state_get(as_const(state), kStateStagePrefill);
    int prompt_tokens = state_get(as_const(state), kStatePromptTokens);
    int instr = state_get(as_const(state), kStateInstructCount);
    int text = state_get(as_const(state), kStateTextCount);
    put_i32(work, kWorkStage * 4, stage);
    put_i32(work, kWorkTalkerTokens * 4, prompt_tokens);
    put_i32(work, kWorkTalkerPosition * 4, 0);
    put_i32(work, kWorkFrame * 4, 0);
    put_i32(work, kWorkExtra * 4, instr + text + 6);
    return {work, 1, static_cast<long long>(stage)};
  }
  if (phase == kPhasePredictor) {
    int stage = state_get(as_const(state), kStateStagePredictor);
    int prompt_tokens = state_get(as_const(state), kStatePromptTokens);
    int frame = state_get(as_const(state), kStateFrameIndex);
    int token = state_get(as_const(state), kStateCurrentToken);
    put_i32(work, kWorkStage * 4, stage);
    put_i32(work, kWorkTalkerTokens * 4, 1);
    put_i32(work, kWorkTalkerPosition * 4, prompt_tokens + frame);
    put_i32(work, kWorkFrame * 4, frame);
    put_i32(work, kWorkCurrentToken * 4, token);
    return {work, 1, static_cast<long long>(stage)};
  }
  if (phase == kPhaseTalker) {
    int stage = state_get(as_const(state), kStateStageTalker);
    int prompt_tokens = state_get(as_const(state), kStatePromptTokens);
    int frame = state_get(as_const(state), kStateFrameIndex);
    int token = state_get(as_const(state), kStateCurrentToken);
    put_i32(work, kWorkStage * 4, stage);
    put_i32(work, kWorkTalkerTokens * 4, 1);
    put_i32(work, kWorkTalkerPosition * 4, prompt_tokens + frame);
    put_i32(work, kWorkFrame * 4, frame);
    put_i32(work, kWorkCurrentToken * 4, token);
    return {work, 1, static_cast<long long>(stage)};
  }
  if (phase == kPhaseDecode) {
    int stage = state_get(as_const(state), kStateStageDecode);
    int dstart = state_get(as_const(state), kStateDecodeStart);
    int dnew = state_get(as_const(state), kStateDecodeNew);
    int ctx = state_get(as_const(state), kStateDecodeCtx);
    int window = state_get(as_const(state), kStateDecodeWindow);
    int new0 = dstart - ctx;
    int keep = new0 > static_cast<int>(kDecodeCompactContext)
                   ? static_cast<int>(kDecodeCompactContext)
                   : new0;
    check_valid(new0 >= 0 && dnew > 0 && ctx >= 0 &&
                    window == new0 + dnew && new0 <= window,
                loom::buffer::constant(
                    "Qwen3-TTS decode window geometry is invalid"));
    int slice = new0 - keep;
    check_valid(slice >= 0 && keep + dnew <= kDecodeCompactMax,
                loom::buffer::constant(
                    "Qwen3-TTS compact decode slice is invalid"));
    put_i32(work, kWorkStage * 4, stage);
    put_i32(work, kWorkTalkerTokens * 4, 1);
    put_i32(work, kWorkDecodeSlice * 4, slice);
    put_i32(work, kWorkDecodeStart * 4, dstart);
    put_i32(work, kWorkDecodeNew * 4, dnew);
    put_i32(work, kWorkDecodeCtxStart * 4, ctx);
    put_i32(work, kWorkDecodeWindow * 4, window);
    return {work, 1, static_cast<long long>(stage)};
  }
  check_valid(false,
              loom::buffer::constant(
                  "Qwen3-TTS completed request has no further work"));
  return {work, 1, 0};
}

// --- Batch packing ------------------------------------------------------

[[loom::symbol("speech_prepare_batch_v2")]]
BatchValue speech_prepare_batch_v2(Bytes model, Bytes tags, Bytes ranges,
                                   Bytes packed) {
  long long ranges_len = byte_length(as_const(ranges));
  check_valid(ranges_len == 24,
              loom::buffer::constant(
                  "Qwen3-TTS serialized batch expects one request"));
  long long row = read_i64(as_const(ranges), 0);
  long long offset = read_i64(as_const(ranges), 8);
  long long length = read_i64(as_const(ranges), 16);
  long long packed_len = byte_length(as_const(packed));
  check_valid(offset >= 0 && length >= kWorkHeaderBytes &&
                  offset <= packed_len - length,
              loom::buffer::constant(
                  "Qwen3-TTS packed work range is invalid"));
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, kWorkHeaderBytes,
                                      9223372036854775807LL));
  Bytes payload = alloc_bytes(length);
  copy_into(payload, 0, as_const(packed), offset, length);
  int stage_index = read_i32(as_const(payload), kWorkStage * 4);
  long long stage_tag =
      read_i64(as_const(tags), static_cast<long long>(stage_index) * 8);
  check_valid(stage_tag == static_cast<long long>(stage_index),
              loom::buffer::constant(
                  "Qwen3-TTS packed work stage tag mismatch"));
  put_i32(payload, kWorkCount * 4, 1);
  put_i32(payload, kWorkRow0 * 4, static_cast<int>(row));
  int kind = 0;
  if (stage_index == read_i32(as_const(model), 0)) {
    kind = 0;
  } else if (stage_index == read_i32(as_const(model), 4)) {
    kind = 1;
  } else if (stage_index == read_i32(as_const(model), 8)) {
    kind = 2;
  } else if (stage_index == read_i32(as_const(model), 12)) {
    kind = 3;
  } else if (stage_index == read_i32(as_const(model), 16)) {
    kind = 4;
  } else {
    check_valid(false,
                loom::buffer::constant("Qwen3-TTS unknown stage index"));
  }
  int decode_new = read_i32(as_const(payload), kWorkDecodeNew * 4);
  Bytes plan = alloc_bytes(16);
  put_i32(plan, 0, 1);
  put_i32(plan, 4, stage_index);
  put_i32(plan, 8, decode_new);
  put_i32(plan, 12, kind);
  return {payload, plan};
}

// --- Execution and feedback ---------------------------------------------

[[loom::symbol("speech_generate_v2")]]
void speech_generate_v2(Bytes plan, HalBufferPtr work, HalBufferPtr request,
                        HalBufferPtr conditioning, HalBufferPtr stream,
                        HalBufferPtr output) {
  int stage_index = read_i32(as_const(plan), 4);
  int decode_new = read_i32(as_const(plan), 8);
  int kind = read_i32(as_const(plan), 12);
  long long executed =
      execute_5(stage_index, work, request, conditioning, stream, output);
  (void)executed;
  if (kind == 3) {
    long long length =
        kOutputHeaderBytes +
        static_cast<long long>(decode_new) * kSamplesPerFrame * 4;
    long long copied = feedback(0, output, 0, length);
    (void)copied;
  } else if (kind != 4) {
    long long copied = feedback(0, output, 0, 4);
    (void)copied;
  }
}

[[loom::symbol("speech_complete_v2")]]
CompleteValue speech_complete_v2(Bytes model, Bytes state, Bytes plan,
                                 long long ordinal, Bytes feedback) {
  (void)model;
  (void)plan;
  (void)ordinal;
  int phase = state_get(as_const(state), kStatePhase);
  long long empty_pos =
      static_cast<long long>(state_get(as_const(state), kStateDecoded)) *
      kSamplesPerFrame;
  if (phase == kPhaseVoiceUpload) {
    state_set(state, kStatePhase, static_cast<int>(kPhaseDone));
    return {0, 0, 0, 1};
  }
  if (phase == kPhasePrefill) {
    int token = read_i32(as_const(feedback), 0);
    check_valid(token >= 0 && token < kTalkerVocab,
                loom::buffer::constant(
                    "Qwen3-TTS talker produced a token outside vocabulary"));
    state_set(state, kStateCurrentToken, token);
    if (token == static_cast<int>(kCodecEosId)) {
      state_set(state, kStatePhase, static_cast<int>(kPhaseDone));
      return {empty_pos, 0, 0, 1};
    }
    state_set(state, kStateFrameIndex, 0);
    state_set(state, kStateGenerated, 0);
    state_set(state, kStatePhase, static_cast<int>(kPhasePredictor));
    return {empty_pos, 0, 0, 0};
  }
  if (phase == kPhasePredictor) {
    state_set(state, kStatePhase, static_cast<int>(kPhaseTalker));
    return {empty_pos, 0, 0, 0};
  }
  if (phase == kPhaseTalker) {
    int token = read_i32(as_const(feedback), 0);
    check_valid(token >= 0 && token < kTalkerVocab,
                loom::buffer::constant(
                    "Qwen3-TTS talker produced a token outside vocabulary"));
    int frame = state_get(as_const(state), kStateFrameIndex);
    int generated = frame + 1;
    int decoded = state_get(as_const(state), kStateDecoded);
    int max_frames = state_get(as_const(state), kStateMaxFrames);
    int finished =
        (token == static_cast<int>(kCodecEosId) || generated >= max_frames)
            ? 1
            : 0;
    state_set(state, kStateGenerated, generated);
    state_set(state, kStateCurrentToken, token);
    state_set(state, kStateFinished, finished);
    state_set(state, kStateFrameIndex, frame + 1);
    int pending = generated - decoded;
    int target = decoded == 0 ? static_cast<int>(kDecodeFirstFrames)
                              : static_cast<int>(kDecodeChunkFrames);
    bool need_decode =
        (finished != 0 && pending > 0) || (finished == 0 && pending >= target);
    if (need_decode) {
      int dstart = decoded;
      int dnew = pending;
      if (finished == 0) {
        dnew = target;
      } else {
        dnew = static_cast<int>(clamp_frame_chunk(static_cast<long long>(pending)));
      }
      int ctx = dstart > static_cast<int>(kDecodeLeftContext)
                    ? dstart - static_cast<int>(kDecodeLeftContext)
                    : 0;
      int window = dstart + dnew - ctx;
      check_valid(window <= kDecodeMaxWindow && dnew > 0,
                  loom::buffer::constant(
                      "Qwen3-TTS decode window exceeds capacity"));
      state_set(state, kStateDecodeStart, dstart);
      state_set(state, kStateDecodeNew, dnew);
      state_set(state, kStateDecodeCtx, ctx);
      state_set(state, kStateDecodeWindow, window);
      state_set(state, kStatePhase, static_cast<int>(kPhaseDecode));
      return {empty_pos, 0, 0, 0};
    }
    if (finished != 0) {
      state_set(state, kStatePhase, static_cast<int>(kPhaseDone));
      return {empty_pos, 0, 0, 1};
    }
    state_set(state, kStatePhase, static_cast<int>(kPhasePredictor));
    return {empty_pos, 0, 0, 0};
  }
  if (phase == kPhaseDecode) {
    int dstart = state_get(as_const(state), kStateDecodeStart);
    int dnew = state_get(as_const(state), kStateDecodeNew);
    int decoded = dstart + dnew;
    int generated = state_get(as_const(state), kStateGenerated);
    int finished = state_get(as_const(state), kStateFinished);
    state_set(state, kStateDecoded, decoded);
    int final =
        (finished != 0 && decoded >= generated) ? 1 : 0;
    if (final != 0) {
      state_set(state, kStatePhase, static_cast<int>(kPhaseDone));
    } else if (finished != 0 && decoded < generated) {
      int remaining = generated - decoded;
      int dnext =
          static_cast<int>(clamp_frame_chunk(static_cast<long long>(remaining)));
      int ctx = decoded > static_cast<int>(kDecodeLeftContext)
                    ? decoded - static_cast<int>(kDecodeLeftContext)
                    : 0;
      int window = decoded + dnext - ctx;
      check_valid(window <= kDecodeMaxWindow && dnext > 0,
                  loom::buffer::constant(
                      "Qwen3-TTS chained decode window exceeds capacity"));
      state_set(state, kStateDecodeStart, decoded);
      state_set(state, kStateDecodeNew, dnext);
      state_set(state, kStateDecodeCtx, ctx);
      state_set(state, kStateDecodeWindow, window);
      state_set(state, kStatePhase, static_cast<int>(kPhaseDecode));
    } else {
      state_set(state, kStatePhase, static_cast<int>(kPhasePredictor));
    }
    long long position =
        static_cast<long long>(dstart) * kSamplesPerFrame;
    long long count = static_cast<long long>(dnew) * kSamplesPerFrame;
    return {position, kOutputHeaderBytes, count, final};
  }
  return {empty_pos, 0, 0, 1};
}
