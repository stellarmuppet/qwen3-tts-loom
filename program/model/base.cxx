// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz Base speaker encoder (ECAPA-TDNN) and log-mel front end for
// ABI 2 reference-audio uploads. Input PCM is normalized 24 kHz mono F32,
// mixed/resampled by speech_prepare_voice_v2 on the host. The speaker encoder
// preserves the checkpoint's BF16 weights/activations with F32 accumulation;
// the mel front end follows the publisher's F32 slaney-mel STFT and casts the
// log-mel frames to BF16 before the encoder, matching extract_speaker_embedding.

#include "model_math.h"

static loom::kernel::configuration config_tts_base() {
  QWEN_TTS_LAUNCH_1024();
}

// --- Base speaker-encoder stream scratch layout (bytes) ------------------
// Upload reuses the request's stream row: no talker/predictor KV state exists
// before synthesis. All offsets are 256-byte aligned and sized for the
// 480,000-sample (20 s) upload bound.

inline constexpr long long kBaseMaxSamples = 480000;
inline constexpr long long kBaseMaxFrames = 2048;

inline constexpr long long kBaseCosOffset = 0;
inline constexpr long long kBaseSinOffset = kBaseCosOffset + 513 * 1024 * 4;
inline constexpr long long kBaseBasisOffset = kBaseSinOffset + 513 * 1024 * 4;
inline constexpr long long kBaseMelFreqOffset = kBaseBasisOffset + 128 * 513 * 4;
inline constexpr long long kBaseWindowOffset = kBaseMelFreqOffset + 1024;
inline constexpr long long kBaseYwOffset = kBaseWindowOffset + 1024 * 4;
inline constexpr long long kBaseSpecOffset = kBaseYwOffset + kBaseMaxFrames * 1024 * 4;
inline constexpr long long kBaseMelsOffset = kBaseSpecOffset + kBaseMaxFrames * 513 * 4;
inline constexpr long long kBaseX0Offset = kBaseMelsOffset + kBaseMaxFrames * 128 * 2;
inline constexpr long long kBaseX1Offset = kBaseX0Offset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseX2Offset = kBaseX1Offset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseX3Offset = kBaseX2Offset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseTmpAOffset = kBaseX3Offset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseTmpBOffset = kBaseTmpAOffset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseMfaOffset = kBaseTmpBOffset + kBaseMaxFrames * 512 * 2;
inline constexpr long long kBaseAspTdnnOffset = kBaseMfaOffset + kBaseMaxFrames * 1536 * 2;
inline constexpr long long kBaseAspAttnOffset = kBaseAspTdnnOffset + kBaseMaxFrames * 128 * 2;
inline constexpr long long kBaseMeanOffset = kBaseAspAttnOffset + kBaseMaxFrames * 1536 * 2;
inline constexpr long long kBaseStdOffset = kBaseMeanOffset + 1536 * 2;
inline constexpr long long kBaseSeMeanOffset = kBaseStdOffset + 1536 * 2;
inline constexpr long long kBaseSeHiddenOffset = kBaseSeMeanOffset + 512 * 2;
inline constexpr long long kBaseSeGateOffset = kBaseSeHiddenOffset + 128 * 2;
inline constexpr long long kBasePooledOffset = kBaseSeGateOffset + 512 * 2;
inline constexpr long long kBaseScratchBytes = kBasePooledOffset + 3072 * 2;

static_assert(kBaseScratchBytes < kStreamBytes / 2,
              "Base speaker-encoder scratch must fit well within a stream row");

[[loom::inline]] Offset base_stream_row(loom::type::buffer<unsigned char> work) {
  return loom::index::scale(work_row(work), Offset{kStreamBytes});
}

[[loom::inline]] Index base_frame_count(loom::type::buffer<unsigned char> work) {
  int samples_i = work_word(work, kWorkTalkerTokens);
  loom::assume(loom::predicate::range(samples_i, 256, kBaseMaxSamples));
  Index samples = loom::index::cast(samples_i);
  Index frames = Index{1} + (samples - Index{256}) / Index{256};
  loom::assume(loom::predicate::range(frames, 1, kBaseMaxFrames));
  return frames;
}

[[loom::inline]] Index reflect_time(Index i, Index frames_n) {
  if (i < Index{0}) i = Index{0} - i;
  if (i >= frames_n) i = frames_n + frames_n - Index{2} - i;
  loom::assume(loom::predicate::range(i, 0, kBaseMaxFrames - 1));
  return i;
}

// --- Mel front end --------------------------------------------------------

[[loom::kernel(config_tts_base), loom::symbol("tts_base_init_tables")]]
void tts_base_init_tables(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<unsigned char> streams) {
  Offset row = base_stream_row(work);
  auto window = loom::buffer::view<1024>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseWindowOffset}, {});
  auto cosv = loom::buffer::view<513 * 1024>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseCosOffset}, {});
  auto sinv = loom::buffer::view<513 * 1024>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseSinOffset}, {});
  auto melf = loom::buffer::view<130>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseMelFreqOffset}, {});
  // Hann window (periodic, torch.hann_window(1024)).
  for (Index i = grid_index(); i < Index{1024}; i = i + grid_stride()) {
    loom::assume(loom::predicate::range(i, 0, 1023));
    float angle = 6.2831853071795864769f * static_cast<float>(
        loom::index::cast<int>(i)) / 1024.0f;
    float w = 0.5f - 0.5f * loom::scalar::approximate::cosf(angle);
    loom::view::store(w, window, i);
  }
  // DFT twiddles: cos(2*pi*k*n/1024), -sin(2*pi*k*n/1024).
  constexpr Index kTwiddles = Index{513 * 1024};
  for (Index idx = grid_index(); idx < kTwiddles; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, kTwiddles));
    Index k = idx / Index{1024};
    Index n = idx - k * Index{1024};
    loom::assume(loom::predicate::range(k, 0, 512));
    loom::assume(loom::predicate::range(n, 0, 1023));
    float angle = 6.2831853071795864769f *
                  static_cast<float>(loom::index::cast<int>(k)) *
                  static_cast<float>(loom::index::cast<int>(n)) / 1024.0f;
    loom::view::store(loom::scalar::approximate::cosf(angle), cosv, idx);
    loom::view::store(-loom::scalar::approximate::sinf(angle), sinv, idx);
  }
  // Slaney mel frequency points for 128 filters (130 edges).
  constexpr float kFsp = 200.0f / 3.0f;
  constexpr float kMinLogHz = 1000.0f;
  constexpr float kMinLogMel = 15.0f;
  constexpr float kLogStep = 0.06875177742094912f;
  constexpr float kMelMax = 51.14316230071505f;
  for (Index j = grid_index(); j < Index{130}; j = j + grid_stride()) {
    loom::assume(loom::predicate::range(j, 0, 129));
    float mel = kMelMax * static_cast<float>(loom::index::cast<int>(j)) /
                129.0f;
    float hz = mel < kMinLogMel
                   ? mel * kFsp
                   : kMinLogHz * loom::scalar::approximate::expf(
                                     kLogStep * (mel - kMinLogMel));
    loom::view::store(hz, melf, j);
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_init_basis")]]
void tts_base_init_basis(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<unsigned char> streams) {
  Offset row = base_stream_row(work);
  auto basis = loom::buffer::view<128 * 513>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseBasisOffset}, {});
  auto melf = loom::buffer::view<130>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseMelFreqOffset}, {});
  constexpr Index kTotal = Index{128 * 513};
  for (Index idx = grid_index(); idx < kTotal; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, kTotal));
    Index m = idx / Index{513};
    Index k = idx - m * Index{513};
    loom::assume(loom::predicate::range(m, 0, 127));
    loom::assume(loom::predicate::range(k, 0, 512));
    float f0 = loom::view::load(melf, m);
    float f1 = loom::view::load(melf, m + Index{1});
    float f2 = loom::view::load(melf, m + Index{2});
    float freq = static_cast<float>(loom::index::cast<int>(k)) * 23.4375f;
    float lower = (freq - f0) / (f1 - f0);
    float upper = (f2 - freq) / (f2 - f1);
    float w = lower < upper ? lower : upper;
    if (w < 0.0f) w = 0.0f;
    float enorm = 2.0f / (f2 - f0);
    loom::view::store(w * enorm, basis, idx);
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_stft_prep")]]
void tts_base_stft_prep(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<unsigned char> streams) {
  int samples_i = work_word(work, kWorkTalkerTokens);
  loom::assume(loom::predicate::range(samples_i, 256, kBaseMaxSamples));
  Index samples = loom::index::cast(samples_i);
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto pcm = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(work), Offset{kWorkHeaderBytes},
      loom::type::indices{samples});
  auto window = loom::buffer::view<1024>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseWindowOffset},
      {});
  auto yw = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseYwOffset},
      loom::type::indices{frames * Index{1024}});
  Index total = frames * Index{1024};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index f = idx / Index{1024};
    Index n = idx - f * Index{1024};
    loom::assume(loom::predicate::lt(f, frames));
    loom::assume(loom::predicate::range(n, 0, 1023));
    Index pos = f * Index{256} + n - Index{384};
    if (pos < Index{0}) pos = Index{0} - pos;
    if (pos >= samples) pos = samples + samples - Index{2} - pos;
    loom::assume(loom::predicate::ge(pos, Index{0}));
    loom::assume(loom::predicate::lt(pos, samples));
    float x = loom::view::load(pcm, pos);
    float w = loom::view::load(window, n);
    loom::view::store(x * w, yw, idx);
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_dft")]]
void tts_base_dft(loom::type::buffer<unsigned char> work,
                  loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto yw = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseYwOffset},
      loom::type::indices{frames * Index{1024}});
  auto spec = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<float>(streams), row + Offset{kBaseSpecOffset},
      loom::type::indices{frames * Index{513}});
  auto cosv = loom::buffer::view<513 * 1024>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseCosOffset},
      {});
  auto sinv = loom::buffer::view<513 * 1024>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseSinOffset},
      {});
  Index total = frames * Index{513};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index f = idx / Index{513};
    Index k = idx - f * Index{513};
    loom::assume(loom::predicate::lt(f, frames));
    loom::assume(loom::predicate::range(k, 0, 512));
    float re = 0.0f;
    float im = 0.0f;
    for (Index n = Index{0}; n < Index{1024}; n = n + Index{1}) {
      float x = loom::view::load(yw, f * Index{1024} + n);
      Index t = k * Index{1024} + n;
      re = re + x * loom::view::load(cosv, t);
      im = im + x * loom::view::load(sinv, t);
    }
    float mag = loom::scalar::approximate::sqrtf(
        re * re + im * im + 1.0e-9f);
    loom::view::store(mag, spec, idx);
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_mel")]]
void tts_base_mel(loom::type::buffer<unsigned char> work,
                  loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto basis = loom::buffer::view<128 * 513>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseBasisOffset},
      {});
  auto spec = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(streams), row + Offset{kBaseSpecOffset},
      loom::type::indices{frames * Index{513}});
  auto mels = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseMelsOffset},
      loom::type::indices{frames * Index{128}});
  Index total = frames * Index{128};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index f = idx / Index{128};
    Index m = idx - f * Index{128};
    loom::assume(loom::predicate::lt(f, frames));
    loom::assume(loom::predicate::range(m, 0, 127));
    float sum = 0.0f;
    for (Index k = Index{0}; k < Index{513}; k = k + Index{1}) {
      float w = loom::view::load(basis, m * Index{513} + k);
      float s = loom::view::load(spec, f * Index{513} + k);
      sum = sum + w * s;
    }
    if (sum < 1.0e-5f) sum = 1.0e-5f;
    float value = loom::scalar::approximate::logf(sum);
    loom::view::store(static_cast<BFloat>(value), mels, idx);
  }
}

// --- BF16 ECAPA-TDNN convolutions (channels-last [T, C]) ------------------

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilN,
          int ActMode>
[[loom::inline]] void base_conv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias, Offset in_offset,
    Offset out_offset) {
  constexpr long long kCin = static_cast<long long>(CinN);
  constexpr long long kCout = static_cast<long long>(CoutN);
  constexpr long long kK = static_cast<long long>(KernelN);
  constexpr long long kD = static_cast<long long>(DilN);
  constexpr long long kPad = ((kK - 1) * kD) / 2;
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      loom::buffer::cast<const BFloat>(streams), row + in_offset,
      loom::type::indices{frames});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      loom::buffer::cast<BFloat>(streams), row + out_offset,
      loom::type::indices{frames});
  auto wv = loom::buffer::view<CoutN, CinN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index total = frames * Index{kCout};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  constexpr Index kTerms = Index{kCin * kK};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCout};
    Index co = task - t * Index{kCout};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(co, 0, kCout - 1));
    float partial = 0.0f;
    for (Index term = lane; term < kTerms; term = term + lanes) {
      loom::assume(loom::predicate::lt(term, kTerms));
      Index ci = term / Index{kK};
      Index kk = term - ci * Index{kK};
      loom::assume(loom::predicate::range(ci, 0, kCin - 1));
      loom::assume(loom::predicate::range(kk, 0, kK - 1));
      Index src = t;
      if constexpr (KernelN > 1) {
        src = reflect_time(t + kk * Index{kD} - Index{kPad}, frames);
      } else {
        loom::assume(loom::predicate::lt(t, frames));
      }
      float x = static_cast<float>(loom::view::load(iv, src, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, kk));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      if constexpr (ActMode >= 1) {
        if (y < 0.0f) y = 0.0f;
      }
      if constexpr (ActMode == 2) {
        y = bf16_round(loom::scalar::approximate::tanhf(y));
      }
      loom::view::store(static_cast<BFloat>(y), ov, t, co);
    }
  }
}

#define TTS_BASE_CONV_KERNEL(sym, Cin, Cout, K, Dil, Act)                  \
  [[loom::kernel(config_tts_base), loom::symbol(#sym)]]                    \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<unsigned char> streams,                      \
           loom::type::buffer<const BFloat> weight,                        \
           loom::type::buffer<const BFloat> bias, Offset in_offset,        \
           Offset out_offset) {                                            \
    base_conv_body<Cin, Cout, K, Dil, Act>(work, streams, weight, bias,    \
                                           in_offset, out_offset);         \
  }

TTS_BASE_CONV_KERNEL(tts_base_conv0, 128, 512, 5, 1, 1)
TTS_BASE_CONV_KERNEL(tts_base_pw512, 512, 512, 1, 1, 1)
TTS_BASE_CONV_KERNEL(tts_base_asp_conv, 128, 1536, 1, 1, 0)

// --- Res2Net chunk conv ---------------------------------------------------

[[loom::kernel(config_tts_base), loom::symbol("tts_base_res_copy")]]
void tts_base_res_copy(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto a = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseTmpAOffset},
      loom::type::indices{frames});
  auto b = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseTmpBOffset},
      loom::type::indices{frames});
  Index total = frames * Index{64};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index t = idx / Index{64};
    Index c = idx - t * Index{64};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(c, 0, 63));
    loom::view::store(loom::view::load(a, t, c), b, t, c);
  }
}

template <loom::type::size_type DilN, bool AddPrev>
[[loom::inline]] void base_res_conv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias, int chunk_arg) {
  constexpr long long kD = static_cast<long long>(DilN);
  constexpr long long kPad = kD;  // (3 - 1) * Dil / 2
  loom::assume(loom::predicate::range(chunk_arg, 1, 7));
  Index chunk = loom::index::cast(chunk_arg);
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto a = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseTmpAOffset},
      loom::type::indices{frames});
  auto b = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseTmpBOffset},
      loom::type::indices{frames});
  auto wv = loom::buffer::view<64, 64, 3>(weight, {});
  auto bv = loom::buffer::view<64>(bias, {});
  Index total = frames * Index{64};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  constexpr Index kTerms = Index{64 * 3};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{64};
    Index co = task - t * Index{64};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(co, 0, 63));
    float partial = 0.0f;
    for (Index term = lane; term < kTerms; term = term + lanes) {
      loom::assume(loom::predicate::lt(term, kTerms));
      Index ci = term / Index{3};
      Index kk = term - ci * Index{3};
      loom::assume(loom::predicate::range(ci, 0, 63));
      loom::assume(loom::predicate::range(kk, 0, 2));
      Index src = reflect_time(t + kk * Index{kD} - Index{kPad}, frames);
      Index ci_global = chunk * Index{64} + ci;
      float x = static_cast<float>(loom::view::load(a, src, ci_global));
      if constexpr (AddPrev) {
        Index prev = (chunk - Index{1}) * Index{64} + ci;
        float p = static_cast<float>(loom::view::load(b, src, prev));
        x = bf16_round(x + p);
      }
      float w = static_cast<float>(loom::view::load(wv, co, ci, kk));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      if (y < 0.0f) y = 0.0f;
      loom::view::store(static_cast<BFloat>(y), b, t, chunk * Index{64} + co);
    }
  }
}

#define TTS_BASE_RES_KERNEL(sym, Dil, AddPrev)                              \
  [[loom::kernel(config_tts_base), loom::symbol(#sym)]]                     \
  void sym(loom::type::buffer<unsigned char> work,                          \
           loom::type::buffer<unsigned char> streams,                       \
           loom::type::buffer<const BFloat> weight,                         \
           loom::type::buffer<const BFloat> bias, int chunk_arg) {          \
    base_res_conv_body<Dil, AddPrev>(work, streams, weight, bias,           \
                                     chunk_arg);                            \
  }

TTS_BASE_RES_KERNEL(tts_base_res_d2_noadd, 2, false)
TTS_BASE_RES_KERNEL(tts_base_res_d2_add, 2, true)
TTS_BASE_RES_KERNEL(tts_base_res_d3_noadd, 3, false)
TTS_BASE_RES_KERNEL(tts_base_res_d3_add, 3, true)
TTS_BASE_RES_KERNEL(tts_base_res_d4_noadd, 4, false)
TTS_BASE_RES_KERNEL(tts_base_res_d4_add, 4, true)

// --- Squeeze-excitation blocks -------------------------------------------

[[loom::kernel(config_tts_base), loom::symbol("tts_base_se_mean")]]
void tts_base_se_mean(loom::type::buffer<unsigned char> work,
                      loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto a = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseTmpAOffset},
      loom::type::indices{frames});
  auto mean = loom::buffer::view<512>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseSeMeanOffset},
      {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index c = static_cast<Index>(loom::kernel::workgroup::id.x);
       c < Index{512}; c = c + task_stride) {
    loom::assume(loom::predicate::range(c, 0, 511));
    float partial = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      partial = partial + static_cast<float>(loom::view::load(a, t, c));
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float value = bf16_round(sum / static_cast<float>(
                                          loom::index::cast<int>(frames)));
      loom::view::store(static_cast<BFloat>(value), mean, c);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_se_fc1")]]
void tts_base_se_fc1(loom::type::buffer<unsigned char> work,
                     loom::type::buffer<unsigned char> streams,
                     loom::type::buffer<const BFloat> weight,
                     loom::type::buffer<const BFloat> bias) {
  Offset row = base_stream_row(work);
  auto input = loom::buffer::view<512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseSeMeanOffset},
      {});
  auto out = loom::buffer::view<128>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseSeHiddenOffset},
      {});
  auto wv = loom::buffer::view<128, 512, 1>(weight, {});
  auto bv = loom::buffer::view<128>(bias, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index co = static_cast<Index>(loom::kernel::workgroup::id.x);
       co < Index{128}; co = co + task_stride) {
    loom::assume(loom::predicate::range(co, 0, 127));
    float partial = 0.0f;
    for (Index ci = lane; ci < Index{512}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 511));
      float x = static_cast<float>(loom::view::load(input, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      if (y < 0.0f) y = 0.0f;
      loom::view::store(static_cast<BFloat>(y), out, co);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_se_fc2")]]
void tts_base_se_fc2(loom::type::buffer<unsigned char> work,
                     loom::type::buffer<unsigned char> streams,
                     loom::type::buffer<const BFloat> weight,
                     loom::type::buffer<const BFloat> bias) {
  Offset row = base_stream_row(work);
  auto input = loom::buffer::view<128>(
      loom::buffer::cast<const BFloat>(streams),
      row + Offset{kBaseSeHiddenOffset}, {});
  auto out = loom::buffer::view<512>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseSeGateOffset}, {});
  auto wv = loom::buffer::view<512, 128, 1>(weight, {});
  auto bv = loom::buffer::view<512>(bias, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index co = static_cast<Index>(loom::kernel::workgroup::id.x);
       co < Index{512}; co = co + task_stride) {
    loom::assume(loom::predicate::range(co, 0, 511));
    float partial = 0.0f;
    for (Index ci = lane; ci < Index{128}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 127));
      float x = static_cast<float>(loom::view::load(input, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      float gate = 1.0f / (1.0f + loom::scalar::approximate::expf(-y));
      loom::view::store(static_cast<BFloat>(bf16_round(gate)), out, co);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_se_combine")]]
void tts_base_se_combine(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<unsigned char> streams,
                         Offset residual_offset, Offset out_offset) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto a = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseTmpAOffset},
      loom::type::indices{frames});
  auto residual = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + residual_offset,
      loom::type::indices{frames});
  auto out = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<BFloat>(streams), row + out_offset,
      loom::type::indices{frames});
  auto gate = loom::buffer::view<512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseSeGateOffset},
      {});
  Index total = frames * Index{512};
  for (Index idx = grid_index(); idx < total; idx = idx + grid_stride()) {
    loom::assume(loom::predicate::lt(idx, total));
    Index t = idx / Index{512};
    Index c = idx - t * Index{512};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(c, 0, 511));
    float h = static_cast<float>(loom::view::load(a, t, c));
    float g = static_cast<float>(loom::view::load(gate, c));
    float prod = bf16_round(h * g);
    float res = static_cast<float>(loom::view::load(residual, t, c));
    loom::view::store(static_cast<BFloat>(bf16_round(prod + res)), out, t, c);
  }
}

// --- Multi-layer feature aggregation -------------------------------------

[[loom::kernel(config_tts_base), loom::symbol("tts_base_mfa")]]
void tts_base_mfa(loom::type::buffer<unsigned char> work,
                  loom::type::buffer<unsigned char> streams,
                  loom::type::buffer<const BFloat> weight,
                  loom::type::buffer<const BFloat> bias) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto x1 = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseX1Offset},
      loom::type::indices{frames});
  auto x2 = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseX2Offset},
      loom::type::indices{frames});
  auto x3 = loom::buffer::view<loom::type::dynamic, 512>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseX3Offset},
      loom::type::indices{frames});
  auto out = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseMfaOffset},
      loom::type::indices{frames});
  auto wv = loom::buffer::view<1536, 1536, 1>(weight, {});
  auto bv = loom::buffer::view<1536>(bias, {});
  Index total = frames * Index{1536};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{1536};
    Index co = task - t * Index{1536};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(co, 0, 1535));
    float partial = 0.0f;
    for (Index ci = lane; ci < Index{512}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 511));
      float x = static_cast<float>(loom::view::load(x1, t, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      partial = partial + x * w;
    }
    for (Index ci = lane; ci < Index{512}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 511));
      float x = static_cast<float>(loom::view::load(x2, t, ci));
      float w = static_cast<float>(
          loom::view::load(wv, co, ci + Index{512}, Index{0}));
      partial = partial + x * w;
    }
    for (Index ci = lane; ci < Index{512}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 511));
      float x = static_cast<float>(loom::view::load(x3, t, ci));
      float w = static_cast<float>(
          loom::view::load(wv, co, ci + Index{1024}, Index{0}));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      if (y < 0.0f) y = 0.0f;
      loom::view::store(static_cast<BFloat>(y), out, t, co);
    }
  }
}

// --- Attentive statistics pooling ----------------------------------------

[[loom::kernel(config_tts_base), loom::symbol("tts_base_asp_stats")]]
void tts_base_asp_stats(loom::type::buffer<unsigned char> work,
                        loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto x = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseMfaOffset},
      loom::type::indices{frames});
  auto mean_v = loom::buffer::view<1536>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseMeanOffset}, {});
  auto std_v = loom::buffer::view<1536>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseStdOffset}, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float inv_t = 1.0f / static_cast<float>(loom::index::cast<int>(frames));
  for (Index c = static_cast<Index>(loom::kernel::workgroup::id.x);
       c < Index{1536}; c = c + task_stride) {
    loom::assume(loom::predicate::range(c, 0, 1535));
    float partial = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      partial = partial + static_cast<float>(loom::view::load(x, t, c));
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    float mean = bf16_round(sum * inv_t);
    float partial_sq = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float d = static_cast<float>(loom::view::load(x, t, c)) - mean;
      partial_sq = partial_sq + d * d;
    }
    float sq = loom::kernel::workgroup::reduce::addf(partial_sq);
    float var = sq * inv_t;
    if (var < 1.0e-12f) var = 1.0e-12f;
    float std = bf16_round(loom::scalar::approximate::sqrtf(var));
    if (lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(mean), mean_v, c);
      loom::view::store(static_cast<BFloat>(std), std_v, c);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_asp_tdnn")]]
void tts_base_asp_tdnn(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<unsigned char> streams,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto x = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseMfaOffset},
      loom::type::indices{frames});
  auto mean_v = loom::buffer::view<1536>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseMeanOffset},
      {});
  auto std_v = loom::buffer::view<1536>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseStdOffset},
      {});
  auto out = loom::buffer::view<loom::type::dynamic, 128>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseAspTdnnOffset},
      loom::type::indices{frames});
  auto wv = loom::buffer::view<128, 4608, 1>(weight, {});
  auto bv = loom::buffer::view<128>(bias, {});
  Index total = frames * Index{128};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{128};
    Index co = task - t * Index{128};
    loom::assume(loom::predicate::lt(t, frames));
    loom::assume(loom::predicate::range(co, 0, 127));
    float partial = 0.0f;
    for (Index ci = lane; ci < Index{1536}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 1535));
      float v = static_cast<float>(loom::view::load(x, t, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      partial = partial + v * w;
    }
    for (Index ci = lane; ci < Index{1536}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 1535));
      float v = static_cast<float>(loom::view::load(mean_v, ci));
      float w = static_cast<float>(
          loom::view::load(wv, co, ci + Index{1536}, Index{0}));
      partial = partial + v * w;
    }
    for (Index ci = lane; ci < Index{1536}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 1535));
      float v = static_cast<float>(loom::view::load(std_v, ci));
      float w = static_cast<float>(
          loom::view::load(wv, co, ci + Index{3072}, Index{0}));
      partial = partial + v * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      if (y < 0.0f) y = 0.0f;
      y = bf16_round(loom::scalar::approximate::tanhf(y));
      loom::view::store(static_cast<BFloat>(y), out, t, co);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_asp_softmax")]]
void tts_base_asp_softmax(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto attn = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBaseAspAttnOffset},
      loom::type::indices{frames});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index c = static_cast<Index>(loom::kernel::workgroup::id.x);
       c < Index{1536}; c = c + task_stride) {
    loom::assume(loom::predicate::range(c, 0, 1535));
    float local_max = -1.0e30f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float v = static_cast<float>(loom::view::load(attn, t, c));
      if (v > local_max) local_max = v;
    }
    float mx = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float v = static_cast<float>(loom::view::load(attn, t, c));
      local_sum = local_sum + loom::scalar::approximate::expf(v - mx);
    }
    float sm = loom::kernel::workgroup::reduce::addf(local_sum);
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float v = static_cast<float>(loom::view::load(attn, t, c));
      float p = bf16_round(loom::scalar::approximate::expf(v - mx) / sm);
      loom::view::store(static_cast<BFloat>(p), attn, t, c);
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_asp_pool")]]
void tts_base_asp_pool(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<unsigned char> streams) {
  Index frames = base_frame_count(work);
  Offset row = base_stream_row(work);
  auto x = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBaseMfaOffset},
      loom::type::indices{frames});
  auto attn = loom::buffer::view<loom::type::dynamic, 1536>(
      loom::buffer::cast<const BFloat>(streams),
      row + Offset{kBaseAspAttnOffset}, loom::type::indices{frames});
  auto pooled = loom::buffer::view<3072>(
      loom::buffer::cast<BFloat>(streams), row + Offset{kBasePooledOffset},
      {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index c = static_cast<Index>(loom::kernel::workgroup::id.x);
       c < Index{1536}; c = c + task_stride) {
    loom::assume(loom::predicate::range(c, 0, 1535));
    float partial = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float p = static_cast<float>(loom::view::load(attn, t, c));
      float v = static_cast<float>(loom::view::load(x, t, c));
      partial = partial + p * v;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    float mean = bf16_round(sum);
    float partial_sq = 0.0f;
    for (Index t = lane; t < frames; t = t + lanes) {
      loom::assume(loom::predicate::lt(t, frames));
      float p = static_cast<float>(loom::view::load(attn, t, c));
      float d = static_cast<float>(loom::view::load(x, t, c)) - mean;
      partial_sq = partial_sq + p * d * d;
    }
    float sq = loom::kernel::workgroup::reduce::addf(partial_sq);
    if (sq < 1.0e-12f) sq = 1.0e-12f;
    float std = bf16_round(loom::scalar::approximate::sqrtf(sq));
    if (lane == Index{0}) {
      loom::view::store(static_cast<BFloat>(mean), pooled, c);
      loom::view::store(static_cast<BFloat>(std), pooled, c + Index{1536});
    }
  }
}

[[loom::kernel(config_tts_base), loom::symbol("tts_base_fc")]]
void tts_base_fc(loom::type::buffer<unsigned char> work,
                 loom::type::buffer<unsigned char> streams,
                 loom::type::buffer<const BFloat> weight,
                 loom::type::buffer<const BFloat> bias,
                 loom::type::buffer<unsigned char> conditioning) {
  Offset row = base_stream_row(work);
  auto pooled = loom::buffer::view<3072>(
      loom::buffer::cast<const BFloat>(streams), row + Offset{kBasePooledOffset},
      {});
  auto wv = loom::buffer::view<2048, 3072, 1>(weight, {});
  auto bv = loom::buffer::view<2048>(bias, {});
  int slot_i = work_word(work, kWorkExtra);
  loom::assume(loom::predicate::range(slot_i, 0, 15));
  Index slot = loom::index::cast(slot_i);
  auto out = loom::buffer::view<2048>(
      loom::buffer::cast<BFloat>(conditioning),
      loom::index::scale(slot, Offset{8192}), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index co = static_cast<Index>(loom::kernel::workgroup::id.x);
       co < Index{2048}; co = co + task_stride) {
    loom::assume(loom::predicate::range(co, 0, 2047));
    float partial = 0.0f;
    for (Index ci = lane; ci < Index{3072}; ci = ci + lanes) {
      loom::assume(loom::predicate::range(ci, 0, 3071));
      float x = static_cast<float>(loom::view::load(pooled, ci));
      float w = static_cast<float>(loom::view::load(wv, co, ci, Index{0}));
      partial = partial + x * w;
    }
    float sum = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float y = bf16_round(sum + static_cast<float>(loom::view::load(bv, co)));
      loom::view::store(static_cast<BFloat>(y), out, co);
    }
  }
}
