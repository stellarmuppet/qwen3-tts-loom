// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS-12Hz speech tokenizer decoder (F32 checkpoint precision):
// residual-vector-quantizer decode, sliding-window transformer, causal
// ConvNeXt upsampling, SnakeBeta residual decoder stack, and PCM readout.

#include "model_math.h"

static loom::kernel::configuration config_tts_codec() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::inline]] Index codec_window(loom::type::buffer<unsigned char> work) {
  int w = work_word(work, kWorkDecodeWindow);
  loom::assume(loom::predicate::range(w, 1, kDecodeMaxWindow));
  return loom::index::cast(w);
}

// Compact window used after the pre-transformer: the quantizer, pre-conv and
// pre-transformer still run on the full streaming context window, then the
// upsampled decoder sub-stack runs only on the new frames plus the causal
// receptive-field context (kDecodeCompactContext latent frames).
[[loom::inline]] Index codec_decode_window(
    loom::type::buffer<unsigned char> work) {
  int w = work_word(work, kWorkDecodeWindow);
  int slice = work_word(work, kWorkDecodeSlice);
  loom::assume(loom::predicate::range(w, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice, 0, kDecodeMaxWindow - 1));
  int reduced = w - slice;
  loom::assume(loom::predicate::range(reduced, 1, kDecodeCompactMax));
  return loom::index::cast(reduced);
}

[[loom::inline]] float codec_snake_value(float x, float alpha_raw,
                                         float beta_raw) {
  float a = loom::scalar::approximate::expf(alpha_raw);
  float b = loom::scalar::approximate::expf(beta_raw);
  float s = loom::scalar::approximate::sinf(x * a);
  return x + (s * s) / (b + 1.0e-9f);
}

// --- F32 linear projections (tokens = window_frames * Scale) -------------

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Epilogue, int Scale, bool HasBias>
[[loom::inline]] void f32_linear_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsMax = kColsV - 4;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  auto bv = loom::buffer::view<RowsN>(bias, {});
  Index token_tiles = (tokens + Index{3}) / Index{4};
  Index total = token_tiles * Index{kRowsV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{4};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % Index{kRowsV};
    Index tile = task / Index{kRowsV};
    Index t0 = tile * Index{4};
    bool v0 = t0 < tokens;
    bool v1 = t0 + Index{1} < tokens;
    bool v2 = t0 + Index{2} < tokens;
    bool v3 = t0 + Index{3} < tokens;
    Index last = tokens - Index{1};
    Index i0 = loom::index::min(t0, last);
    Index i1 = loom::index::min(t0 + Index{1}, last);
    Index i2 = loom::index::min(t0 + Index{2}, last);
    Index i3 = loom::index::min(t0 + Index{3}, last);
    loom::assume(loom::predicate::range(row, 0, kRowsV - 1));
    Float4 acc0 = zero;
    Float4 acc1 = zero;
    Float4 acc2 = zero;
    Float4 acc3 = zero;
    for (Index c = lane * Index{4}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsMax));
      Float4 w = loom::vector::load<Float4>(
          wv, loom::type::indices{row, c});
      Float4 x0 = loom::vector::load<Float4>(
          iv, loom::type::indices{i0, c});
      Float4 x1 = loom::vector::load<Float4>(
          iv, loom::type::indices{i1, c});
      Float4 x2 = loom::vector::load<Float4>(
          iv, loom::type::indices{i2, c});
      Float4 x3 = loom::vector::load<Float4>(
          iv, loom::type::indices{i3, c});
      acc0 = loom::vector::fmaf(w, x0, acc0);
      acc1 = loom::vector::fmaf(w, x1, acc1);
      acc2 = loom::vector::fmaf(w, x2, acc2);
      acc3 = loom::vector::fmaf(w, x3, acc3);
    }
    float r0 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc0, 0.0f));
    float r1 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc1, 0.0f));
    float r2 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc2, 0.0f));
    float r3 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc3, 0.0f));
    if (lane == Index{0}) {
      float b = HasBias ? loom::view::load(bv, row) : 0.0f;
      if (v0) {
        float y = r0 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0, row);
      }
      if (v1) {
        float y = r1 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{1}, row);
      }
      if (v2) {
        float y = r2 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{2}, row);
      }
      if (v3) {
        float y = r3 + b;
        if constexpr (Epilogue == 1) {
          constexpr float kInvSqrt2 = 0.70710678118654752440f;
          y = 0.5f * y *
              (1.0f + loom::scalar::approximate::erff(y * kInvSqrt2));
        }
        loom::view::store(y, ov, t0 + Index{3}, row);
      }
    }
  }
}

#define TTS_F32_LINEAR_KERNEL(sym, Rows, Cols, Epi, Scale, HasBias)        \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_linear_body<Rows, Cols, Epi, Scale, HasBias>(                      \
        work, input, weight, bias, output);                                \
  }

// Pre-transformer projection linears (hidden 512, qk dim 1024, ffn 1024).
TTS_F32_LINEAR_KERNEL(tts_codec_in_proj, 512, 1024, 0, 1, true)
TTS_F32_LINEAR_KERNEL(tts_codec_q, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_k, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_v, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_o, 512, 1024, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_gate, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_up, 1024, 512, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_down, 512, 1024, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_out_proj, 1024, 512, 0, 1, true)
// ConvNeXt pointwise projections operate at the 4x (2x2) rate.
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw1, 4096, 1024, 1, 4, true)
TTS_F32_LINEAR_KERNEL(tts_codec_cn_pw2, 1024, 4096, 0, 4, true)
// ConvNeXt kernels at the first 2x upsample rate.
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw1, 4096, 1024, 1, 2, true)
TTS_F32_LINEAR_KERNEL(tts_codec_cn2_pw2, 1024, 4096, 0, 2, true)
// Quantizer residual projections (codebook dim 256 -> codebook dim 512).
TTS_F32_LINEAR_KERNEL(tts_codec_rvq_first_proj, 512, 256, 0, 1, false)
TTS_F32_LINEAR_KERNEL(tts_codec_rvq_rest_proj, 512, 256, 0, 1, false)

// Copy the last (window - slice) rows of the pre-transformer output into a
// compact buffer for the reduced-window decoder sub-stack.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_slice_rows")]]
void tts_codec_slice_rows(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const float> input,
                          loom::type::buffer<float> output) {
  int window_i = work_word(work, kWorkDecodeWindow);
  int slice_i = work_word(work, kWorkDecodeSlice);
  loom::assume(loom::predicate::range(window_i, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice_i, 0, kDecodeMaxWindow - 1));
  loom::assume(loom::predicate::lt(slice_i, window_i));
  Index window = loom::index::cast(window_i);
  Index slice = loom::index::cast(slice_i);
  Index rows = window - slice;
  loom::assume(loom::predicate::range(rows, 1, kDecodeCompactMax));
  constexpr Index kCols = Index{kCodecLatentDim};
  auto iv = loom::buffer::view<loom::type::dynamic, kCodecLatentDim>(
      input, loom::type::indices{window});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecLatentDim>(
      output, loom::type::indices{rows});
  Index total = rows * kCols;
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index row = i / kCols;
    Index col = i - row * kCols;
    loom::assume(loom::predicate::lt(row, rows));
    loom::assume(loom::predicate::range(col, 0, kCodecLatentDim - 1));
    float v = loom::view::load(iv, slice + row, col);
    loom::view::store(v, ov, row, col);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN, int Scale>
[[loom::inline]] void f32_linear_resadd_scale_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> gamma,
    loom::type::buffer<float> output) {
  constexpr long long kRowsV = static_cast<long long>(RowsN);
  constexpr long long kColsV = static_cast<long long>(ColsN);
  constexpr long long kColsMax = kColsV - 4;
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{tokens});
  auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<RowsN>(bias, {});
  auto gv = loom::buffer::view<RowsN>(gamma, {});
  Index token_tiles = (tokens + Index{3}) / Index{4};
  Index total = token_tiles * Index{kRowsV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{4};
  Float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % Index{kRowsV};
    Index tile = task / Index{kRowsV};
    Index t0 = tile * Index{4};
    bool v0 = t0 < tokens;
    bool v1 = t0 + Index{1} < tokens;
    bool v2 = t0 + Index{2} < tokens;
    bool v3 = t0 + Index{3} < tokens;
    Index last = tokens - Index{1};
    Index i0 = loom::index::min(t0, last);
    Index i1 = loom::index::min(t0 + Index{1}, last);
    Index i2 = loom::index::min(t0 + Index{2}, last);
    Index i3 = loom::index::min(t0 + Index{3}, last);
    loom::assume(loom::predicate::range(row, 0, kRowsV - 1));
    Float4 acc0 = zero;
    Float4 acc1 = zero;
    Float4 acc2 = zero;
    Float4 acc3 = zero;
    for (Index c = lane * Index{4}; c < Index{kColsV}; c = c + vec_step) {
      loom::assume(loom::predicate::range(c, 0, kColsMax));
      Float4 w = loom::vector::load<Float4>(
          wv, loom::type::indices{row, c});
      Float4 x0 = loom::vector::load<Float4>(
          iv, loom::type::indices{i0, c});
      Float4 x1 = loom::vector::load<Float4>(
          iv, loom::type::indices{i1, c});
      Float4 x2 = loom::vector::load<Float4>(
          iv, loom::type::indices{i2, c});
      Float4 x3 = loom::vector::load<Float4>(
          iv, loom::type::indices{i3, c});
      acc0 = loom::vector::fmaf(w, x0, acc0);
      acc1 = loom::vector::fmaf(w, x1, acc1);
      acc2 = loom::vector::fmaf(w, x2, acc2);
      acc3 = loom::vector::fmaf(w, x3, acc3);
    }
    float r0 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc0, 0.0f));
    float r1 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc1, 0.0f));
    float r2 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc2, 0.0f));
    float r3 = loom::kernel::workgroup::reduce::addf(
        loom::vector::reduce::addf(acc3, 0.0f));
    if (lane == Index{0}) {
      float b = loom::view::load(bv, row);
      float g = loom::view::load(gv, row);
      if (v0) {
        float y = r0 + b;
        loom::view::store(loom::view::load(rv, t0, row) + y * g, ov, t0, row);
      }
      if (v1) {
        float y = r1 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{1}, row) + y * g,
                          ov, t0 + Index{1}, row);
      }
      if (v2) {
        float y = r2 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{2}, row) + y * g,
                          ov, t0 + Index{2}, row);
      }
      if (v3) {
        float y = r3 + b;
        loom::view::store(loom::view::load(rv, t0 + Index{3}, row) + y * g,
                          ov, t0 + Index{3}, row);
      }
    }
  }
}

#define TTS_LINEAR_ADD_KERNEL(sym, Rows, Cols, Scale)                      \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> gamma,                          \
           loom::type::buffer<float> output) {                             \
    f32_linear_resadd_scale_body<Rows, Cols, Scale>(                       \
        work, input, weight, bias, residual, gamma, output);               \
  }

TTS_LINEAR_ADD_KERNEL(tts_codec_cn_pw2_add, 1024, 4096, 4)
TTS_LINEAR_ADD_KERNEL(tts_codec_cn2_pw2_add, 1024, 4096, 2)

// --- F32 SwiGLU (codec transformer MLP) ---------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_swiglu")]]
void tts_codec_swiglu(loom::type::buffer<unsigned char> work,
                      loom::type::buffer<const float> gate,
                      loom::type::buffer<const float> up,
                      loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  Index total = tokens * Index{kCodecFfn};
  auto gv = loom::buffer::view<loom::type::dynamic>(
      gate, loom::type::indices{total});
  auto uv = loom::buffer::view<loom::type::dynamic>(
      up, loom::type::indices{total});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{total});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    float g = loom::view::load(gv, i);
    float silu = g / (1.0f + loom::scalar::approximate::expf(-g));
    float y = silu * loom::view::load(uv, i);
    loom::view::store(y, ov, i);
  }
}

// --- F32 RMSNorm / LayerNorm / residual-layer-scale ----------------------

template <loom::type::size_type DimN, int Scale>
[[loom::inline]] void f32_rmsnorm_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<float> output) {
  Index tokens = codec_window(work) * Index{Scale};
  constexpr long long kDimV = static_cast<long long>(DimN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<DimN>(weight, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float sq = 0.0f;
    for (Index d = lane; d < Index{kDimV}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimV - 1));
      float x = loom::view::load(iv, token, d);
      sq = sq + x * x;
    }
    float total = loom::kernel::workgroup::reduce::addf(sq);
    float inv = loom::scalar::approximate::rsqrtf(
        total / static_cast<float>(kDimV) + 1.0e-5f);
    for (Index d = lane; d < Index{kDimV}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kDimV - 1));
      float x = loom::view::load(iv, token, d);
      float w = loom::view::load(wv, d);
      loom::view::store(x * inv * w, ov, token, d);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_rmsnorm")]]
void tts_codec_rmsnorm(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<float> output) {
  f32_rmsnorm_body<512, 1>(work, input, weight, output);
}

template <int Scale>
[[loom::inline]] void f32_layernorm_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, 1024>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, 1024>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1024>(weight, {});
  auto bv = loom::buffer::view<1024>(bias, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float sum = 0.0f;
    float sq = 0.0f;
    for (Index d = lane; d < Index{1024}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, 1023));
      float x = loom::view::load(iv, token, d);
      sum = sum + x;
      sq = sq + x * x;
    }
    float total = loom::kernel::workgroup::reduce::addf(sum);
    float total_sq = loom::kernel::workgroup::reduce::addf(sq);
    constexpr float kInv = 1.0f / 1024.0f;
    float mean = total * kInv;
    float var = total_sq * kInv - mean * mean;
    float inv = loom::scalar::approximate::rsqrtf(var + 1.0e-6f);
    for (Index d = lane; d < Index{1024}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, 1023));
      float x = loom::view::load(iv, token, d);
      float w = loom::view::load(wv, d);
      float b = loom::view::load(bv, d);
      loom::view::store((x - mean) * inv * w + b, ov, token, d);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_layernorm")]]
void tts_codec_layernorm(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const float> input,
                         loom::type::buffer<const float> weight,
                         loom::type::buffer<const float> bias,
                         loom::type::buffer<float> output) {
  f32_layernorm_body<4>(work, input, weight, bias, output);
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_cn2_layernorm")]]
void tts_codec_cn2_layernorm(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const float> input,
                             loom::type::buffer<const float> weight,
                             loom::type::buffer<const float> bias,
                             loom::type::buffer<float> output) {
  f32_layernorm_body<2>(work, input, weight, bias, output);
}

[[loom::inline]] void f32_residual_scale_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<const float> scale,
    loom::type::buffer<float> output, int scale_factor) {
  Index tokens = codec_window(work) * loom::index::cast(scale_factor);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, 512>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, 512>(
      branch, loom::type::indices{tokens});
  auto sv = loom::buffer::view<512>(scale, {});
  auto ov = loom::buffer::view<loom::type::dynamic, 512>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{512};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{512};
    Index d = i - token * Index{512};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(d, 0, 511));
    float y = loom::view::load(rv, token, d) +
              loom::view::load(bv, token, d) * loom::view::load(sv, d);
    loom::view::store(y, ov, token, d);
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_residual_scale")]]
void tts_codec_residual_scale(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> residual,
                              loom::type::buffer<const float> branch,
                              loom::type::buffer<const float> scale,
                              loom::type::buffer<float> output) {
  f32_residual_scale_body(work, residual, branch, scale, output, 1);
}

template <int Scale>
[[loom::inline]] void f32_convnext_scale_add_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<const float> gamma,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, 1024>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, 1024>(
      branch, loom::type::indices{tokens});
  auto gv = loom::buffer::view<1024>(gamma, {});
  auto ov = loom::buffer::view<loom::type::dynamic, 1024>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{1024};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{1024};
    Index d = i - token * Index{1024};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(d, 0, 1023));
    float y = loom::view::load(rv, token, d) +
              loom::view::load(bv, token, d) * loom::view::load(gv, d);
    loom::view::store(y, ov, token, d);
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_convnext_add")]]
void tts_codec_convnext_add(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const float> residual,
                            loom::type::buffer<const float> branch,
                            loom::type::buffer<const float> gamma,
                            loom::type::buffer<float> output) {
  f32_convnext_scale_add_body<4>(work, residual, branch, gamma, output);
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_cn2_add")]]
void tts_codec_cn2_add(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> residual,
                       loom::type::buffer<const float> branch,
                       loom::type::buffer<const float> gamma,
                       loom::type::buffer<float> output) {
  f32_convnext_scale_add_body<2>(work, residual, branch, gamma, output);
}

// --- F32 causal 1D convolutions (channels-last [T, C]) -------------------

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          bool HasBias, int Scale, bool PostSnake>
[[loom::inline]] void f32_conv_tiled_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kOffMax = (kKV - 1) * kDV;
  constexpr long long kMT = 32;       // output time tokens per tile (4/lane)
  constexpr long long kNT = 4;        // output channels per tile
  constexpr long long kCinTile = 16;  // input channels staged per chunk
  constexpr long long kXStride = kCinTile + 1;
  constexpr long long kXSize = (kMT + kOffMax) * kXStride;
  constexpr long long kWStride = kCinTile * kKV + 1;
  constexpr long long kWSize = kNT * kWStride;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wvg = loom::buffer::view<CoutN, CinN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});
  auto* x_storage = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      Index{kXSize});
  auto x_lds = loom::buffer::view<kXSize>(x_storage, {});
  auto* w_storage = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      Index{kWSize});
  auto w_lds = loom::buffer::view<kWSize>(w_storage, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index n_tiles = (tokens + Index{kMT - 1}) / Index{kMT};
  Index c_tiles = (Index{kCoutV} + Index{kNT - 1}) / Index{kNT};
  Index total_tiles = n_tiles * c_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_t = lane / Index{kNT};
  Index local_co = lane % Index{kNT};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total_tiles; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total_tiles));
    Index c_tile = task % c_tiles;
    Index t_tile = task / c_tiles;
    Index base_t = t_tile * Index{kMT};
    Index base_co = c_tile * Index{kNT};
    Index co = base_co + local_co;
    bool valid_co = co < Index{kCoutV};
    float acc0 = 0.0f;
    if (valid_co && HasBias) {
      acc0 = loom::view::load(bv, co);
    }
    float acc1 = acc0;
    float acc2 = acc0;
    float acc3 = acc0;
    for (Index ci0 = Index{0}; ci0 < Index{kCinV};
         ci0 = ci0 + Index{kCinTile}) {
      for (Index idx = lane; idx < Index{kNT * kCinTile * kKV};
           idx = idx + lanes) {
        loom::assume(loom::predicate::lt(idx, kNT * kCinTile * kKV));
        Index co_l = idx / Index{kCinTile * kKV};
        Index rem = idx - co_l * Index{kCinTile * kKV};
        Index ci_l = rem / Index{kKV};
        Index kk = rem - ci_l * Index{kKV};
        Index cg = base_co + co_l;
        Index cgin = ci0 + ci_l;
        float wv = 0.0f;
        if (cg < Index{kCoutV} && cgin < Index{kCinV}) {
          wv = loom::view::load(wvg, cg, cgin, kk);
        }
        loom::view::store(
            wv, w_lds,
            co_l * Index{kWStride} + ci_l * Index{kKV} + kk);
      }
      for (Index idx = lane; idx < Index{(kMT + kOffMax) * kCinTile};
           idx = idx + lanes) {
        loom::assume(loom::predicate::lt(
            idx, (kMT + kOffMax) * kCinTile));
        Index r = idx / Index{kCinTile};
        Index ci_l = idx - r * Index{kCinTile};
        Index cgin = ci0 + ci_l;
        float xv = 0.0f;
        Index shifted = base_t + r;
        if (shifted >= Index{kOffMax} && cgin < Index{kCinV}) {
          Index src_t = shifted - Index{kOffMax};
          if (src_t < tokens) {
            xv = loom::view::load(iv, src_t, cgin);
          }
        }
        loom::view::store(xv, x_lds,
                          r * Index{kXStride} + ci_l);
      }
      loom::kernel::workgroup::barrier();
      if (valid_co) {
        if (base_t >= Index{kOffMax}) {
          for (Index ci_l = Index{0}; ci_l < Index{kCinTile};
               ci_l = ci_l + Index{1}) {
            for (Index kk = Index{0}; kk < Index{kKV};
                 kk = kk + Index{1}) {
              Index off = (Index{kKV - 1} - kk) * Index{kDV};
              Index row0 = lane_t + Index{kOffMax} - off;
              float w = loom::view::load(
                  w_lds,
                  local_co * Index{kWStride} + ci_l * Index{kKV} + kk);
              float x0 = loom::view::load(
                  x_lds, row0 * Index{kXStride} + ci_l);
              acc0 = acc0 + x0 * w;
              float x1 = loom::view::load(
                  x_lds, (row0 + Index{8}) * Index{kXStride} + ci_l);
              acc1 = acc1 + x1 * w;
              float x2 = loom::view::load(
                  x_lds, (row0 + Index{16}) * Index{kXStride} + ci_l);
              acc2 = acc2 + x2 * w;
              float x3 = loom::view::load(
                  x_lds, (row0 + Index{24}) * Index{kXStride} + ci_l);
              acc3 = acc3 + x3 * w;
            }
          }
        } else {
          Index t0 = base_t + lane_t;
          Index t1 = t0 + Index{8};
          Index t2 = t0 + Index{16};
          Index t3 = t0 + Index{24};
          for (Index ci_l = Index{0}; ci_l < Index{kCinTile};
               ci_l = ci_l + Index{1}) {
            for (Index kk = Index{0}; kk < Index{kKV};
                 kk = kk + Index{1}) {
              Index off = (Index{kKV - 1} - kk) * Index{kDV};
              Index row0 = lane_t + Index{kOffMax} - off;
              float w = loom::view::load(
                  w_lds,
                  local_co * Index{kWStride} + ci_l * Index{kKV} + kk);
              if (t0 >= off) {
                float x0 = loom::view::load(
                    x_lds, row0 * Index{kXStride} + ci_l);
                acc0 = acc0 + x0 * w;
              }
              if (t1 >= off) {
                float x1 = loom::view::load(
                    x_lds, (row0 + Index{8}) * Index{kXStride} + ci_l);
                acc1 = acc1 + x1 * w;
              }
              if (t2 >= off) {
                float x2 = loom::view::load(
                    x_lds, (row0 + Index{16}) * Index{kXStride} + ci_l);
                acc2 = acc2 + x2 * w;
              }
              if (t3 >= off) {
                float x3 = loom::view::load(
                    x_lds, (row0 + Index{24}) * Index{kXStride} + ci_l);
                acc3 = acc3 + x3 * w;
              }
            }
          }
        }
      }
      loom::kernel::workgroup::barrier();
    }
    if (valid_co) {
      float a = 0.0f;
      float b = 0.0f;
      if constexpr (PostSnake) {
        a = loom::view::load(av, co);
        b = loom::view::load(betav, co);
      }
      Index t0 = base_t + lane_t;
      if (t0 < tokens) {
        float y = acc0;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t0, co);
      }
      Index t1 = t0 + Index{8};
      if (t1 < tokens) {
        float y = acc1;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t1, co);
      }
      Index t2 = t0 + Index{16};
      if (t2 < tokens) {
        float y = acc2;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t2, co);
      }
      Index t3 = t0 + Index{24};
      if (t3 < tokens) {
        float y = acc3;
        if constexpr (PostSnake) y = codec_snake_value(y, a, b);
        loom::view::store(y, ov, t3, co);
      }
    }
  }
}

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          loom::type::size_type GroupsN, bool HasBias, int Scale>
[[loom::inline]] void f32_conv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kGV = static_cast<long long>(GroupsN);
  constexpr long long kCinLocal = kCinV / kGV;
  constexpr long long kPad = (kKV - 1) * kDV;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, kCinLocal, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (GroupsN == 1 && lanes == Index{32}) {
    f32_conv_tiled_body<CinN, CoutN, KernelN, DilationN, HasBias, Scale,
                        false>(work, input, weight, bias, bias, bias, output);
  } else {
    Index blocks = (tokens + lanes - Index{1}) / lanes;
    Index total = blocks * Index{kCoutV};
    Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total));
      Index co = task % Index{kCoutV};
      Index block = task / Index{kCoutV};
      loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
      loom::assume(loom::predicate::lt(block, blocks));
      Index t = block * lanes + lane;
      if (t < tokens) {
        loom::assume(loom::predicate::lt(t, tokens));
        Index group = co / Index{kCoutV / kGV};
        float acc = HasBias ? loom::view::load(bv, co) : 0.0f;
        for (Index cl = Index{0}; cl < Index{kCinLocal}; cl = cl + Index{1}) {
          Index ci = group * Index{kCinLocal} + cl;
          loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
          for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
            Index off = (Index{kKV} - Index{1} - kk) * Index{kDV};
            Index src_t = t - off;
            if (t >= off && src_t < tokens) {
              loom::assume(loom::predicate::range(
                  src_t, 0, kDecodeMaxWindow * 1920 - 1));
              float x = loom::view::load(iv, src_t, ci);
              float w = loom::view::load(wv, co, cl, kk);
              acc = acc + x * w;
            }
          }
        }
        loom::view::store(acc, ov, t, co);
      }
    }
  }
}

#define TTS_CONV_KERNEL(sym, Cin, Cout, K, Dil, Groups, HasBias, Scale)    \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_conv_body<Cin, Cout, K, Dil, Groups, HasBias, Scale>(              \
        work, input, weight, bias, output);                                \
  }

// Pre-conv 512 -> 1024, k3 (scale 1).
TTS_CONV_KERNEL(tts_codec_pre_conv, 512, 1024, 3, 1, 1, true, 1)
// decoder.0: 1024 -> 1536, k7 (scale 4).
TTS_CONV_KERNEL(tts_codec_dec0, 1024, 1536, 7, 1, 1, true, 4)
// ConvNeXt depthwise k7 at scale 2 and 4.
TTS_CONV_KERNEL(tts_codec_cn2_dw, 1024, 1024, 7, 1, 1024, true, 2)
TTS_CONV_KERNEL(tts_codec_cn_dw, 1024, 1024, 7, 1, 1024, true, 4)
// Decoder residual units: conv1 k7 dilated and conv2 k1.
TTS_CONV_KERNEL(tts_codec_b1_r_d1_c1, 768, 768, 7, 1, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b1_r_d3_c1, 768, 768, 7, 3, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b1_r_d9_c1, 768, 768, 7, 9, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b2_r_d1_c1, 384, 384, 7, 1, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b2_r_d3_c1, 384, 384, 7, 3, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b2_r_d9_c1, 384, 384, 7, 9, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b3_r_d1_c1, 192, 192, 7, 1, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b3_r_d3_c1, 192, 192, 7, 3, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b3_r_d9_c1, 192, 192, 7, 9, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b4_r_d1_c1, 96, 96, 7, 1, 1, true, 1920)
TTS_CONV_KERNEL(tts_codec_b4_r_d3_c1, 96, 96, 7, 3, 1, true, 1920)
TTS_CONV_KERNEL(tts_codec_b4_r_d9_c1, 96, 96, 7, 9, 1, true, 1920)
// Pointwise conv2 kernels for the residual units.
TTS_CONV_KERNEL(tts_codec_b1_r_c2, 768, 768, 1, 1, 1, true, 32)
TTS_CONV_KERNEL(tts_codec_b2_r_c2, 384, 384, 1, 1, 1, true, 160)
TTS_CONV_KERNEL(tts_codec_b3_r_c2, 192, 192, 1, 1, 1, true, 640)
TTS_CONV_KERNEL(tts_codec_b4_r_c2, 96, 96, 1, 1, 1, true, 1920)

// --- Fused conv epilogues (SnakeBeta / residual add) ---------------------

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type DilationN,
          loom::type::size_type GroupsN, bool HasBias, int Scale>
[[loom::inline]] void f32_conv_snake_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kDV = static_cast<long long>(DilationN);
  constexpr long long kGV = static_cast<long long>(GroupsN);
  constexpr long long kCinLocal = kCinV / kGV;
  Index tokens = (Scale == 1 ? codec_window(work)
                             : codec_decode_window(work)) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<CoutN, kCinLocal, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  auto av = loom::buffer::view<CoutN>(alpha, {});
  auto betav = loom::buffer::view<CoutN>(beta, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (GroupsN == 1 && lanes == Index{32}) {
    f32_conv_tiled_body<CinN, CoutN, KernelN, DilationN, HasBias, Scale,
                        true>(work, input, weight, bias, alpha, beta, output);
  } else {
    Index blocks = (tokens + lanes - Index{1}) / lanes;
    Index total = blocks * Index{kCoutV};
    Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total));
      Index co = task % Index{kCoutV};
      Index block = task / Index{kCoutV};
      loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
      loom::assume(loom::predicate::lt(block, blocks));
      Index t = block * lanes + lane;
      if (t < tokens) {
        loom::assume(loom::predicate::lt(t, tokens));
        Index group = co / Index{kCoutV / kGV};
        float acc = HasBias ? loom::view::load(bv, co) : 0.0f;
        for (Index cl = Index{0}; cl < Index{kCinLocal}; cl = cl + Index{1}) {
          Index ci = group * Index{kCinLocal} + cl;
          loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
          for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
            Index off = (Index{kKV} - Index{1} - kk) * Index{kDV};
            Index src_t = t - off;
            if (t >= off && src_t < tokens) {
              loom::assume(loom::predicate::range(
                  src_t, 0, kDecodeMaxWindow * 1920 - 1));
              float x = loom::view::load(iv, src_t, ci);
              float w = loom::view::load(wv, co, cl, kk);
              acc = acc + x * w;
            }
          }
        }
        float y = codec_snake_value(
            acc, loom::view::load(av, co), loom::view::load(betav, co));
        loom::view::store(y, ov, t, co);
      }
    }
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          int Scale, bool PostSnake>
[[loom::inline]] void f32_conv1_resadd_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> alpha,
    loom::type::buffer<const float> beta,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, RowsN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, ColsN>(
      output, loom::type::indices{tokens});
  auto rv = loom::buffer::view<loom::type::dynamic, ColsN>(
      residual, loom::type::indices{tokens});
  auto wv = loom::buffer::view<ColsN, RowsN, 1>(weight, {});
  auto bv = loom::buffer::view<ColsN>(bias, {});
  auto av = loom::buffer::view<ColsN>(alpha, {});
  auto betav = loom::buffer::view<ColsN>(beta, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  if (lanes == Index{32}) {
    constexpr long long kMT = 32;
    constexpr long long kNT = 4;
    constexpr long long kCinTile = 16;
    constexpr long long kXStride = kCinTile + 1;
    constexpr long long kXSize = kMT * kXStride;
    constexpr long long kWStride = kCinTile + 1;
    constexpr long long kWSize = kNT * kWStride;
    auto* x_storage = loom::buffer::alloca<float,
                                            loom::memory_space::workgroup, 16>(
        Index{kXSize});
    auto x_lds = loom::buffer::view<kXSize>(x_storage, {});
    auto* w_storage = loom::buffer::alloca<float,
                                            loom::memory_space::workgroup, 16>(
        Index{kWSize});
    auto w_lds = loom::buffer::view<kWSize>(w_storage, {});
    Index n_tiles = (tokens + Index{kMT - 1}) / Index{kMT};
    Index c_tiles = (Index{ColsN} + Index{kNT - 1}) / Index{kNT};
    Index total_tiles = n_tiles * c_tiles;
    Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
    Index lane_t = lane / Index{kNT};
    Index local_co = lane % Index{kNT};
    for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
         task < total_tiles; task = task + task_stride) {
      loom::assume(loom::predicate::lt(task, total_tiles));
      Index c_tile = task % c_tiles;
      Index t_tile = task / c_tiles;
      Index base_t = t_tile * Index{kMT};
      Index base_co = c_tile * Index{kNT};
      Index co = base_co + local_co;
      bool valid_co = co < Index{ColsN};
      float acc0 = 0.0f;
      if (valid_co) {
        acc0 = loom::view::load(bv, co);
      }
      float acc1 = acc0;
      float acc2 = acc0;
      float acc3 = acc0;
      for (Index ci0 = Index{0}; ci0 < Index{RowsN};
           ci0 = ci0 + Index{kCinTile}) {
        for (Index idx = lane; idx < Index{kNT * kCinTile};
             idx = idx + lanes) {
          loom::assume(loom::predicate::lt(idx, kNT * kCinTile));
          Index co_l = idx / Index{kCinTile};
          Index ci_l = idx - co_l * Index{kCinTile};
          Index cg = base_co + co_l;
          Index cgin = ci0 + ci_l;
          float w = 0.0f;
          if (cg < Index{ColsN} && cgin < Index{RowsN}) {
            w = loom::view::load(wv, cg, cgin, Index{0});
          }
          loom::view::store(w, w_lds,
                            co_l * Index{kWStride} + ci_l);
        }
        for (Index idx = lane; idx < Index{kMT * kCinTile};
             idx = idx + lanes) {
          loom::assume(loom::predicate::lt(idx, kMT * kCinTile));
          Index r = idx / Index{kCinTile};
          Index ci_l = idx - r * Index{kCinTile};
          Index tg = base_t + r;
          Index cgin = ci0 + ci_l;
          float x = 0.0f;
          if (tg < tokens && cgin < Index{RowsN}) {
            x = loom::view::load(iv, tg, cgin);
          }
          loom::view::store(x, x_lds, r * Index{kXStride} + ci_l);
        }
        loom::kernel::workgroup::barrier();
        if (valid_co) {
          for (Index ci_l = Index{0}; ci_l < Index{kCinTile};
               ci_l = ci_l + Index{1}) {
            float w = loom::view::load(
                w_lds, local_co * Index{kWStride} + ci_l);
            float x0 = loom::view::load(
                x_lds, lane_t * Index{kXStride} + ci_l);
            acc0 = acc0 + x0 * w;
            float x1 = loom::view::load(
                x_lds, (lane_t + Index{8}) * Index{kXStride} + ci_l);
            acc1 = acc1 + x1 * w;
            float x2 = loom::view::load(
                x_lds, (lane_t + Index{16}) * Index{kXStride} + ci_l);
            acc2 = acc2 + x2 * w;
            float x3 = loom::view::load(
                x_lds, (lane_t + Index{24}) * Index{kXStride} + ci_l);
            acc3 = acc3 + x3 * w;
          }
        }
        loom::kernel::workgroup::barrier();
      }
      if (valid_co) {
        float a = 0.0f;
        float b = 0.0f;
        if constexpr (PostSnake) {
          a = loom::view::load(av, co);
          b = loom::view::load(betav, co);
        }
        Index t0 = base_t + lane_t;
        if (t0 < tokens) {
          float y = loom::view::load(rv, t0, co) + acc0;
          if constexpr (PostSnake) y = codec_snake_value(y, a, b);
          loom::view::store(y, ov, t0, co);
        }
        Index t1 = t0 + Index{8};
        if (t1 < tokens) {
          float y = loom::view::load(rv, t1, co) + acc1;
          if constexpr (PostSnake) y = codec_snake_value(y, a, b);
          loom::view::store(y, ov, t1, co);
        }
        Index t2 = t0 + Index{16};
        if (t2 < tokens) {
          float y = loom::view::load(rv, t2, co) + acc2;
          if constexpr (PostSnake) y = codec_snake_value(y, a, b);
          loom::view::store(y, ov, t2, co);
        }
        Index t3 = t0 + Index{24};
        if (t3 < tokens) {
          float y = loom::view::load(rv, t3, co) + acc3;
          if constexpr (PostSnake) y = codec_snake_value(y, a, b);
          loom::view::store(y, ov, t3, co);
        }
      }
    }
  } else {
    Index total = tokens * Index{ColsN};
    Index i = grid_index();
    Index stride = grid_stride();
    for (; i < total; i = i + stride) {
      loom::assume(loom::predicate::lt(i, total));
      Index co = i % Index{ColsN};
      Index t = i / Index{ColsN};
      loom::assume(loom::predicate::range(co, 0, ColsN - 1));
      loom::assume(loom::predicate::lt(t, tokens));
      float acc = loom::view::load(bv, co);
      for (Index ci = Index{0}; ci < Index{RowsN}; ci = ci + Index{1}) {
        loom::assume(loom::predicate::range(ci, 0, RowsN - 1));
        acc = acc + loom::view::load(iv, t, ci) *
                        loom::view::load(wv, co, ci, Index{0});
      }
      float y = loom::view::load(rv, t, co) + acc;
      if constexpr (PostSnake) {
        y = codec_snake_value(y, loom::view::load(av, co),
                              loom::view::load(betav, co));
      }
      loom::view::store(y, ov, t, co);
    }
  }
}

#define TTS_CONV_SNAKE_KERNEL(sym, Cin, Cout, K, Dil, Groups, Scale)       \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> alpha,                          \
           loom::type::buffer<const float> beta,                           \
           loom::type::buffer<float> output) {                             \
    f32_conv_snake_body<Cin, Cout, K, Dil, Groups, true, Scale>(           \
        work, input, weight, bias, alpha, beta, output);                   \
  }

#define TTS_CONV1_RESADD_KERNEL(sym, C, Scale)                             \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<float> output) {                             \
    f32_conv1_resadd_body<C, C, Scale, false>(                             \
        work, input, weight, bias, residual, bias, bias, output);          \
  }

#define TTS_CONV1_RESADD_SNAKE_KERNEL(sym, C, Scale)                       \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> alpha,                          \
           loom::type::buffer<const float> beta,                           \
           loom::type::buffer<float> output) {                             \
    f32_conv1_resadd_body<C, C, Scale, true>(                              \
        work, input, weight, bias, residual, alpha, beta, output);         \
  }

// Fused dec0 + SnakeBeta(1536), conv7 + SnakeBeta(d1/d3/d9), and conv1 +
// residual add (+ optional next-block SnakeBeta for the final unit).
TTS_CONV_SNAKE_KERNEL(tts_codec_dec0_snake, 1024, 1536, 7, 1, 1, 4)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d1_c1_snake, 768, 768, 7, 1, 1, 32)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d3_c1_snake, 768, 768, 7, 3, 1, 32)
TTS_CONV_SNAKE_KERNEL(tts_codec_b1_r_d9_c1_snake, 768, 768, 7, 9, 1, 32)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d1_c1_snake, 384, 384, 7, 1, 1, 160)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d3_c1_snake, 384, 384, 7, 3, 1, 160)
TTS_CONV_SNAKE_KERNEL(tts_codec_b2_r_d9_c1_snake, 384, 384, 7, 9, 1, 160)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d1_c1_snake, 192, 192, 7, 1, 1, 640)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d3_c1_snake, 192, 192, 7, 3, 1, 640)
TTS_CONV_SNAKE_KERNEL(tts_codec_b3_r_d9_c1_snake, 192, 192, 7, 9, 1, 640)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d1_c1_snake, 96, 96, 7, 1, 1, 1920)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d3_c1_snake, 96, 96, 7, 3, 1, 1920)
TTS_CONV_SNAKE_KERNEL(tts_codec_b4_r_d9_c1_snake, 96, 96, 7, 9, 1, 1920)
TTS_CONV1_RESADD_KERNEL(tts_codec_b1_r_c2_add, 768, 32)
TTS_CONV1_RESADD_KERNEL(tts_codec_b2_r_c2_add, 384, 160)
TTS_CONV1_RESADD_KERNEL(tts_codec_b3_r_c2_add, 192, 640)
TTS_CONV1_RESADD_KERNEL(tts_codec_b4_r_c2_add, 96, 1920)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b1_r_c2_add_snake, 768, 32)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b2_r_c2_add_snake, 384, 160)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b3_r_c2_add_snake, 192, 640)
TTS_CONV1_RESADD_SNAKE_KERNEL(tts_codec_b4_r_c2_add_snake, 96, 1920)

// --- F32 causal transposed convolutions --------------------------------

template <loom::type::size_type CinN, loom::type::size_type CoutN,
          loom::type::size_type KernelN, loom::type::size_type StrideN,
          int Scale>
[[loom::inline]] void f32_transconv_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<const float> bias,
    loom::type::buffer<float> output) {
  constexpr long long kCinV = static_cast<long long>(CinN);
  constexpr long long kCoutV = static_cast<long long>(CoutN);
  constexpr long long kKV = static_cast<long long>(KernelN);
  constexpr long long kSV = static_cast<long long>(StrideN);
  Index in_tokens = codec_decode_window(work) * Index{Scale};
  Index out_tokens = in_tokens * Index{kSV};
  loom::assume(loom::predicate::range(in_tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, CinN>(
      input, loom::type::indices{in_tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, CoutN>(
      output, loom::type::indices{out_tokens});
  auto wv = loom::buffer::view<CinN, CoutN, KernelN>(weight, {});
  auto bv = loom::buffer::view<CoutN>(bias, {});
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index blocks = (out_tokens + lanes - Index{1}) / lanes;
  Index total = blocks * Index{kCoutV};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index co = task % Index{kCoutV};
    Index block = task / Index{kCoutV};
    loom::assume(loom::predicate::range(co, 0, kCoutV - 1));
    loom::assume(loom::predicate::lt(block, blocks));
    Index o = block * lanes + lane;
    if (o < out_tokens) {
      loom::assume(loom::predicate::lt(o, out_tokens));
      float acc = loom::view::load(bv, co);
      for (Index kk = Index{0}; kk < Index{kKV}; kk = kk + Index{1}) {
        if (o >= kk) {
          Index diff = o - kk;
          Index rem = diff % Index{kSV};
          if (rem == Index{0}) {
            Index src = diff / Index{kSV};
            if (src < in_tokens) {
              loom::assume(loom::predicate::lt(src, in_tokens));
              for (Index ci = Index{0}; ci < Index{kCinV}; ci = ci + Index{1}) {
                loom::assume(loom::predicate::range(ci, 0, kCinV - 1));
                acc = acc + loom::view::load(iv, src, ci) *
                            loom::view::load(wv, ci, co, kk);
              }
            }
          }
        }
      }
      loom::view::store(acc, ov, o, co);
    }
  }
}

#define TTS_TRANSCONV_KERNEL(sym, Cin, Cout, K, Stride, Scale)             \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> weight,                         \
           loom::type::buffer<const float> bias,                           \
           loom::type::buffer<float> output) {                             \
    f32_transconv_body<Cin, Cout, K, Stride, Scale>(work, input, weight,   \
                                                    bias, output);         \
  }

// Latent upsampling ratio 2 (split into two ratio-2 stages at scale 1/2).
TTS_TRANSCONV_KERNEL(tts_codec_up0, 1024, 1024, 2, 2, 1)
TTS_TRANSCONV_KERNEL(tts_codec_up1, 1024, 1024, 2, 2, 2)
// Decoder blocks.
TTS_TRANSCONV_KERNEL(tts_codec_b1_tc, 1536, 768, 16, 8, 4)
TTS_TRANSCONV_KERNEL(tts_codec_b2_tc, 768, 384, 10, 5, 32)
TTS_TRANSCONV_KERNEL(tts_codec_b3_tc, 384, 192, 8, 4, 160)
TTS_TRANSCONV_KERNEL(tts_codec_b4_tc, 192, 96, 6, 3, 640)

// --- SnakeBeta activation ------------------------------------------------

template <loom::type::size_type ChannelN, int Scale>
[[loom::inline]] void snake_body(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<const float> input,
                                 loom::type::buffer<const float> alpha,
                                 loom::type::buffer<const float> beta,
                                 loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  constexpr long long kC = static_cast<long long>(ChannelN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto iv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, ChannelN>(
      output, loom::type::indices{tokens});
  auto av = loom::buffer::view<ChannelN>(alpha, {});
  auto bv = loom::buffer::view<ChannelN>(beta, {});
  Index total = tokens * Index{kC};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{kC};
    Index c = i - token * Index{kC};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(c, 0, kC - 1));
    float x = loom::view::load(iv, token, c);
    float a = loom::scalar::approximate::expf(loom::view::load(av, c));
    float b = loom::scalar::approximate::expf(loom::view::load(bv, c));
    float s = loom::scalar::approximate::sinf(x * a);
    float y = x + (s * s) / (b + 1.0e-9f);
    loom::view::store(y, ov, token, c);
  }
}

#define TTS_SNAKE_KERNEL(sym, C, Scale)                                    \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> input,                          \
           loom::type::buffer<const float> alpha,                          \
           loom::type::buffer<const float> beta,                           \
           loom::type::buffer<float> output) {                             \
    snake_body<C, Scale>(work, input, alpha, beta, output);                \
  }

TTS_SNAKE_KERNEL(tts_codec_snake_1536, 1536, 4)
TTS_SNAKE_KERNEL(tts_codec_snake_768, 768, 32)
TTS_SNAKE_KERNEL(tts_codec_snake_384, 384, 160)
TTS_SNAKE_KERNEL(tts_codec_snake_192, 192, 640)
TTS_SNAKE_KERNEL(tts_codec_snake_96, 96, 1920)

// Residual unit add: output = residual + conv2_out.
template <loom::type::size_type ChannelN, int Scale>
[[loom::inline]] void residual_add_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const float> residual,
    loom::type::buffer<const float> branch,
    loom::type::buffer<float> output) {
  Index tokens = codec_decode_window(work) * Index{Scale};
  constexpr long long kC = static_cast<long long>(ChannelN);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow * 1920));
  auto rv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      residual, loom::type::indices{tokens});
  auto bv = loom::buffer::view<loom::type::dynamic, ChannelN>(
      branch, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, ChannelN>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kC};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{kC};
    Index c = i - token * Index{kC};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(c, 0, kC - 1));
    float y = loom::view::load(rv, token, c) + loom::view::load(bv, token, c);
    loom::view::store(y, ov, token, c);
  }
}

#define TTS_RESADD_KERNEL(sym, C, Scale)                                   \
  [[loom::kernel(config_tts_codec), loom::symbol(#sym)]]                   \
  void sym(loom::type::buffer<unsigned char> work,                         \
           loom::type::buffer<const float> residual,                       \
           loom::type::buffer<const float> branch,                         \
           loom::type::buffer<float> output) {                             \
    residual_add_body<C, Scale>(work, residual, branch, output);           \
  }

TTS_RESADD_KERNEL(tts_codec_b1_resadd, 768, 32)
TTS_RESADD_KERNEL(tts_codec_b2_resadd, 384, 160)
TTS_RESADD_KERNEL(tts_codec_b3_resadd, 192, 640)
TTS_RESADD_KERNEL(tts_codec_b4_resadd, 96, 1920)

// --- Quantizer codebook decode ------------------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_codebook_acc")]]
void tts_codec_codebook_acc(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<unsigned char> streams,
                            loom::type::buffer<const float> embedding_sum,
                            loom::type::buffer<const float> cluster_usage,
                            loom::type::buffer<float> output,
                            int codebook_index, int set_mode) {
  Index row = work_row(work);
  int ctx_start_i = work_word(work, kWorkDecodeCtxStart);
  int window_i = work_word(work, kWorkDecodeWindow);
  Index ctx_start = loom::index::cast(ctx_start_i);
  Index window = loom::index::cast(window_i);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  Offset stream_row = loom::index::scale(row, Offset{kStreamBytes});
  auto codes = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(streams),
      stream_row + Offset{kStreamCodesOffset},
      loom::type::indices{Index{kMaxFrames * kCodebooks}});
  auto ev = loom::buffer::view<kCodecVocab, kCodecCodebookEntryDim>(
      embedding_sum, {});
  auto uv = loom::buffer::view<kCodecVocab>(cluster_usage, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      output, loom::type::indices{window});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index t = static_cast<Index>(loom::kernel::workgroup::id.x);
       t < window; t = t + task_stride) {
    loom::assume(loom::predicate::lt(t, window));
    Index frame = ctx_start + t;
    loom::assume(loom::predicate::lt(frame, Index{kMaxFrames}));
    loom::assume(loom::predicate::lt(t, window));
    Index code_pos = frame * Index{kCodebooks} + loom::index::cast(codebook_index);
    loom::assume(loom::predicate::range(code_pos, 0,
                                        kMaxFrames * kCodebooks - 1));
    int code = loom::view::load(codes, code_pos);
    loom::assume(loom::predicate::range(code, 0, kCodecVocab - 1));
    Index code_i = loom::index::cast(code);
    loom::assume(loom::predicate::range(code_i, 0, kCodecVocab - 1));
    float usage = loom::view::load(uv, code_i);
    float denom = usage < 1.0e-5f ? 1.0e-5f : usage;
    for (Index d = lane; d < Index{kCodecCodebookEntryDim};
         d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecCodebookEntryDim - 1));
      float value = loom::view::load(ev, code_i, d) / denom;
      if (set_mode == 0) {
        loom::view::store(value, ov, t, d);
      } else {
        float prior = loom::view::load(ov, t, d);
        loom::view::store(prior + value, ov, t, d);
      }
    }
  }
}

// Zero a [window, 256] buffer.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_zero256")]]
void tts_codec_zero256(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<float> buffer) {
  Index window = codec_window(work);
  Index total = window * Index{kCodecCodebookEntryDim};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    auto view = loom::buffer::view<loom::type::dynamic>(
        buffer, loom::type::indices{total});
    loom::view::store(0.0f, view, i);
  }
}

// First/rest output projections summed into the decoder latent stream.
[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_quantizer_out")]]
void tts_codec_quantizer_out(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const float> first_acc,
                             loom::type::buffer<const float> rest_acc,
                             loom::type::buffer<const float> w_first,
                             loom::type::buffer<const float> w_rest,
                             loom::type::buffer<float> output) {
  Index window = codec_window(work);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  auto fv = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      first_acc, loom::type::indices{window});
  auto rv = loom::buffer::view<loom::type::dynamic, kCodecCodebookEntryDim>(
      rest_acc, loom::type::indices{window});
  auto wf = loom::buffer::view<kCodecCodebookDim, kCodecCodebookEntryDim>(
      w_first, {});
  auto wr = loom::buffer::view<kCodecCodebookDim, kCodecCodebookEntryDim>(
      w_rest, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecCodebookDim>(
      output, loom::type::indices{window});
  Index total = window * Index{kCodecCodebookDim};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index co = task % Index{kCodecCodebookDim};
    Index t = task / Index{kCodecCodebookDim};
    loom::assume(loom::predicate::range(co, 0, kCodecCodebookDim - 1));
    loom::assume(loom::predicate::lt(t, window));
    float acc = 0.0f;
    for (Index d = lane; d < Index{kCodecCodebookEntryDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecCodebookEntryDim - 1));
      acc = acc + loom::view::load(wf, co, d) * loom::view::load(fv, t, d) +
            loom::view::load(wr, co, d) * loom::view::load(rv, t, d);
    }
    float sum = loom::kernel::workgroup::reduce::addf(acc);
    if (lane == Index{0}) {
      loom::view::store(sum, ov, t, co);
    }
  }
}

// --- Transformer RoPE + attention ---------------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_rope")]]
void tts_codec_rope(loom::type::buffer<unsigned char> work,
                    loom::type::buffer<const float> input,
                    loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto iv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index base = head * Index{kCodecHeadDim};
    for (Index i = lane; i < Index{kCodecHeadDim / 2}; i = i + lanes) {
      loom::assume(loom::predicate::range(i, 0, kCodecHeadDim / 2 - 1));
      Index c1 = base + i;
      Index c2 = base + i + Index{kCodecHeadDim / 2};
      float x1 = loom::view::load(iv, t, c1);
      float x2 = loom::view::load(iv, t, c2);
      // theta = 10000 over head_dim 64.
      float freq = loom::scalar::approximate::expf(
          -0.28782313662425575f *
          static_cast<float>(loom::index::cast<int>(i)));
      float angle = static_cast<float>(loom::index::cast<int>(t)) * freq;
      float c = loom::scalar::approximate::cosf(angle);
      float s = loom::scalar::approximate::sinf(angle);
      loom::view::store(x1 * c - x2 * s, ov, t, c1);
      loom::view::store(x2 * c + x1 * s, ov, t, c2);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_scores")]]
void tts_codec_attn_scores(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> q,
                           loom::type::buffer<const float> k,
                           loom::type::buffer<float> scores) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto qv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      k, loom::type::indices{tokens});
  auto sv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      scores, loom::type::indices{tokens, tokens});
  Index window_n = Index{kCodecSlidingWindow};
  Index total = tokens * Index{kCodecHeads} * window_n;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index offset = task % window_n;
    Index th = task / window_n;
    Index head = th % Index{kCodecHeads};
    Index t = th / Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    Index j = j_start + offset;
    if (j <= t) {
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      Index head_base = head * Index{kCodecHeadDim};
      float acc = 0.0f;
      for (Index d = lane; d < Index{kCodecHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kCodecHeadDim - 1));
        Index c = head_base + d;
        loom::assume(loom::predicate::range(c, 0,
                                            kCodecHeads * kCodecHeadDim - 1));
        acc = acc + loom::view::load(qv, t, c) * loom::view::load(kv, j, c);
      }
      float dot = loom::kernel::workgroup::reduce::addf(acc);
      if (lane == Index{0}) {
        loom::view::store(dot * 0.125f, sv, t, head, j);
      }
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_softmax")]]
void tts_codec_attn_softmax(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<float> weights) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto wv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      weights, loom::type::indices{tokens, tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    Index count = t - j_start + Index{1};
    float local_max = -3.0e38f;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      if (v > local_max) local_max = v;
    }
    float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      local_sum = local_sum +
                  loom::scalar::approximate::expf(v - max_score);
    }
    float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
    float inv = 1.0f / sum_exp;
    for (Index jj = lane; jj < count; jj = jj + lanes) {
      loom::assume(loom::predicate::lt(jj, count));
      Index j = j_start + jj;
      loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
      loom::assume(loom::predicate::lt(j, tokens));
      float v = loom::view::load(wv, t, head, j);
      float p = loom::scalar::approximate::expf(v - max_score) * inv;
      loom::view::store(p, wv, t, head, j);
    }
  }
}

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_attn_values")]]
void tts_codec_attn_values(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> weights,
                           loom::type::buffer<const float> v,
                           loom::type::buffer<float> output) {
  Index tokens = codec_window(work);
  loom::assume(loom::predicate::range(tokens, 1, kDecodeMaxWindow));
  auto vv = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      v, loom::type::indices{tokens});
  auto wv = loom::buffer::view<loom::type::dynamic, kCodecHeads,
                               loom::type::dynamic>(
      weights, loom::type::indices{tokens, tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kCodecHeads * kCodecHeadDim>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kCodecHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index t = task / Index{kCodecHeads};
    Index head = task % Index{kCodecHeads};
    loom::assume(loom::predicate::range(t, 0, kDecodeMaxWindow - 1));
    loom::assume(loom::predicate::lt(t, tokens));
    loom::assume(loom::predicate::range(head, 0, kCodecHeads - 1));
    Index head_base = head * Index{kCodecHeadDim};
    Index j_start = t >= Index{kCodecSlidingWindow - 1}
                        ? t - Index{kCodecSlidingWindow - 1}
                        : Index{0};
    for (Index d = lane; d < Index{kCodecHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kCodecHeadDim - 1));
      float acc = 0.0f;
      for (Index j = j_start; j <= t; j = j + Index{1}) {
        loom::assume(loom::predicate::range(j, 0, kDecodeMaxWindow - 1));
        loom::assume(loom::predicate::lt(j, tokens));
        float p = loom::view::load(wv, t, head, j);
        Index c = head_base + d;
        loom::assume(loom::predicate::range(c, 0,
                                            kCodecHeads * kCodecHeadDim - 1));
        acc = acc + p * loom::view::load(vv, j, c);
      }
      Index out_c = head_base + d;
      loom::assume(loom::predicate::range(out_c, 0,
                                          kCodecHeads * kCodecHeadDim - 1));
      loom::view::store(acc, ov, t, out_c);
    }
  }
}

// --- Final waveform readout ---------------------------------------------

[[loom::kernel(config_tts_codec), loom::symbol("tts_codec_readout")]]
void tts_codec_readout(loom::type::buffer<unsigned char> work,
                       loom::type::buffer<const float> input,
                       loom::type::buffer<const float> conv_weight,
                       loom::type::buffer<const float> conv_bias,
                       loom::type::buffer<unsigned char> output) {
  int new_frames_i = work_word(work, kWorkDecodeNew);
  int ctx_start_i = work_word(work, kWorkDecodeCtxStart);
  int window_i = work_word(work, kWorkDecodeWindow);
  int slice_i = work_word(work, kWorkDecodeSlice);
  int start_i = work_word(work, kWorkDecodeStart);
  Index new_frames = loom::index::cast(new_frames_i);
  Index window = loom::index::cast(window_i);
  Index slice = loom::index::cast(slice_i);
  loom::assume(loom::predicate::range(window, 1, kDecodeMaxWindow));
  loom::assume(loom::predicate::range(slice, 0, kDecodeMaxWindow - 1));
  loom::assume(loom::predicate::range(new_frames, 1, kDecodeChunkFrames));
  int new_start_i = start_i - ctx_start_i;
  int skip_frames_i = new_start_i - slice_i;
  loom::assume(loom::predicate::range(skip_frames_i, 0, kDecodeCompactMax - 1));
  Index skip_frames = loom::index::cast(skip_frames_i);
  Index tokens = codec_decode_window(work) * Index{kCodecSamplesPerFrame};
  loom::assume(loom::predicate::range(tokens, 1,
                                      kDecodeCompactMax * kCodecSamplesPerFrame));
  auto iv = loom::buffer::view<loom::type::dynamic, 96>(
      input, loom::type::indices{tokens});
  auto wv = loom::buffer::view<1, 96, 7>(conv_weight, {});
  auto bv = loom::buffer::view<1>(conv_bias, {});
  Index out_samples = new_frames * Index{kCodecSamplesPerFrame};
  auto ov = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<float>(output), Offset{kOutputHeaderBytes},
      loom::type::indices{out_samples});
  Index total = out_samples;
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index o = skip_frames * Index{kCodecSamplesPerFrame} + i;
    loom::assume(loom::predicate::lt(o, tokens));
    float acc = loom::view::load(bv, Index{0});
    for (Index c = Index{0}; c < Index{96}; c = c + Index{1}) {
      for (Index kk = Index{0}; kk < Index{7}; kk = kk + Index{1}) {
        Index off = Index{6} - kk;
        if (o >= off) {
          Index tt = o - off;
          loom::assume(loom::predicate::lt(tt, tokens));
          float x = loom::view::load(iv, tt, c);
          acc = acc + x * loom::view::load(wv, Index{0}, c, kk);
        }
      }
    }
    if (acc > 1.0f) acc = 1.0f;
    if (acc < -1.0f) acc = -1.0f;
    loom::view::store(acc, ov, i);
  }
}
