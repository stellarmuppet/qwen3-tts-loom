// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Portable BF16 linear projection family (wave32 WMMA on gfx11, scalar
// reference fallback), adapted from the Qwen3-ASR port. Epilogue 4 applies
// SiLU after BF16 rounding (Qwen3-TTS text projection).

#include "model_math.h"

template <bool HasBias, int Epilogue>
[[loom::inline]] BFloat linear_epilogue(float acc, float bias, float aux) {
  float v = acc;
  if constexpr (HasBias) {
    v = v + bias;
  }
  v = bf16_round(v);
  if constexpr (Epilogue == 1) {
    v = bf16_gelu(v);
  }
  if constexpr (Epilogue == 2 || Epilogue == 3) {
    v = bf16_round(v + aux);
  }
  if constexpr (Epilogue == 4) {
    v = bf16_round(v / (1.0f + loom::scalar::expf(-v)));
  }
  return static_cast<BFloat>(v);
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration config_linear() {
  QWEN_TTS_LAUNCH_1024();
}

// --- BF16 projection family: wave32 matrix-core path + portable fallback ---

LOOM_DEVICE LOOM_TEMPLATE_DECL("qwen_tts.linear")
void qwen_tts_linear_tile(Index rows, Index cols, Index has_bias,
                          Index epilogue, Index wmma_ok,
                          loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens);

[[loom::inline]] BFloat linear_epilogue_dynamic(Index has_bias, Index epilogue,
                                               float acc, float bias_value,
                                               float aux_value) {
  float v = acc;
  if (has_bias != Index{0}) {
    v = v + bias_value;
  }
  v = bf16_round(v);
  if (epilogue == Index{1}) {
    v = bf16_gelu(v);
  }
  if (epilogue == Index{2} || epilogue == Index{3}) {
    v = bf16_round(v + aux_value);
  }
  if (epilogue == Index{4}) {
    v = bf16_round(v / (1.0f + loom::scalar::expf(-v)));
  }
  return static_cast<BFloat>(v);
}

[[loom::inline]] void linear_scalar_publish(
    Index has_bias, Index epilogue, float acc, float b, Index token, Index row,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, const BFloat> rv,
    loom::type::view<loom::type::shape<kTokensPerChunk,
                                       loom::type::dynamic>, const BFloat> pv) {
  float a = 0.0f;
  if (epilogue == Index{2}) {
    a = static_cast<float>(loom::view::load(rv, token, row));
  } else if (epilogue == Index{3}) {
    Index p = token % Index{kTokensPerChunk};
    loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
    a = static_cast<float>(loom::view::load(pv, p, row));
  }
  loom::view::store(linear_epilogue_dynamic(has_bias, epilogue, acc, b, a), ov,
                    token, row);
}

[[loom::inline]] void linear_scalar_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 1, 1048576));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index groups = (tokens + Index{7}) / Index{8};
  Index total = groups * rows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index row_max = rows - Index{1};
  Index col_max = cols - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % rows;
    Index group = task / rows;
    loom::assume(loom::predicate::range(row, 0, row_max));
    loom::assume(loom::predicate::lt(group, groups));
    Index base = group * Index{8};
    Index last = tokens - Index{1};
    Index t0 = loom::index::min(base + Index{0}, last);
    Index t1 = loom::index::min(base + Index{1}, last);
    Index t2 = loom::index::min(base + Index{2}, last);
    Index t3 = loom::index::min(base + Index{3}, last);
    Index t4 = loom::index::min(base + Index{4}, last);
    Index t5 = loom::index::min(base + Index{5}, last);
    Index t6 = loom::index::min(base + Index{6}, last);
    Index t7 = loom::index::min(base + Index{7}, last);
    loom::assume(loom::predicate::lt(t0, tokens));
    loom::assume(loom::predicate::lt(t1, tokens));
    loom::assume(loom::predicate::lt(t2, tokens));
    loom::assume(loom::predicate::lt(t3, tokens));
    loom::assume(loom::predicate::lt(t4, tokens));
    loom::assume(loom::predicate::lt(t5, tokens));
    loom::assume(loom::predicate::lt(t6, tokens));
    loom::assume(loom::predicate::lt(t7, tokens));
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;
    for (Index k = lane; k < cols; k = k + lanes) {
      loom::assume(loom::predicate::range(k, 0, col_max));
      float w = static_cast<float>(loom::view::load(wv, row, k));
      a0 = a0 + w * static_cast<float>(loom::view::load(iv, t0, k));
      a1 = a1 + w * static_cast<float>(loom::view::load(iv, t1, k));
      a2 = a2 + w * static_cast<float>(loom::view::load(iv, t2, k));
      a3 = a3 + w * static_cast<float>(loom::view::load(iv, t3, k));
      a4 = a4 + w * static_cast<float>(loom::view::load(iv, t4, k));
      a5 = a5 + w * static_cast<float>(loom::view::load(iv, t5, k));
      a6 = a6 + w * static_cast<float>(loom::view::load(iv, t6, k));
      a7 = a7 + w * static_cast<float>(loom::view::load(iv, t7, k));
    }
    float r0 = loom::kernel::workgroup::reduce::addf(a0);
    float r1 = loom::kernel::workgroup::reduce::addf(a1);
    float r2 = loom::kernel::workgroup::reduce::addf(a2);
    float r3 = loom::kernel::workgroup::reduce::addf(a3);
    float r4 = loom::kernel::workgroup::reduce::addf(a4);
    float r5 = loom::kernel::workgroup::reduce::addf(a5);
    float r6 = loom::kernel::workgroup::reduce::addf(a6);
    float r7 = loom::kernel::workgroup::reduce::addf(a7);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      Index o0 = base + Index{0};
      if (o0 < tokens) {
        loom::assume(loom::predicate::lt(o0, tokens));
        linear_scalar_publish(has_bias, epilogue, r0, b, o0, row, ov, rv, pv);
      }
      Index o1 = base + Index{1};
      if (o1 < tokens) {
        loom::assume(loom::predicate::lt(o1, tokens));
        linear_scalar_publish(has_bias, epilogue, r1, b, o1, row, ov, rv, pv);
      }
      Index o2 = base + Index{2};
      if (o2 < tokens) {
        loom::assume(loom::predicate::lt(o2, tokens));
        linear_scalar_publish(has_bias, epilogue, r2, b, o2, row, ov, rv, pv);
      }
      Index o3 = base + Index{3};
      if (o3 < tokens) {
        loom::assume(loom::predicate::lt(o3, tokens));
        linear_scalar_publish(has_bias, epilogue, r3, b, o3, row, ov, rv, pv);
      }
      Index o4 = base + Index{4};
      if (o4 < tokens) {
        loom::assume(loom::predicate::lt(o4, tokens));
        linear_scalar_publish(has_bias, epilogue, r4, b, o4, row, ov, rv, pv);
      }
      Index o5 = base + Index{5};
      if (o5 < tokens) {
        loom::assume(loom::predicate::lt(o5, tokens));
        linear_scalar_publish(has_bias, epilogue, r5, b, o5, row, ov, rv, pv);
      }
      Index o6 = base + Index{6};
      if (o6 < tokens) {
        loom::assume(loom::predicate::lt(o6, tokens));
        linear_scalar_publish(has_bias, epilogue, r6, b, o6, row, ov, rv, pv);
      }
      Index o7 = base + Index{7};
      if (o7 < tokens) {
        loom::assume(loom::predicate::lt(o7, tokens));
        linear_scalar_publish(has_bias, epilogue, r7, b, o7, row, ov, rv, pv);
      }
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_linear_tile)
[[loom::priority(1)]]
void qwen_tts_linear_tile_fallback(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  (void)wmma_ok;
  linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                        aux, output, tokens);
}

[[loom::inline]] void wmma_publish_tile(
    Index tokens, Index tok_base, Index row_base, Index origin_row,
    Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<16, 16>, float> scratch,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov,
    Index rows) {
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux),
      loom::type::indices{tokens, rows});
  auto pv = loom::buffer::view<kTokensPerChunk, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{rows});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index idx = lane; idx < Index{256}; idx = idx + lanes) {
    Index r = idx / Index{16};
    Index c = idx % Index{16};
    Index token = origin_row + r;
    if (token < tokens && token >= tok_base) {
      loom::assume(loom::predicate::lt(token, tokens));
      loom::assume(loom::predicate::range(c, 0, 15));
      Index row = row_base + c;
      loom::assume(loom::predicate::lt(row, rows));
      float value = loom::view::load(scratch, r, c);
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = 0.0f;
      if (epilogue == Index{2}) {
        a = static_cast<float>(loom::view::load(rv, token, row));
      } else if (epilogue == Index{3}) {
        Index p = token % Index{kTokensPerChunk};
        loom::assume(loom::predicate::range(p, 0, kTokensPerChunk - 1));
        a = static_cast<float>(loom::view::load(pv, p, row));
      }
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, value, b, a),
          ov, token, row);
    }
  }
}

template <int MTiles>
[[loom::inline]] void wmma_linear_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  loom::assume(loom::predicate::range(tokens, 16, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto layout = loom::encoding::layout::strided(1u, cols);
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{cols, rows}, layout);
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto* scratch_ptr = loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
      Index{256});
  auto scratch = loom::buffer::view<16, 16>(scratch_ptr, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index m_tiles = (tokens + Index{MTiles * 16 - 1}) / Index{MTiles * 16};
  Index n_tiles = rows / Index{16};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  Index row_last = rows - Index{16};
  Index col_last = cols - Index{16};
  auto tile_shape = loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = task % n_tiles;
    Index m_group = task / n_tiles;
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{MTiles * 16};
    loom::assume(loom::predicate::range(row_base, 0, row_last));
    loom::assume(loom::predicate::lt(m_group, m_tiles));
    Index last_start = tokens - Index{16};
    Index origin0 = loom::index::min(tok_base, last_start);
    loom::assume(loom::predicate::range(origin0, 0, last_start));
    if constexpr (MTiles == 1) {
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        acc0 = loom::vector::mma(lhs, rhs, acc0);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      loom::kernel::workgroup::barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      loom::kernel::workgroup::barrier();
    } else {
      Index origin1 = loom::index::min(tok_base + Index{16}, last_start);
      Index origin2 = loom::index::min(tok_base + Index{32}, last_start);
      Index origin3 = loom::index::min(tok_base + Index{48}, last_start);
      loom::assume(loom::predicate::range(origin1, 0, last_start));
      loom::assume(loom::predicate::range(origin2, 0, last_start));
      loom::assume(loom::predicate::range(origin3, 0, last_start));
      auto acc0 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc1 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc2 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      auto acc3 = loom::vector::fragment::attach<
          loom::vector::fragment::role::init>(zero, tile_shape);
      for (Index k = Index{0}; k < cols; k = k + shape16) {
        loom::assume(loom::predicate::range(k, 0, col_last));
        auto rhs = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{k, row_base}, tile_shape);
        auto lhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin0, k}, tile_shape);
        acc0 = loom::vector::mma(lhs0, rhs, acc0);
        auto lhs1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin1, k}, tile_shape);
        acc1 = loom::vector::mma(lhs1, rhs, acc1);
        auto lhs2 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin2, k}, tile_shape);
        acc2 = loom::vector::mma(lhs2, rhs, acc2);
        auto lhs3 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{origin3, k}, tile_shape);
        acc3 = loom::vector::mma(lhs3, rhs, acc3);
      }
      loom::vector::fragment::store<loom::vector::fragment::role::result>(
          acc0, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
      loom::kernel::workgroup::barrier();
      wmma_publish_tile(tokens, tok_base, row_base, origin0, has_bias,
                        epilogue, bias, aux, scratch, ov, rows);
      loom::kernel::workgroup::barrier();
      if (tok_base + Index{16} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc1, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin1, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
      if (tok_base + Index{32} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc2, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin2, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
      if (tok_base + Index{48} < tokens) {
        loom::vector::fragment::store<loom::vector::fragment::role::result>(
            acc3, scratch, loom::type::indices{Index{0}, Index{0}}, tile_shape);
        loom::kernel::workgroup::barrier();
        wmma_publish_tile(tokens, tok_base, row_base, origin3, has_bias,
                          epilogue, bias, aux, scratch, ov, rows);
        loom::kernel::workgroup::barrier();
      }
    }
    (void)lane;
    (void)lanes;
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(qwen_tts_linear_tile)
[[loom::target(qwen_tts_gfx11_target), loom::priority(20)]]
void qwen_tts_linear_tile_wave32(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  if (wmma_ok == Index{0} || tokens < Index{16}) {
    linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                          aux, output, tokens);
  } else if (tokens <= Index{32}) {
    wmma_linear_dynamic<1>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
  } else {
    wmma_linear_dynamic<4>(rows, cols, has_bias, epilogue, input, weight,
                           bias, aux, output, tokens);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void linear_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<const BFloat> aux,
                                  loom::type::buffer<BFloat> output,
                                  Index tokens) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsMax = static_cast<long long>(ColsN) - 1;
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  Index num_tokens = tokens;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{num_tokens});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto wv_view = wv;
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{num_tokens});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  if constexpr ((static_cast<long long>(ColsN) % 256) == 0) {
    if (num_tokens == Index{1}) {
    constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
    Index vec_step = lanes * Index{8};
    Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
         row < kRows; row = row + task_stride) {
      loom::assume(loom::predicate::range(row, 0, kRowsMax));
      Float8 sum = zero;
      for (Index channel = lane * Index{8}; channel < kCols;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{Index{0}, channel});
        BFloat8 wv = loom::vector::load<BFloat8>(
            wv_view, loom::type::indices{row, channel});
        Float8 xf = loom::convert<Float8>(xv);
        Float8 wf = loom::convert<Float8>(wv);
        sum = loom::vector::fmaf(wf, xf, sum);
      }
      float partial = loom::vector::reduce::addf(sum, 0.0f);
      float r = loom::kernel::workgroup::reduce::addf(partial);
      if (lane == Index{0}) {
        float b = 0.0f;
        if constexpr (HasBias) {
          auto bv = loom::buffer::view<RowsN>(
              loom::buffer::cast<const BFloat>(bias), {});
          b = static_cast<float>(loom::view::load(bv, row));
        }
        float a = 0.0f;
        if constexpr (Epilogue == 2) {
          auto rv = loom::buffer::view<loom::type::dynamic, RowsN>(
              loom::buffer::cast<const BFloat>(aux),
              loom::type::indices{Index{1}});
          a = static_cast<float>(loom::view::load(rv, Index{0}, row));
        }
        if constexpr (Epilogue == 3) {
          auto pv = loom::buffer::view<kTokensPerChunk, RowsN>(
              loom::buffer::cast<const BFloat>(aux), {});
          a = static_cast<float>(loom::view::load(pv, Index{0}, row));
        }
        loom::view::store(linear_epilogue<HasBias, Epilogue>(r, b, a),
                          ov, Index{0}, row);
      }
    }
    } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_tts_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
    }
  } else {
    constexpr bool kWmmaOk =
        (static_cast<long long>(RowsN) >= 16) &&
        (static_cast<long long>(ColsN) >= 16) &&
        ((static_cast<long long>(RowsN) % 16) == 0) &&
        ((static_cast<long long>(ColsN) % 16) == 0);
    loom::template_apply<qwen_tts_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, input, weight, bias, aux, output,
        num_tokens);
  }
}



// Single-token vectorized BF16 projection body (identical arithmetic to the
// num_tokens == 1 path of linear_body). Used by fused sibling-projection
// kernels so Q/K/V or gate/up execute in one dispatch without changing the
// per-row accumulation order or BF16 output rounding.
template <loom::type::size_type RowsN, loom::type::size_type ColsN>
[[loom::inline]] void linear_single_token_plain_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<BFloat> output) {
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  constexpr long long kRowsMax = static_cast<long long>(RowsN) - 1;
  constexpr long long kColsVecMax = static_cast<long long>(ColsN) - 8;
  auto iv = loom::buffer::view<loom::type::dynamic, ColsN>(
      input, loom::type::indices{Index{1}});
  auto wv = loom::buffer::view<RowsN, ColsN>(weight, {});
  auto ov = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{Index{1}});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index vec_step = lanes * Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (Index row = static_cast<Index>(loom::kernel::workgroup::id.x);
       row < kRows; row = row + task_stride) {
    loom::assume(loom::predicate::range(row, 0, kRowsMax));
    Float8 sum = zero;
    for (Index channel = lane * Index{8}; channel < kCols;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, kColsVecMax));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{Index{0}, channel});
      BFloat8 w = loom::vector::load<BFloat8>(
          wv, loom::type::indices{row, channel});
      Float8 xf = loom::convert<Float8>(xv);
      Float8 wf = loom::convert<Float8>(w);
      sum = loom::vector::fmaf(wf, xf, sum);
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float r = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      loom::view::store(linear_epilogue<false, 0>(r, 0.0f, 0.0f), ov,
                        Index{0}, row);
    }
  }
}

static loom::kernel::configuration config_qwen_tts_lin_fused() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_fused),
  loom::symbol("qwen_tts_lin_talker_qkv")]]
void qwen_tts_lin_talker_qkv(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  linear_single_token_plain_body<2048, 2048>(input, q_weight, q_out);
  linear_single_token_plain_body<1024, 2048>(input, k_weight, k_out);
  linear_single_token_plain_body<1024, 2048>(input, v_weight, v_out);
}

[[loom::kernel(config_qwen_tts_lin_fused),
  loom::symbol("qwen_tts_lin_talker_gateup")]]
void qwen_tts_lin_talker_gateup(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> gate_out,
    loom::type::buffer<BFloat> up_out) {
  linear_single_token_plain_body<6144, 2048>(input, gate_weight, gate_out);
  linear_single_token_plain_body<6144, 2048>(input, up_weight, up_out);
}

[[loom::kernel(config_qwen_tts_lin_fused),
  loom::symbol("qwen_tts_lin_pred_qkv")]]
void qwen_tts_lin_pred_qkv(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> q_weight,
    loom::type::buffer<const BFloat> k_weight,
    loom::type::buffer<const BFloat> v_weight,
    loom::type::buffer<BFloat> q_out,
    loom::type::buffer<BFloat> k_out,
    loom::type::buffer<BFloat> v_out) {
  linear_single_token_plain_body<2048, 1024>(input, q_weight, q_out);
  linear_single_token_plain_body<1024, 1024>(input, k_weight, k_out);
  linear_single_token_plain_body<1024, 1024>(input, v_weight, v_out);
}

[[loom::kernel(config_qwen_tts_lin_fused),
  loom::symbol("qwen_tts_lin_pred_gateup")]]
void qwen_tts_lin_pred_gateup(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> gate_weight,
    loom::type::buffer<const BFloat> up_weight,
    loom::type::buffer<BFloat> gate_out,
    loom::type::buffer<BFloat> up_out) {
  linear_single_token_plain_body<3072, 1024>(input, gate_weight, gate_out);
  linear_single_token_plain_body<3072, 1024>(input, up_weight, up_out);
}

// --- Command kernels (read runtime token counts from work or launch arg) ---

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void tts_linear_work_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, int token_arg) {
  Index tokens = resolve_tokens(token_arg, work);
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux,
                                               output, tokens);
}
static loom::kernel::configuration config_qwen_tts_lin_tp1() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_tp1), loom::symbol("qwen_tts_lin_tp1")]]
void qwen_tts_lin_tp1(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, true, 4>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_tp2() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_tp2), loom::symbol("qwen_tts_lin_tp2")]]
void qwen_tts_lin_tp2(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, true, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_q() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_q), loom::symbol("qwen_tts_lin_q")]]
void qwen_tts_lin_q(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_kv() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_kv), loom::symbol("qwen_tts_lin_kv")]]
void qwen_tts_lin_kv(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_o() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_o), loom::symbol("qwen_tts_lin_o")]]
void qwen_tts_lin_o(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 2048, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_gate() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_gate), loom::symbol("qwen_tts_lin_gate")]]
void qwen_tts_lin_gate(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<6144, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_up() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_up), loom::symbol("qwen_tts_lin_up")]]
void qwen_tts_lin_up(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<6144, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_down() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_down), loom::symbol("qwen_tts_lin_down")]]
void qwen_tts_lin_down(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 6144, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_codec_head() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_codec_head), loom::symbol("qwen_tts_lin_codec_head")]]
void qwen_tts_lin_codec_head(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<3072, 2048, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_mtp() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_mtp), loom::symbol("qwen_tts_lin_mtp")]]
void qwen_tts_lin_mtp(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, true, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pq() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pq), loom::symbol("qwen_tts_lin_pq")]]
void qwen_tts_lin_pq(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pkv() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pkv), loom::symbol("qwen_tts_lin_pkv")]]
void qwen_tts_lin_pkv(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_po() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_po), loom::symbol("qwen_tts_lin_po")]]
void qwen_tts_lin_po(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 2048, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pgate() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pgate), loom::symbol("qwen_tts_lin_pgate")]]
void qwen_tts_lin_pgate(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<3072, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_pdown() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_pdown), loom::symbol("qwen_tts_lin_pdown")]]
void qwen_tts_lin_pdown(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<1024, 3072, false, 2>(work, input, weight, bias, aux, output, token_arg);
}

static loom::kernel::configuration config_qwen_tts_lin_plm() {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(config_qwen_tts_lin_plm), loom::symbol("qwen_tts_lin_plm")]]
void qwen_tts_lin_plm(loom::type::buffer<unsigned char> work,
         loom::type::buffer<const BFloat> input,
         loom::type::buffer<const BFloat> weight,
         loom::type::buffer<const BFloat> bias,
         loom::type::buffer<const BFloat> aux,
         loom::type::buffer<BFloat> output, int token_arg) {
  tts_linear_work_body<2048, 1024, false, 0>(work, input, weight, bias, aux, output, token_arg);
}

