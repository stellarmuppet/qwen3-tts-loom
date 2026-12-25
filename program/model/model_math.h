// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared numeric carriers and portable kernel/layout helpers.

#ifndef QWEN3_TTS_LOOM_MODEL_MATH_H_
#define QWEN3_TTS_LOOM_MODEL_MATH_H_

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/fragment.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/target/amdgpu.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using BFloat = std::bfloat16_t;
using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using BFloat16 = std::bfloat16_t __attribute__((ext_vector_type(16)));

constexpr loom::amdgpu::target qwen_tts_gfx11_target{.kind = "gfx11-generic"};

// Command kernels use the fixed 1024-workgroup grid-stride launch shape from
// the validated Qwen3-ASR package.
#define QWEN_TTS_LAUNCH_1024() \
  unsigned wg = loom::target::subgroup::size(); \
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};

[[loom::inline]] loom::kernel::configuration portable_grid(Index total) {
  unsigned wg = loom::target::subgroup::size();
  Index width = loom::index::cast(wg);
  Index groups = (total + width - Index{1}) / width;
  Index bounded = loom::index::max(groups, Index{1});
  return {{loom::index::cast<unsigned>(bounded), 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::inline]] int work_word(loom::type::buffer<unsigned char> work,
                               int word) {
  auto header = loom::buffer::view<16>(
      loom::buffer::cast<int>(work), Offset{0}, {});
  return loom::view::load(header, loom::index::cast(word));
}

[[loom::inline]] Index grid_index() {
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return group * size + lane;
}

[[loom::inline]] Index grid_stride() {
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return groups * size;
}

[[loom::inline]] float bf16_round(float value) {
  return static_cast<float>(static_cast<BFloat>(value));
}

[[loom::inline]] float gelu_exact(float x) {
  constexpr float kInvSqrt2 = 0.70710678118654752440f;
  float erf = loom::scalar::approximate::erff(x * kInvSqrt2);
  return 0.5f * x * (1.0f + erf);
}

[[loom::inline]] float silu(float x) {
  return x / (1.0f + loom::scalar::approximate::expf(-x));
}

[[loom::inline]] float bf16_gelu(float x) {
  float rounded = bf16_round(x);
  return bf16_round(gelu_exact(rounded));
}

[[loom::inline]] float bf16_silu(float x) {
  float rounded = bf16_round(x);
  return bf16_round(silu(rounded));
}

[[loom::inline]] float bf16_add(float a, float b) {
  return bf16_round(bf16_round(a) + bf16_round(b));
}

// Current resident row from the batch work header.
[[loom::inline]] Index work_row(loom::type::buffer<unsigned char> work) {
  int row = work_word(work, kWorkRow0);
  loom::assume(loom::predicate::range(row, 0, 1));
  return loom::index::cast(row);
}

// Resolve an optional runtime token count: negative reads the batch work
// header; nonnegative uses the explicit launch constant.
[[loom::inline]] Index resolve_tokens(int token_arg,
                                      loom::type::buffer<unsigned char> work) {
  int from_work = work_word(work, kWorkTalkerTokens);
  int value = token_arg == -2 ? work_word(work, kWorkExtra)
                              : (token_arg < 0 ? from_work : token_arg);
  return loom::index::cast(value);
}

[[loom::inline]] Index resolve_position(int position_arg,
                                        loom::type::buffer<unsigned char> work) {
  int from_work = work_word(work, kWorkTalkerPosition);
  int value = position_arg < 0 ? from_work : position_arg;
  return loom::index::cast(value);
}

// Payload access helpers (request row starts at row * kInputStride).
[[loom::inline]] Offset payload_row_offset(Index row) {
  return loom::index::scale(row, Offset{kInputStride});
}

[[loom::inline]] int payload_word(loom::type::buffer<const unsigned char> requests,
                                  Index row, int word) {
  Offset base = payload_row_offset(row);
  auto header = loom::buffer::view<kPayloadHeaderWords>(
      loom::buffer::cast<const int>(requests), base, {});
  return loom::view::load(header, loom::index::cast(word));
}

[[loom::inline]] int payload_token(loom::type::buffer<const unsigned char> requests,
                                   Index row, long long byte_offset, long long index) {
  Offset base = payload_row_offset(row) +
                Offset{static_cast<unsigned long long>(byte_offset)};
  auto view = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const int>(requests), base,
      loom::type::indices{Index{kMaxPromptTokens}});
  return loom::view::load(view, loom::index::cast(index));
}

#endif  // QWEN3_TTS_LOOM_MODEL_MATH_H_
