// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Test-only small-shape instantiations of the production linear/RMSNorm/
// BF16 template bodies. The production files are included directly so the
// checks exercise the exact kernels used by Qwen3-TTS.

#include "../../program/model/talker.cxx"

static loom::kernel::configuration test_cast_config(Index count) {
  QWEN_TTS_LAUNCH_1024();
}

[[loom::kernel(test_cast_config), loom::symbol("test_cast_bf16")]]
void test_cast_bf16(loom::type::buffer<const float> input,
                    loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto iv = loom::buffer::view<loom::type::dynamic>(
      input, loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      output, loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::range(i, 0, 1048575));
    loom::assume(loom::predicate::lt(i, count));
    float v = loom::view::load(iv, i);
    loom::view::store(static_cast<BFloat>(v), ov, i);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration test_config_linear(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

static loom::kernel::configuration test_config_rmsnorm(Index tokens) {
  (void)tokens;
  QWEN_TTS_LAUNCH_1024();
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void test_linear_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux, output,
                                               tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 0>),
  loom::symbol("test_linear_plain")]]
void test_linear_plain(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 0>),
  loom::symbol("test_linear_guard")]]
void test_linear_guard(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<const BFloat> aux,
                       loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 0>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_linear<7, 9, true, 2>),
  loom::symbol("test_linear_residual")]]
void test_linear_residual(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<const BFloat> aux,
                          loom::type::buffer<BFloat> output, Index tokens) {
  test_linear_tokens<7, 9, true, 2>(input, weight, bias, aux, output, tokens);
}

[[loom::kernel(test_config_rmsnorm), loom::symbol("test_rmsnorm_8")]]
void test_rmsnorm_8(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<BFloat> output, Index tokens) {
  dec_rmsnorm_body<8>(input, weight, output, tokens);
}
