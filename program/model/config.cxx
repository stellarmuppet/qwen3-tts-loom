// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-TTS configuration defaults. Kept in a translation unit separate from
// readers so the frontend never constant-folds card overrides.

#include "model.h"

[[loom::config("tts.variant_type"),
  loom::where(loom::predicate::range(0, 2))]]
const Index tts_variant_type{0};

[[loom::config("tts.model_size"),
  loom::where(loom::predicate::range(0, 1))]]
const Index tts_model_size{0};
