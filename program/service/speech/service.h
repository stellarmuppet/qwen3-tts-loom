// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared speech ABI 2 host state layout for the Qwen3-TTS package.

#ifndef QWEN3_TTS_LOOM_SERVICE_H_
#define QWEN3_TTS_LOOM_SERVICE_H_

#include "../../model/model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/object.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

inline constexpr long long kStateHeaderWords = 64;
inline constexpr long long kStateBytes = kStateHeaderWords * 4;
inline constexpr long long kVoiceStateWords = 4;
inline constexpr long long kVoiceStateBytes = kVoiceStateWords * 4;
inline constexpr long long kCondStride = 8192;

enum StateWord {
  kStatePhase = 0,
  kStateVariant = 1,
  kStateSpeaker = 2,
  kStateLanguage = 3,
  kStateMainCount = 4,
  kStateTextCount = 5,
  kStateInstructCount = 6,
  kStatePrefixLen = 7,
  kStatePromptTokens = 8,
  kStateMaxFrames = 9,
  kStateFrameIndex = 10,
  kStateCurrentToken = 11,
  kStateGenerated = 12,
  kStateDecoded = 13,
  kStateFinished = 14,
  kStateGreedy = 15,
  kStateSeedLo = 16,
  kStateSeedHi = 17,
  kStateStagePrefill = 18,
  kStateStageFrame = 19,
  kStateStageDecode = 20,
  kStateStageUpload = 21,
  kStateDecodeStart = 22,
  kStateDecodeNew = 23,
  kStateDecodeCtx = 24,
  kStateDecodeWindow = 25,
  kStateFlags = 26,
  kStateVoiceSlot = 27,
  kStateStagePredictor = 28,
  kStateStageTalker = 29,
  kStateUploadBytes = 30,
};

enum RequestPhase {
  kPhaseVoiceUpload = 0,
  kPhasePrefill = 1,
  kPhasePredictor = 2,
  kPhaseTalker = 3,
  kPhaseDecode = 4,
  kPhaseDone = 5,
};

enum ModelStateWord {
  kModelStagePrefill = 0,
  kModelStagePredictor = 1,
  kModelStageTalker = 2,
  kModelStageDecode = 3,
  kModelStageUpload = 4,
};

enum VoiceStateWord {
  kVoiceVariant = 0,
  kVoiceSpeaker = 1,
  kVoiceLanguage = 2,
  kVoiceSlot = 3,
};

struct [[loom::import("hal", "buffer")]] HalBuffer;
using HalBufferPtr = loom::ptr<HalBuffer>;

struct EncodeResult {
  Bytes tokens;
  long long count;
};

struct RequestValue {
  Bytes state;
  Bytes payload;
};

struct VoiceValue {
  Bytes voice;
  Bytes state;
  Bytes payload;
};

struct WorkValue {
  Bytes work;
  long long units;
  long long tag;
};

struct BatchValue {
  Bytes payload;
  Bytes plan;
};

struct CompleteValue {
  long long position;
  long long offset;
  long long count;
  int complete;
};

#endif  // QWEN3_TTS_LOOM_SERVICE_H_
