// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen3-TTS-12Hz geometry, stream/request layouts, configuration
// declarations, and helper declarations. All model source files use these
// contracts instead of repeating dimensions.

#ifndef QWEN3_TTS_LOOM_MODEL_H_
#define QWEN3_TTS_LOOM_MODEL_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

// --- Configuration (definitions live in config.cxx) ---------------------

// 0 = custom_voice, 1 = voice_design, 2 = base.
[[loom::config("tts.variant_type"),
  loom::where(loom::predicate::range(0, 2))]]
extern const Index tts_variant_type;

// 0 = 1.7B (validated), 1 = 0.6B (follow-up).
[[loom::config("tts.model_size"),
  loom::where(loom::predicate::range(0, 1))]]
extern const Index tts_model_size;

// --- Talker geometry (1.7B) ---------------------------------------------

inline constexpr long long kSampleRate = 24000;
inline constexpr long long kFrameRateHz = 12;  // 12.5 Hz tokenizer
inline constexpr long long kSamplesPerFrame = 1920;  // 80 ms at 24 kHz
inline constexpr long long kCodebooks = 16;
inline constexpr long long kCodecVocab = 2048;
inline constexpr long long kTalkerVocab = 3072;
inline constexpr long long kTextVocab = 151936;
inline constexpr long long kContextCapacity = 1024;
inline constexpr long long kMaxFrames = 512;
inline constexpr long long kMaxPromptTokens = 768;

inline constexpr long long kTalkerLayers = 28;
inline constexpr long long kTalkerDim = 2048;
inline constexpr long long kTalkerHeads = 16;
inline constexpr long long kTalkerKvHeads = 8;
inline constexpr long long kHeadDim = 128;
inline constexpr long long kTalkerFfn = 6144;

inline constexpr long long kPredictorLayers = 5;
inline constexpr long long kPredictorDim = 1024;
inline constexpr long long kPredictorHeads = 16;
inline constexpr long long kPredictorKvHeads = 8;
inline constexpr long long kPredictorFfn = 3072;
inline constexpr long long kPredictorCodebooks = 15;

// Compatibility constants shared by the adapted decoder kernel family.
inline constexpr long long kDecoderLayers = kTalkerLayers;
inline constexpr long long kDecoderDim = kTalkerDim;
inline constexpr long long kDecoderHeads = kTalkerHeads;
inline constexpr long long kDecoderKvHeads = kTalkerKvHeads;
inline constexpr long long kDecoderHeadDim = kHeadDim;
inline constexpr long long kDecoderFfn = kTalkerFfn;
inline constexpr long long kVocabSize = kTalkerVocab;
inline constexpr long long kTokenizerVocab = kTextVocab;
inline constexpr long long kDecoderAttnBlock = 64;
inline constexpr long long kDecoderAttnBlocks = kContextCapacity / kDecoderAttnBlock;
inline constexpr long long kTokensPerChunk = 13;

// Special token IDs (Qwen3-TTS checkpoint config).
inline constexpr long long kAssistantToken = 77091;
inline constexpr long long kImStartToken = 151644;
inline constexpr long long kImEndToken = 151645;
inline constexpr long long kTtsBosToken = 151672;
inline constexpr long long kTtsEosToken = 151673;
inline constexpr long long kTtsPadToken = 151671;
inline constexpr long long kCodecPadId = 2148;
inline constexpr long long kCodecBosId = 2149;
inline constexpr long long kCodecEosId = 2150;
inline constexpr long long kCodecThinkId = 2154;
inline constexpr long long kCodecNothinkId = 2155;
inline constexpr long long kCodecThinkBosId = 2156;
inline constexpr long long kCodecThinkEosId = 2157;

// Language token IDs.
inline constexpr long long kLangEnglish = 2050;
inline constexpr long long kLangGerman = 2053;
inline constexpr long long kLangSpanish = 2054;
inline constexpr long long kLangChinese = 2055;
inline constexpr long long kLangJapanese = 2058;
inline constexpr long long kLangFrench = 2061;
inline constexpr long long kLangKorean = 2064;
inline constexpr long long kLangRussian = 2069;
inline constexpr long long kLangItalian = 2070;
inline constexpr long long kLangPortuguese = 2071;

// --- Stream row layout (bytes) ------------------------------------------

inline constexpr long long kTalkerKvLayerElems =
    2 * kTalkerKvHeads * kContextCapacity * kHeadDim;
inline constexpr long long kTalkerKvLayerBytes = kTalkerKvLayerElems * 2;
inline constexpr long long kTalkerKvOffset = 0;
inline constexpr long long kTalkerKvBytes = kTalkerLayers * kTalkerKvLayerBytes;

inline constexpr long long kPredictorKvOffset = kTalkerKvOffset + kTalkerKvBytes;
inline constexpr long long kPredictorKvLayerElems =
    2 * kPredictorKvHeads * kContextCapacity * kHeadDim;
inline constexpr long long kPredictorKvLayerBytes = kPredictorKvLayerElems * 2;
inline constexpr long long kPredictorKvBytes =
    kPredictorLayers * kPredictorKvLayerBytes;

inline constexpr long long kStreamCodesOffset =
    kPredictorKvOffset + kPredictorKvBytes;  // int32 [kMaxFrames * 16]
inline constexpr long long kStreamCodesBytes = kMaxFrames * kCodebooks * 4;

inline constexpr long long kStreamHistoryOffset =
    kStreamCodesOffset + kStreamCodesBytes;  // int32 [kMaxFrames]
inline constexpr long long kStreamHistoryBytes = kMaxFrames * 4;

inline constexpr long long kStreamPastHiddenOffset =
    kStreamHistoryOffset + kStreamHistoryBytes;  // BF16 [2048]
inline constexpr long long kStreamPastHiddenBytes = kTalkerDim * 2;

inline constexpr long long kStreamTalkerInputOffset =
    kStreamPastHiddenOffset + kStreamPastHiddenBytes;  // BF16 [2048]
inline constexpr long long kStreamTalkerInputBytes = kTalkerDim * 2;

inline constexpr long long kStreamNextTokenEmbedOffset =
    kStreamTalkerInputOffset + kStreamTalkerInputBytes;  // BF16 [2048]
inline constexpr long long kStreamNextTokenEmbedBytes = kTalkerDim * 2;

inline constexpr long long kStreamTtsPadOffset =
    kStreamNextTokenEmbedOffset + kStreamNextTokenEmbedBytes;  // BF16 [2048]
inline constexpr long long kStreamTtsPadBytes = kTalkerDim * 2;

inline constexpr long long kStreamBytes =
    kStreamTtsPadOffset + kStreamTtsPadBytes;

// Compatibility names for the adapted KV kernels.
inline constexpr long long kStreamKvOffsets = 0;
inline constexpr long long kStreamKvLayerElems = kTalkerKvLayerElems;
inline constexpr long long kStreamKvLayerBytes = kTalkerKvLayerBytes;

// --- Request payload layout (input_stride bytes) ------------------------

inline constexpr long long kInputStride = 8192;
inline constexpr long long kPayloadHeaderWords = 32;
inline constexpr long long kPayloadHeaderBytes = kPayloadHeaderWords * 4;
inline constexpr long long kMaxInstructTokens = 256;
inline constexpr long long kMaxRefTokens = 512;
inline constexpr long long kMaxCodecTokens = 8;
inline constexpr long long kPayloadMainOffset = kPayloadHeaderBytes;
inline constexpr long long kPayloadMainBytes = kMaxPromptTokens * 4;
inline constexpr long long kPayloadInstructOffset =
    kPayloadMainOffset + kPayloadMainBytes;
inline constexpr long long kPayloadInstructBytes = kMaxInstructTokens * 4;
inline constexpr long long kPayloadRefOffset =
    kPayloadInstructOffset + kPayloadInstructBytes;
inline constexpr long long kPayloadRefBytes = kMaxRefTokens * 4;
inline constexpr long long kPayloadCodecOffset =
    kPayloadRefOffset + kPayloadRefBytes;
inline constexpr long long kPayloadCodecBytes = kMaxCodecTokens * 4;

// Payload header word indices.
enum PayloadWord {
  kPayVariant = 0,
  kPayMode = 1,
  kPaySpeaker = 2,
  kPayLanguage = 3,
  kPayMainCount = 4,
  kPayTextCount = 5,
  kPayInstructCount = 6,
  kPayRefCount = 7,
  kPayRefCodeCount = 8,
  kPaySeedLo = 9,
  kPaySeedHi = 10,
  kPayGreedy = 11,
  kPayCodecCount = 12,
  kPayVoiceSlot = 13,
  kPayFlags = 14,
  kPayReserved = 15,
};

// --- Work header layout (int32 words) -----------------------------------

inline constexpr long long kWorkHeaderWords = 16;
inline constexpr long long kWorkHeaderBytes = kWorkHeaderWords * 4;

enum WorkWord {
  kWorkCount = 0,
  kWorkStage = 1,
  kWorkRow0 = 2,
  kWorkRow1 = 3,
  kWorkTalkerTokens = 4,
  kWorkTalkerPosition = 5,
  kWorkFrame = 6,
  kWorkDecodeSlice = 7,
  kWorkDecodeStart = 8,
  kWorkDecodeNew = 9,
  kWorkDecodeCtxStart = 10,
  kWorkDecodeWindow = 11,
  kWorkCurrentToken = 12,
  kWorkExtra = 13,
  kWorkSeedLo = 14,
  kWorkSeedHi = 15,
};

// Compatibility names for the adapted decoder kernels.
inline constexpr int kWorkPromptTokens = kWorkTalkerTokens;
inline constexpr int kWorkPosition = kWorkTalkerPosition;
inline constexpr int kWorkToken = kWorkCurrentToken;

// Stage tags.
inline constexpr int kStagePrefill = 0;
inline constexpr int kStageFrame = 1;
inline constexpr int kStageDecode = 2;
inline constexpr int kStageVoiceUpload = 3;

// Decode streaming geometry.
inline constexpr long long kDecodeFirstFrames = 8;
inline constexpr long long kDecodeChunkFrames = 16;
inline constexpr long long kDecodeLeftContext = 72;
inline constexpr long long kDecodeMaxWindow = 88;
// Compact latent context carried through the upsampled decoder sub-stack.
// Covers the full causal receptive field from pre-transformer output to PCM:
// ConvNeXt depthwise k7 at 2x (3 frames) and 4x (1.5), dec0 k7 at 4x (1.5),
// residual block1 chain 6*(1+3+9)=78 tokens at 32x (2.4375), block2/3/4
// chains/taps (~0.69), readout k7 (~0.003): total ~9.38 latent frames -> 10.
inline constexpr long long kDecodeCompactContext = 10;
inline constexpr long long kDecodeCompactMax =
    kDecodeCompactContext + kDecodeChunkFrames;

// --- Codec decoder geometry ---------------------------------------------

inline constexpr long long kCodecLatentDim = 1024;
inline constexpr long long kCodecHidden = 512;
inline constexpr long long kCodecHeads = 16;
inline constexpr long long kCodecHeadDim = 64;
inline constexpr long long kCodecLayers = 8;
inline constexpr long long kCodecFfn = 1024;
inline constexpr long long kCodecSlidingWindow = 72;
inline constexpr long long kCodecCodebookDim = 512;
inline constexpr long long kCodecCodebookEntryDim = 256;

// Number of frames in the decoder window -> waveform samples.
inline constexpr long long kCodecSamplesPerFrame = 1920;

// Output row record: 16-byte header then up to block_capacity F32 samples.
inline constexpr long long kOutputHeaderBytes = 16;
inline constexpr long long kOutputBlockFrames = kDecodeChunkFrames * kSamplesPerFrame;

// --- Model-state and stage roots ----------------------------------------

inline constexpr long long kModelStateWords = 8;
inline constexpr long long kModelStateBytes = kModelStateWords * 4;

#endif  // QWEN3_TTS_LOOM_MODEL_H_
