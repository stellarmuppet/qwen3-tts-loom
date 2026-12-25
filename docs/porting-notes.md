# Qwen3-TTS-12Hz porting notes

Status: **scaffold** (2026-12-25). Checkpoint identities are recorded below
at tee-up; the numerical contract, architecture notes, validation record, and
remaining limits are to be filled in by the porting agent per
`sources/media-hub/docs/goals/qwen3-tts-port.md` and
`sources/media-hub/docs/guides/model-implementation-guide.md`.

## Checkpoint identity

All repos Apache-2.0, ungated (checked 2026-12-25). Each model repo contains
`model.safetensors` (the TTS model) and `speech_tokenizer/` codec weights plus
tokenizer files; `Qwen3-TTS-Tokenizer-12Hz` is the standalone 12 Hz speech
tokenizer.

| HF repo | revision | total size (approx) |
| --- | --- | ---: |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | 4.52 GB |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 4.52 GB |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 4.54 GB |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | 2.50 GB |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `5d83992436eae1d760afd27aff78a71d676296fc` | 2.52 GB |
| `Qwen/Qwen3-TTS-Tokenizer-12Hz` | `7dd38ad4e9bad454aae9cd937d0cd577604fe229` | 0.68 GB |

- 1.7B repos: `model.safetensors` ~3.83 GB + `speech_tokenizer/model.safetensors`
  ~682 MB + tokenizer/config files. 0.6B repos: `model.safetensors` ~1.81 GB +
  `speech_tokenizer/model.safetensors` ~682 MB.
- Publisher sample rates/format: 12 Hz speech tokenizer (Qwen3-TTS-Tokenizer-12Hz);
  output 24 kHz mono PCM target for the hub speech service.
- Publisher release: 2026-01-22, 0.6B/1.7B, 10 languages (Chinese, English,
  Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian),
  variants Base (3 s voice clone), CustomVoice (9 premium timbres + style
  instructions), VoiceDesign (description-based voice design); streaming
  generation claimed down to ~97 ms end-to-end latency.
- Reference code to inspect: `QwenLM/Qwen3-TTS` (GitHub), `qwen-tts` package,
  Qwen3-TTS Technical Report (arXiv 2601.15621), HF model cards, upstream
  transformers implementation.
- Weights/tokenizer are not committed here; HF cache population is managed by
  the human; archive read-only copy + manifest/checksums + `docs/setup.md`
  provenance are to be completed by the porting agent. Verify exact
  revisions, file lists, sizes, and sha256 before implementation.

## Numerical contract

To be written by the porting agent before kernels: 12 Hz speech tokenizer
(codec encoder/decoder + waveform generation), Qwen3-based TTS transformer
over text+codec tokens, codebook layout, prompt/instruction templates,
voice-clone prompt construction (ref audio + ref text; `create_voice_clone_prompt`
/ `x_vector_only_mode`), speaker list, sampling/seed behavior, max text
length, streaming vs non-streaming generation, dtype/precision, block/frame
geometry, and expected 24 kHz mono PCM output.

## Package architecture

Planned: `model.json` speech card (origins, programs, variants, presets,
voices/conditioning), `program/model/` kernels + commands,
`program/service/speech/` ABI 2 prepare/control/voice programs, `test/`
kernel unit checks + bake-off/smoke/boundary/bench scripts, `tools/`
checkpoint verification. None of these are implemented yet.

## Validation record

To be added with dated evidence: compile reports (gfx11 + x86:avx2, 0
warnings/errors), unit + access sanitizer, isolated kernel benchmarks,
full-model `loom-serve` speech tests on both targets (voices, upload,
streaming blocks, EOF, long text/over-limit, disconnect/cancel, UTF-8/
instructions), `loom-fetch` flow, TTFA p50/p95 on W7900, RTF, block cadence,
peak memory, warmup, human listening/bake-off notes on companion lines.

## Remaining limits

To be filled (initial known constraints: upstream-owned codec/LLM complexity;
ABI 3 takes/persistent performances deferred upstream; `x86:scalar` compiler
gap if still present).
