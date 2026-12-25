# Qwen3-TTS-12Hz in Loom

Scaffold for a source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
model package for the [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 12 Hz
family (0.6B/1.7B; Base, CustomVoice, VoiceDesign), the first port of
media-hub's quality-first TTS provider ladder (D19 / ADR-0006, `sw-tts-nlt.1`).

Implementation is in progress by the porting agent; this first commit is
license, provenance, and README scaffolding only.

## Model

- **Checkpoints (all Apache-2.0, ungated; pinned at tee-up 2026-12-25):**

  | HF repo | revision | size |
  | --- | --- | ---: |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | 4.52 GB |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | 4.52 GB |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | 4.54 GB |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | 2.50 GB |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `5d83992436eae1d760afd27aff78a71d676296fc` | 2.52 GB |
  | `Qwen/Qwen3-TTS-Tokenizer-12Hz` | `7dd38ad4e9bad454aae9cd937d0cd577604fe229` | 0.68 GB |

- **Variants:** CustomVoice (9 premium timbres + natural-language style/emotion
  instructions), VoiceDesign (voice designed from a text description), Base
  (3-second rapid voice clone from reference audio + transcript); 0.6B and
  1.7B sizes; 10 languages; `Qwen3-TTS-Tokenizer-12Hz` speech codec.
- **Output/service target:** 24 kHz mono PCM through the Loom **speech**
  service ABI 2 (`POST /v1/audio/speech` + `POST /v1/audio/voices` upload,
  streaming blocks), dual target `amdgpu://1` (`amdgpu:gfx11-generic`, W7900)
  and `--device=task` (`x86:avx2`) x86-64 CPU.
- **Weights/tokenizer:** not committed here; the card will reference the
  pinned Hugging Face origins and `loom-fetch`/local checkpoints.

Goal prompt and scope: `sources/media-hub/docs/goals/qwen3-tts-port.md`
(bead `sw-tts-nlt.1`, epic `sw-tts-nlt`).

## Layout (planned)

```text
model.json                       portable speech model card (to be added by port)
program/model/                   model/codec kernels and command programs
program/service/speech/          speech ABI 2 prepare/control/voice programs
motif/                           shared target-neutral helpers (if needed)
docs/porting-notes.md            checkpoint identity, numerical contract, validation
test/                            kernel unit checks, bake-off/smoke/boundary/bench
tools/                           checkpoint/tokenizer verification helpers
```

## Requirements

- Loom toolchain from `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`
  (C++ frontend facades, upstream draft PR #4256 / issue #4255); on the dev
  host the tip tools are in `/home/stella/workspace/venvs/hrx-serve/bin`.
- Verified Qwen3-TTS 12 Hz checkpoints/speech tokenizer at the pinned
  revisions (HF cache being populated by the human; archive/provenance to be
  completed per workspace policy; never commit weights).
- Loom-supported compute device: AMD Radeon PRO W7900 (`amdgpu://1` on the
  dev host, target `amdgpu:gfx11-generic`) or x86-64 CPU (`--device=task`,
  target `x86:avx2`).

## Status

Scaffold commit only. Numerical contract, `model.json`, kernels/codec,
speech ABI 2 programs, voice upload/cloning, bake-off/listening notes,
validation record (TTFA p50/p95, RTF, memory, block cadence), and handoff are
the porting agent's deliverables; see `docs/porting-notes.md` and the goal
prompt.

## Attribution and license

The model weights are distributed by the Qwen team under Apache-2.0. See
[`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).
