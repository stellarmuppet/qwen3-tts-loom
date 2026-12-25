# Qwen3-TTS-12Hz in Loom

A source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
speech model package for the [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)
12 Hz family, targeting both an AMD Radeon PRO W7900 (`amdgpu://1`,
`amdgpu:gfx11-generic`) and x86-64 CPU (`--device=task`, `x86:avx2`). The
package implements the Loom **speech service ABI 2** (`POST /v1/audio/speech`,
`POST /v1/audio/voices`, streaming PCM blocks) without a PyTorch/ROCm serving
stack in the middle.

## Model and variants

- **Checkpoints (all Apache-2.0, ungated, archived read-only under /archive):**

  | HF repo | revision | role |
  | --- | --- | --- |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `0c0e3051f131929182e2c023b9537f8b1c68adfe` | CustomVoice variant |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | `5ecdb67327fd37bb2e042aab12ff7391903235d3` | VoiceDesign variant |
  | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `fd4b254389122332181a7c3db7f27e918eec64e3` | Base clone variant |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `85e237c12c027371202489a0ec509ded67b5e4b5` | archived, not yet ported |
  | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | `5d83992436eae1d760afd27aff78a71d676296fc` | archived, not yet ported |
  | `Qwen/Qwen3-TTS-Tokenizer-12Hz` | `7dd38ad4e9bad454aae9cd937d0cd577604fe229` | codec reference |

- **Card variants / presets (1.7B, BF16 native weights):**
  - `custom-1.7b` / preset `custom` — CustomVoice; 9 stock timbres plus
    `vivian-zh` and `ryan-zh` bilingual English/Chinese IDs, optional
    `instructions` for style/emotion. Voices: `serena`, `vivian`, `uncle_fu`,
    `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`, `vivian-zh`,
    `ryan-zh`.
  - `voicedesign-1.7b` / preset `voicedesign` — VoiceDesign; voice and style
    come from `instructions` (required). Voices: `design`, `design-zh`.
  - `base-1.7b` / preset `base` — Base; ABI 2 reference-audio uploads run the
    ECAPA-TDNN speaker encoder for x-vector voice cloning. Card voice
    `reference` is prepared on load; additional voices register with
    `POST /v1/audio/voices`. The ABI 2 upload carries audio only, so this port
    implements `x_vector_only_mode` (no reference transcript / ICL path); see
    limits below.
- **Output / service:** 24 kHz mono signed PCM16 through speech ABI 2,
  streaming blocks (first 8 frames = 0.64 s, then 16-frame chunks = 1.28 s),
  deterministic greedy test mode (`seed = 0xFFFFFFFFFFFFFFFF`), seeded
  sampling otherwise (Philox counter RNG), and `speed = 1` only.
- **Tokenizer asset:** `tokenizer.json` from the publisher's converted sibling
  `Qwen/Qwen3-ASR-1.7B-hf` @ `bcd2b5b7f32b480ab5790554cfa8347f246a14f3`
  (vocab/merges byte-identical to the TTS tokenizer for all TTS prompt
  templates; only unused ASR-specific tokens differ). Never committed.

## Layout

```text
model.json                       speech ABI 2 model card (origins, variants, presets, voices)
program/model/                   C++/Loom kernels and command programs
  base.cxx                       Base log-mel front end + ECAPA-TDNN speaker encoder
  codec.cxx                      F32 speech-tokenizer decoder (RVQ, transformer, ConvNeXt, SnakeBeta)
  talker.cxx / linear.cxx        BF16 Qwen3 transformer/attention/RMSNorm/RoPE/SwiGLU/linear
  prefill.cxx                    prompt embedding assembly, predictor glue, codec embedding sum, sampling
  commands.cxx                   5 command stages: prefill, predictor, talker, decode, upload
  config.cxx / weights.loom      variant config defaults and checkpoint policy
program/service/speech/          ABI 2 prepare/control/voice programs
voice/custom/*.wav               one-sample stock-voice tags
voice/design/*.wav               one-sample VoiceDesign tags
voice/base/reference.wav         clean reference clip for the Base preset (model-generated fixture)
test/                            smoke, boundary, ASR-loop, bake-off, bench, oracle, unit checks
docs/porting-notes.md            numerical contract, design notes, dated validation record
tools/                           checkpoint/tokenizer verification helpers
```

## Requirements

- Loom tooling from `stellarmuppet/hrx-system` `main` @ `ad1e21cf40` (C++
  frontend + command programs). On this dev host the tip tools are in
  `/home/stella/workspace/venvs/hrx-serve/bin`.
- Verified Qwen3-TTS 12 Hz checkpoints at the pinned revisions (HF cache or
  `/archive` copy; never commit weights). For direct local serving place
  symlinks/copies next to `model.json` as git-ignored paths:
  `parameter/model.safetensors`, `parameter/speech_tokenizer.safetensors`,
  and `tokenizer.json`. Select the checkpoint matching the chosen preset
  (CustomVoice / VoiceDesign / Base).
- A Loom-supported device: AMD Radeon PRO W7900 (`amdgpu://1` in the workspace
  under the exclusive `gpu-lock`) or x86-64 CPU (`--device=task`,
  `--pool_backing=fixed`). `x86:scalar` currently hits the same
  `LOWERING/034` math-policy compiler gap accepted for Qwen3-ASR.

## Serving

```sh
BIN=/home/stella/workspace/venvs/hrx-serve/bin
cd /home/stella/media-hub-ws/sources/qwen3-tts-loom

# GPU (W7900, GPU 1 only; wrap the lifecycle in gpu-lock when working in the workspace)
"$BIN/loom-serve" --device=amdgpu://1 --pool_backing=elastic \
  --memory_bytes=10gib --workers=8 --model=model.json --preset=custom \
  --listen=127.0.0.1:18080

# CPU
"$BIN/loom-serve" --device=task --pool_backing=fixed --workers=8 \
  --model=model.json --preset=custom --listen=127.0.0.1:18081
```

Synthesize (24 kHz mono PCM16):

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B","input":"Oh, absolutely. Because that plan has never gone wrong before.","voice":"ryan","instructions":"Dry and sarcastic.","seed":18446744073709551615,"response_format":"pcm"}' \
  --output reply.pcm
```

Upload a Base reference voice (the same path the card uses on load):

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/voices \
  -F model=Qwen/Qwen3-TTS-12Hz-1.7B -F id=friend \
  -F 'file=@voice/base/reference.wav;type=audio/wav'
curl --fail-with-body http://127.0.0.1:18080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-TTS-12Hz-1.7B","input":"Nice try.","voice":"friend","response_format":"pcm"}' \
  --output clone.pcm
```

`loom-fetch model.json --preset=custom --output=./installed` materializes a
relocatable card with the pinned HF weights/tokenizer and card voices; the
materialized card serves with `loom-serve --model=./installed/model.json
--preset=custom` (verified with `--materialize=share` on GPU 1: 27 files,
smoke pass, deterministic same-seed PCM).

### Recommended companion voice settings (provisional)

Pending the human V4 blind listening rating, the ASR/intelligibility and
listening-packet defaults are:

- **Dry, sarcastic banter:** preset `custom` (CustomVoice), voice `ryan`,
  `instructions: "Dry and sarcastic."`, `seed: 0` (deterministic;
  `18446744073709551615` selects greedy test mode).
- **Warmer/teasing banter:** preset `custom`, voice `serena`,
  `instructions: "Playful, teasing and a little smug."`.
- **Fresh non-stock timbre:** preset `voicedesign`, voice `design`,
  `instructions: "A dry, deadpan, sarcastic middle-aged man with a low voice."`
  (or a warm female description; instructions are required for VoiceDesign).
- **Base clone:** preset `base`, card voice `reference` or an uploaded voice
  registered via `POST /v1/audio/voices` (x-vector only, no reference text).

The 35-clip blind bake-off packet (all 9 CustomVoice timbres, voice-design
descriptions, Base clone, Pocket TTS baseline) and rating template are in
`scratch/bakeoff/`; record final human ratings and chosen settings in
`scratch/bakeoff/listening_notes.md`.

## Tests and validation

On the dev host run with tip tools (use the workspace `gpu-lock` for GPU
runs; CPU runs do not take the lock):

```sh
BIN=/home/stella/workspace/venvs/hrx-serve/bin
python3 test/run_compile_reports.py --loom-bin-dir=$BIN
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=task
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=amdgpu://1 --sanitizer=access
gpu-lock run --owner tts-port1 --bead sw-tts-nlt.1 --mode benchmark -- \
  python3 test/run_loom_bench.py --loom-bin-dir=$BIN \
  --device=amdgpu://1 --measure=dispatch_complete --batch-size=32 \
  --max-batches=50 --output=scratch/bench_kernels.json

python3 test/smoke_tts.py --url http://127.0.0.1:18080 --preset custom
python3 test/tts_boundary.py --url http://127.0.0.1:18080 --preset custom --long
python3 test/run_asr_loop.py --manifest test/tts_cases.json \
  --custom-url http://127.0.0.1:18080 \
  --voicedesign-url http://127.0.0.1:18082 \
  --base-url http://127.0.0.1:18083 \
  --asr-url http://127.0.0.1:18084 --tag gpu
python3 test/bench_tts.py --url http://127.0.0.1:18080 \
  --warm-repeats 5 --json-out bench_gpu.json
python3 test/bakeoff_tts.py --custom-url ... --voicedesign-url ... \
  --base-url ... --pocket-url ... --out scratch/bakeoff
```

V1 reference-oracle scripts: `test/oracle_v1.py` (development-only upstream
oracle environment) plus the per-stage measurements recorded in
[`docs/porting-notes.md`](docs/porting-notes.md).

## Status and known limits

Validation evidence (V1–V5) is recorded in
[`docs/porting-notes.md`](docs/porting-notes.md). Summary: V1 tokenizer exact,
codec 76.01 dB SNR, Base x-vector corr 0.999998; V2 compile 325/325 reports
PASS (159 kernel roots), isolated kernel bench 16/16, CPU+GPU unit/sanitizer
4/4, smoke+boundary all variants, materialized `loom-fetch` card serves; V3 GPU
28-case ASR loop-back clean WER 0.0, stressed 0.0106, Chinese CER 0.0,
numbers/names review set 0.2281 (documented BF16 near-tie/pronunciation lines),
CPU subset 4/4 normalized transcript parity at WER 0.0; V4 35-clip blind packet
generated including Pocket TTS baseline; V5 GPU TTFA p50 289–299 ms, RTF
0.525/0.529/0.551 short/medium/long after optimization pass 3 (`sw-tts-nlt.2.3`
tiled F32 conv/linear kernels; pass-2 0.772/0.786/0.819; baseline
1.383/1.789/2.388; bit-exact PCM), CPU spot checks bit-exact (pass-1 RTF 15–16,
baseline 20–26). Known limits:

- **Base ICL / reference transcript:** speech ABI 2 voice upload supplies only
  audio; Base therefore runs `x_vector_only_mode` (speaker embedding only, no
  reference-text ICL track). The model card notes cloning quality is somewhat
  lower in this mode; transcript-conditioned ICL would require an upload
  transcript channel/ABI extension.
- **0.6B variants:** checkpoints are archived; only the 1.7B family is
  implemented in v0.
- **`x86:scalar`:** blocked by the accepted `LOWERING/034` target math-policy
  gap (same as Qwen3-ASR); `x86:avx2` is the CPU target.
- **Greedy oracle near-ties:** BF16 accumulation-order differences stay within
  documented tolerances; exact greedy token equality holds over the matching
  prefix and every divergence is recorded with logit margins in the porting
  notes.
- **Base upload audio preprocessing:** 24 kHz mono avoids resampling; other
  rates/channels are mixed and linearly resampled on the CPU upload path
  (0.085–20 s), which is an approximation relative to librosa's resampler.
- **Human bake-off (V4):** the packet and notes template are generated for
  lead/human listening; the porting agent does not self-certify voice quality.
  Pocket TTS remains the bring-up baseline until the human chooses.

## Attribution and license

Model weights and reference code are distributed by the Qwen team under
Apache-2.0. Adapted Loom kernel patterns follow the workspace precedents
(`qwen3-asr-loom`, `qwen3-coder-next`, `hrx-library`). See [`NOTICE`](NOTICE)
and [`LICENSE`](LICENSE).
