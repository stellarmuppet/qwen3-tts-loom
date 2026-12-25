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

## Benchmarks

These are informal client-side sanity numbers from the development workstation
**as-is** — the headless compute AMD Radeon Pro W7900 (`amdgpu://1`) running
under a self-imposed **204 W board power cap** (intentional, for stability
under sustained load). They are not a claim about what an uncapped card or a
different host can do.

### Test workstation

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads, single socket)
- **Motherboard:** Gigabyte TRX40 AORUS MASTER (BIOS F7, 2022-09-07)
- **RAM:** 128 GiB DDR4 (8 × 16 GiB dual-rank DIMMs, 2133 MT/s)
- **GPUs:** 2 × AMD Radeon Pro W7900, 48 GB GDDR6 each; `0000:4c:00.0`
  (`amdgpu://1`) is the headless compute card, `0000:23:00.0` is the display
  card
- **OS:** Fedora Linux 45 (KDE Plasma), kernel `7.3.9-300.fc45.x86_64`
- **GPU runtime config:** 204 W board-power cap per card, runtime PM disabled;
  weights served from the verified local checkpoint copy
- **Toolchain:** `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`, staged
  tools in `/home/stella/workspace/venvs/hrx-serve/bin`; package commit
  `7e5977c` (post optimization pass 3); native BF16 talker/predictor and
  native F32 speech-tokenizer decoder (no quantization)

### Serving latency and RTF

Measured with `test/bench_tts.py --preset custom --warm-repeats 5 --cold`
(short/medium) and `--cases long --warm-repeats 1 --cold` (long), with the
server running

```sh
loom-serve --device=amdgpu://1 --pool_backing=elastic --memory_bytes=10gib \
  --workers=8 --model=model.json --preset=custom --listen=127.0.0.1:18080
```

at concurrency 1. `cold` is the first request on a fresh model (includes
weight activation); `warm` is measured over 5 repeats on short/medium (1
repeat on long). TTFA is client wall time from request start to the first
audio chunk (8 tokenizer frames = 0.64 s of audio); subsequent chunks are 16
frames = 1.28 s. RTF = total wall time / output audio duration. Inputs are the
fixed lines in `test/bench_tts.py` (short: 11-word dry sarcastic quip, Ryan;
medium: 21-word playful banter, Serena; long: 42-word dry conversational
reply, Ryan; seed 0). The long-run steady chunk interval is ~0.65–0.69 s per
1.28 s chunk (final partial chunk 0.51 s).

| Case | Audio | Cold TTFA | Warm TTFA p50 / p95 | Cold total | Warm total p50 | Warm RTF p50 | Baseline RTF p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 5.28 s | 279.0 ms | 288.7 / 289.5 ms | 2.75 s | 2.77 s | **0.525** | 1.383 |
| medium | 8.08 s | 291.1 ms | 290.9 / 292.1 ms | 4.28 s | 4.28 s | **0.529** | 1.789 |
| long | 21.92 s | 294.7 ms | 298.5 / 298.5 ms | 12.07 s | 12.07 s | **0.551** | 2.388 |

TTFA meets the hub's ≤500 ms p50 / ≤900 ms p95 budget on all three inputs.
The optimization passes (compact streaming decoder context, codec/talker
fusions, and tiled F32 conv/linear kernels) improved RTF from
1.383/1.789/2.388 to 0.525/0.529/0.551 while keeping bit-exact PCM (28/28 V3
WAVs) and reducing TTFA by ~70–74 ms from the pass-2 state. Pooled primary
parameters reserve/commit `4,289,605,632` B (~4.0 GiB) for the 1.7B
CustomVoice card; the decoder's three compact scratch banks are ~57.5 MB
total.

### CPU reference

CPU serving uses
`loom-serve --device=task --pool_backing=fixed --workers=8 --model=model.json
--preset=custom`; it is correctness/reference-oriented, not real-time, and
keeps the portable scalar fallback for the tiled kernels (the tiled wave32
path is gated on `lanes == 32`). Bit-exact CPU spot checks after pass 3:
`quip_08` 59.27 s for 3.92 s audio (**RTF 15.12**) and `zh_02` 55.07 s for
3.52 s audio (**RTF 15.65**); the pre-optimization V3 CPU subset was RTF
20.13–26.44. CPU compile/unit tests pass (`x86:avx2`); `x86:scalar` is
blocked by the accepted `LOWERING/034` target math-policy gap.

### Isolated kernel benchmarks

Idle-GPU `dispatch_complete` numbers from `test/run_loom_bench.py
--measure=dispatch_complete --batch-size=32 --max-batches=50` (median of the
per-operation host completion time; 16/16 correctness checks passed, 0 spills,
0 warnings; `scratch/bench_kernels_opt3_e.json`):

| Kernel | Workload | p50 | p90 | VGPR / SGPR | Code | Occupancy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen_tts_dec_rmsnorm` | 768 tokens × 2048 | 8.0 µs | 10.5 µs | 39 / 28 | 1904 B | 100% |
| `qwen_tts_lin_q` | 768 × 2048→2048 | 373.3 µs | 377.0 µs | 72 / 34 | 5112 B | 75% |
| `qwen_tts_lin_gate` | 768 × 2048→6144 | 834.8 µs | 843.1 µs | 72 / 36 | 5180 B | 75% |
| `qwen_tts_lin_down` | 768 × 6144→2048 residual | 1140.2 µs | 1162.9 µs | 72 / 38 | 6628 B | 75% |
| `qwen_tts_lin_codec_head` | 1 × 2048→3072 | 8.6 µs | 9.9 µs | 72 / 36 | 5180 B | 75% |
| `tts_codec_q` | 88 × 512→1024 F32 tiled4 | 27.7 µs | 28.5 µs | 40 / 26 | 1112 B | 100% |
| `tts_codec_swiglu` | 88 × 1024 F32 | 2.3 µs | 2.4 µs | 10 / 16 | 256 B | 100% |
| `tts_codec_layernorm` | 104 × 1024 F32 (compact 26×4) | 14.6 µs | 14.7 µs | 9 / 16 | 476 B | 100% |
| `tts_codec_in_proj` | 88 × 1024→512 F32 tiled4 | 26.3 µs | 27.4 µs | 40 / 28 | 1092 B | 100% |
| `tts_codec_b1_r_d1_c1_snake` | 832 × 768 conv7+Snake F32 tiled | 3293.7 µs | 3314.0 µs | 20 / 38 | 2312 B | 43% |
| `tts_codec_b1_r_c2_add` | 832 × 768 conv1+resadd F32 tiled | 984.5 µs | 992.3 µs | 20 / 28 | 1232 B | 68% |
| `tts_codec_b2_r_d1_c1_snake` | 4160 × 384 conv7+Snake F32 tiled | 3610.2 µs | 3619.7 µs | 20 / 38 | 2312 B | 43% |
| `qwen_tts_lin_talker_gateup` | 1 × 2048→2×6144 BF16 fused | 27.2 µs | 28.6 µs | 27 / 24 | 1124 B | 100% |
| `tts_codec_cn_pw1` | 104 × 1024→4096 F32 tiled4 | 320.2 µs | 352.2 µs | 44 / 28 | 2008 B | 100% |
| `tts_codec_cn_pw2_add` | 104 × 4096→1024 add F32 tiled4 | 259.8 µs | 285.4 µs | 40 / 32 | 1300 B | 100% |
| `tts_codec_b4_r_c2_add` | 49920 × 96 conv1+resadd F32 tiled | 964.1 µs | 982.0 µs | 20 / 28 | 1184 B | 68% |

These are single-dispatch microbenchmarks, not serving numbers. Weights and
input tiles are cache-resident in the repeated-dispatch benchmark, whereas
serving reads per-layer weights from HBM. The tiled F32 kernels gave 2.8–7.7×
isolated speedups over the scalar versions while preserving exact PCM; Conv7
occupancy is LDS-limited at 43% (4.4 KB LDS/workgroup), leaving optional
second-pass tile/register-blocking headroom. Talker/predictor projections
remain launch-light in isolation.

**Caveats:** the serving set is three fixed lines at seed 0, not a broad
corpus; cold numbers are a single fresh-model request; long uses one warm
repeat. TTFA measures time to the first 0.64 s audio block, not full synthesis
time. The F32 decoder preserves native checkpoint precision and bit-exact
output relative to the pre-optimization port (76.01 dB SNR against the native
F32 reference oracle in V1); no quantization is used. V3 ASR loop-back and V4
human listening are separate from these performance numbers; the 35-clip
blind bake-off packet and notes are in `scratch/bakeoff/`. The 0.6B variants
are archived but not implemented, and no Vulkan path is claimed for this
package. Numbers are from the specific host and 204 W GPU cap above; expect
different absolute latencies on other hardware, and CPU timings use the
portable scalar fallback.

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

## Generated with

The port, optimization passes, validation runs, benchmarks, and documentation
for this session were generated with **DeepSeek V4.1 Flash 1214**
(`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the OpenRouter dashboard
reports the token cost of this session as **$1.33**.

## Attribution and license

Model weights and reference code are distributed by the Qwen team under
Apache-2.0. Adapted Loom kernel patterns follow the workspace precedents
(`qwen3-asr-loom`, `qwen3-coder-next`, `hrx-library`). See [`NOTICE`](NOTICE)
and [`LICENSE`](LICENSE).
