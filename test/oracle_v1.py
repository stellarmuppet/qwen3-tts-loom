#!/usr/bin/env python3
"""V1 development-time reference oracle for Qwen3-TTS-12Hz.

Run with the upstream oracle environment (torch CPU, transformers, qwen-tts
from QwenLM/Qwen3-TTS, librosa). It records/checks:
  * prompt/instruction tokenization (English, Chinese, punctuation/emoji);
  * talker prompt embeddings + prefill/decode greedy codes (near-tie margins);
  * codec waveform SNR/correlation/log-mel distance for fixed codes;
  * Base ECAPA-TDNN x-vector speaker embedding for a reference clip.

Optional --ours-dir points at arrays dumped from the dev debug harness
(ours_prompt.npy, ours_codes.npy, ours_wav.npy, ours_speaker.npy) to compute
parity metrics; otherwise it writes oracle arrays for later comparison.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT = "Hi there, you absolute muppet."
INSTRUCT = "Dry and sarcastic."
LANGUAGE = "English"
SPEAKER = "Ryan"
MAX_FRAMES = 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-tts", default=str(ROOT.parent.parent / "scratch" / "Qwen3-TTS"))
    parser.add_argument("--model", default="custom", choices=["custom", "design", "base"])
    parser.add_argument("--work", default=str(ROOT / "scratch" / "oracle-v1"))
    parser.add_argument("--ours-dir", default="")
    parser.add_argument("--ref-wav", default=str(ROOT / "voice" / "base" / "reference.wav"))
    parser.add_argument("--no-codec", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, args.qwen_tts)
    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(32)

    revisions = {
        "custom": ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "0c0e3051f131929182e2c023b9537f8b1c68adfe"),
        "design": ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "5ecdb67327fd37bb2e042aab12ff7391903235d3"),
        "base": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "fd4b254389122332181a7c3db7f27e918eec64e3"),
    }
    repo, rev = revisions[args.model]
    snap = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    assert snap.exists(), snap
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ours = pathlib.Path(args.ours_dir) if args.ours_dir else None

    tts = Qwen3TTSModel.from_pretrained(str(snap), dtype=torch.bfloat16,
                                        attn_implementation="eager")
    m = tts.model
    report = {"model": args.model, "checkpoint": str(snap)}

    # 1. Tokenizer exactness on fixed prompt templates and corpus strings.
    article = "The quick brown fox jumps over 13 lazy dogs — $42.50, 2026!"
    zh = "你好，今天过得怎么样？"
    emoji = "Café, naïve — 你好! 😅 Really?"
    tokenizer_rows = {}
    for label, text in [("article", article), ("chinese", zh), ("emoji", emoji)]:
        main_tokens = tts._tokenize_texts([tts._build_assistant_text(text)])[0][0].tolist()
        tokenizer_rows[label] = {
            "main": main_tokens,
            "instruct": tts._tokenize_texts([tts._build_instruct_text(INSTRUCT)])[0][0].tolist(),
        }
    report["tokenizer"] = tokenizer_rows
    print("tokenizer article ids:", tokenizer_rows["article"]["main"])
    print("tokenizer chinese ids:", tokenizer_rows["chinese"]["main"])

    # 2. Prompt embeddings, greedy codes, and logit margins.
    captured = {}
    raw_generate = m.talker.generate

    def wrapped_generate(*a, **kw):
        for key in ("inputs_embeds", "trailing_text_hidden", "tts_pad_embed"):
            if key in kw:
                captured[key] = kw[key].detach().float().cpu().numpy()
        return raw_generate(*a, **kw)

    talker_logits = []
    predictor_logits = []
    h_talk = m.talker.codec_head.register_forward_hook(
        lambda mod, inputs, out: talker_logits.append(
            out[0, -1].float().detach().cpu().numpy().copy()))
    pred_hooks = []
    for idx, lm in enumerate(m.talker.code_predictor.lm_head):
        def make_hook(i):
            def hook(mod, inputs, out):
                predictor_logits.append(
                    (i, out[0, -1].float().detach().cpu().numpy().copy()))
            return hook
        pred_hooks.append(lm.register_forward_hook(make_hook(idx)))
    m.talker.generate = wrapped_generate

    if args.model == "base":
        ref_audio, sr = None, 24000
        import wave
        with wave.open(args.ref_wav, "rb") as wf:
            assert wf.getframerate() == 24000 and wf.getnchannels() == 1
            pcm = wf.readframes(wf.getnframes())
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        spk = m.extract_speaker_embedding(audio=audio, sr=24000)
        speaker_np = spk.float().cpu().numpy().copy()
        np.save(work / "oracle_speaker.npy", speaker_np)
        report["speaker_embedding"] = {
            "shape": list(speaker_np.shape),
            "rms": float(np.sqrt(np.mean(speaker_np ** 2))),
            "max_abs": float(np.max(np.abs(speaker_np))),
        }
        if ours and (ours / "ours_speaker.npy").exists():
            got = np.load(ours / "ours_speaker.npy").astype(np.float32).reshape(-1)
            ref = speaker_np.reshape(-1)
            if len(got) == len(ref):
                diff = got - ref
                report["speaker_embedding"]["parity"] = {
                    "max_abs": float(np.max(np.abs(diff))),
                    "rmse": float(np.sqrt(np.mean(diff ** 2))),
                    "corr": float(np.corrcoef(got, ref)[0, 1]),
                }
        voice_prompt = {
            "ref_code": [None],
            "ref_spk_embedding": [spk],
            "x_vector_only_mode": [True],
            "icl_mode": [False],
        }
        codes, _ = m.generate(
            input_ids=tts._tokenize_texts([tts._build_assistant_text(TEXT)]),
            voice_clone_prompt=voice_prompt,
            languages=["English"],
            non_streaming_mode=True,
            max_new_tokens=MAX_FRAMES, do_sample=False,
            subtalker_dosample=False, repetition_penalty=1.05)
    else:
        instruct_ids = None if args.model == "design" else tts._tokenize_texts([tts._build_instruct_text(INSTRUCT)])
        if args.model == "design":
            instruct_ids = tts._tokenize_texts([tts._build_instruct_text(
                "A warm, dry, slightly sarcastic friend in her early thirties.")])
        codes, _ = m.generate(
            input_ids=tts._tokenize_texts([tts._build_assistant_text(TEXT)]),
            instruct_ids=[instruct_ids[0]],
            languages=[LANGUAGE],
            speakers=[None if args.model == "design" else SPEAKER],
            max_new_tokens=MAX_FRAMES, do_sample=False,
            subtalker_dosample=False, repetition_penalty=1.05,
            non_streaming_mode=True)

    h_talk.remove()
    for hook in pred_hooks:
        hook.remove()
    m.talker.generate = raw_generate
    codes_np = codes[0].to(torch.int64).cpu().numpy()
    np.save(work / "oracle_codes.npy", codes_np)
    prompt = captured.get("inputs_embeds")
    if prompt is not None:
        prompt = prompt.reshape(-1, prompt.shape[-1])
        np.save(work / "oracle_prompt.npy", prompt)
        report["prompt_embeddings"] = {
            "shape": list(prompt.shape),
            "rms": float(np.sqrt(np.mean(prompt ** 2))),
        }
        if ours and (ours / "ours_prompt.npy").exists():
            got = np.load(ours / "ours_prompt.npy").astype(np.float32).reshape(prompt.shape)
            diff = got - prompt
            report["prompt_embeddings"]["parity"] = {
                "max_abs": float(np.max(np.abs(diff))),
                "rmse": float(np.sqrt(np.mean(diff ** 2))),
                "corr": float(np.corrcoef(got.reshape(-1), prompt.reshape(-1))[0, 1]),
            }
    report["codes"] = codes_np.tolist()

    def margins(logits):
        top = np.argsort(logits)[-2:][::-1]
        return int(top[0]), float(logits[top[0]] - logits[top[1]])

    report["talker_top_margins"] = [margins(x) for x in talker_logits[:6]]
    report["predictor_top_margins"] = []
    for index, logits in predictor_logits[:6]:
        top = np.argsort(logits)[-2:][::-1]
        report["predictor_top_margins"].append({
            "step": index, "top": int(top[0]),
            "margin": float(logits[top[0]] - logits[top[1]]),
        })
    if ours and (ours / "ours_codes.npy").exists():
        got = np.load(ours / "ours_codes.npy").astype(np.int64)
        n = min(len(got), len(codes_np))
        matches = [bool(np.array_equal(got[i], codes_np[i])) for i in range(n)]
        first_diff = next((i for i, ok in enumerate(matches) if not ok), None)
        report["code_parity"] = {
            "frames_compared": n,
            "matching_prefix": 0 if first_diff is None else first_diff,
            "matching_frames": int(sum(matches)),
            "first_divergence": first_diff,
        }
    print("codes shape", codes_np.shape, "first row", codes_np[0].tolist()[:4])
    print("talker top margins (top, margin):", report["talker_top_margins"])

    # 3. Codec decoder waveform reference and optional parity metrics.
    if not args.no_codec:
        wavs, fs = m.speech_tokenizer.decode([{"audio_codes": codes[0]}])
        ref_wav = wavs[0].astype(np.float32)
        np.save(work / "oracle_wav.npy", ref_wav)
        report["wav"] = {
            "sample_rate": int(fs), "samples": int(len(ref_wav)),
            "peak": float(np.max(np.abs(ref_wav))),
            "rms": float(np.sqrt(np.mean(ref_wav ** 2))),
        }
        if ours and (ours / "ours_wav.npy").exists():
            got = np.load(ours / "ours_wav.npy").astype(np.float32)
            n = min(len(got), len(ref_wav))
            a = got[:n]
            b = ref_wav[:n]
            signal = float(np.sum(b * b))
            noise = float(np.sum((a - b) ** 2))
            metrics = {
                "samples_compared": n,
                "snr_db": float(10.0 * np.log10(signal / max(noise, 1e-30))),
                "corr": float(np.corrcoef(a, b)[0, 1]),
                "max_abs": float(np.max(np.abs(a - b))),
                "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
            }
            try:
                import librosa
                ma = librosa.feature.melspectrogram(
                    y=b, sr=fs, n_fft=1024, hop_length=256,
                    n_mels=128, fmin=0, fmax=12000, power=1.0)
                mb = librosa.feature.melspectrogram(
                    y=a, sr=fs, n_fft=1024, hop_length=256,
                    n_mels=128, fmin=0, fmax=12000, power=1.0)
                la = np.log(np.clip(ma, 1e-5, None))
                lb = np.log(np.clip(mb, 1e-5, None))
                metrics["logmel_l1"] = float(np.mean(np.abs(la - lb)))
                metrics["logmel_rmse"] = float(np.sqrt(np.mean((la - lb) ** 2)))
            except Exception as exc:
                metrics["logmel_error"] = str(exc)
            report["wav"]["parity"] = metrics
            print("codec parity:", json.dumps(metrics))

    (work / "oracle_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", work / "oracle_report.json")


if __name__ == "__main__":
    main()
