#!/usr/bin/env python3
"""V4 blind human listening packet for Qwen3-TTS-12Hz companion voices.

Generates WAVs, a blind manifest, an answer key, and a ratings template under
a git-ignored output directory. The lead/human listens blind and records
ratings; the script never self-certifies voice quality.
"""

import argparse
import hashlib
import json
import pathlib
import random
import struct
import time
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B"

LINES = {
    "quip": ("Oh, absolutely. Because that plan has never gone wrong before.",
             "Dry and sarcastic."),
    "banter": ("Nice try. I almost believed you for a second.",
               "Playful, teasing and a little smug."),
    "calm": ("Take a breath. You already know what you need to do next.",
             "Calm, warm and reassuring."),
    "excited": ("Wait, really? That's actually awesome!",
                "Excited, delighted and energetic."),
    "long": (
        "Okay, let's actually think this through instead of panicking. You "
        "have three things to do today, and somehow you have turned that into "
        "a nine-step crisis. First, open the document. Second, fix the two "
        "sentences you already know are wrong. Third, send it. That's it.",
        "Dry, sarcastic and conversational."),
}

CUSTOM_SPEAKERS = ["serena", "vivian", "uncle_fu", "ryan", "aiden",
                   "ono_anna", "sohee", "eric", "dylan"]

DESIGNS = {
    "design_dry_male": "A dry, deadpan, sarcastic male friend in his early thirties with a low, warm voice.",
    "design_warm_female": "A warm, dry, slightly sarcastic friend in her early thirties speaking at a relaxed conversational pace.",
    "design_expressive": "An expressive, bright young friend with a playful edge and lively energy.",
    "design_calm_male": "A calm, gentle, reassuring male friend with a soft rasp and measured pace.",
}


def post_json(url, payload, timeout=1800):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers)


def save_wav(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm)


def synthesize(url, model_id, text, voice, instructions, seed):
    payload = {
        "model": model_id,
        "input": text,
        "voice": voice,
        "seed": int(seed),
        "response_format": "pcm",
    }
    if instructions:
        payload["instructions"] = instructions
    status, raw, headers = post_json(url.rstrip("/") + "/v1/audio/speech", payload)
    if status != 200:
        raise RuntimeError(f"TTS HTTP {status}: {raw[:300]!r}")
    return raw, headers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom-url", default="http://127.0.0.1:18080")
    parser.add_argument("--voicedesign-url", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--pocket-url", default="")
    parser.add_argument("--pocket-model", default="kyutai/pocket-tts")
    parser.add_argument("--pocket-voice", default="alba")
    parser.add_argument("--out", default=str(ROOT / "scratch" / "bakeoff"))
    parser.add_argument("--blind-seed", type=int, default=20261224)
    parser.add_argument("--require-pocket", action="store_true")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    wav_dir = out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    requests = []
    # CustomVoice: all nine stock timbres on the same dry quip.
    for idx, speaker in enumerate(CUSTOM_SPEAKERS):
        text, instr = LINES["quip"]
        requests.append({
            "group": "custom-1.7b", "voice": speaker, "line": "quip",
            "text": text, "instructions": instr, "seed": 100 + idx,
            "url": args.custom_url, "model": TTS_MODEL,
            "settings": {"preset": "custom", "voice": speaker,
                         "instructions": instr, "seed": 100 + idx},
        })
    # Companion-persona line variety on two strong stock voices.
    for idx, (speaker, line) in enumerate([
            ("ryan", "banter"), ("ryan", "calm"), ("ryan", "excited"),
            ("ryan", "long"), ("serena", "banter"), ("serena", "calm"),
            ("serena", "excited")]):
        text, instr = LINES[line]
        requests.append({
            "group": "custom-1.7b", "voice": speaker, "line": line,
            "text": text, "instructions": instr, "seed": 200 + idx,
            "url": args.custom_url, "model": TTS_MODEL,
            "settings": {"preset": "custom", "voice": speaker,
                         "instructions": instr, "seed": 200 + idx},
        })
    # VoiceDesign descriptions.
    design_url = args.voicedesign_url or args.custom_url
    for idx, (name, desc) in enumerate(DESIGNS.items()):
        specs = [("quip", idx * 3 + 0)]
        if "dry" in name:
            specs += [("banter", idx * 3 + 1), ("long", idx * 3 + 2)]
        elif "warm" in name:
            specs += [("calm", idx * 3 + 1), ("excited", idx * 3 + 2)]
        elif "expressive" in name:
            specs += [("excited", idx * 3 + 1)]
        else:
            specs += [("calm", idx * 3 + 1)]
        for line, seed in specs:
            text, _ = LINES[line]
            requests.append({
                "group": "voicedesign-1.7b", "voice": "design",
                "voice_label": name, "line": line,
                "text": text, "instructions": desc, "seed": 300 + seed,
                "url": design_url, "model": TTS_MODEL,
                "settings": {"preset": "voicedesign", "voice": "design",
                             "voice_description": name,
                             "instructions": desc, "seed": 300 + seed},
            })
    # Base x-vector clone from the registered reference recording.
    if args.base_url:
        for idx, line in enumerate(["quip", "banter", "calm", "long"]):
            text, instr = LINES[line]
            requests.append({
                "group": "base-1.7b", "voice": "reference", "line": line,
                "text": text, "instructions": "", "seed": 400 + idx,
                "url": args.base_url, "model": TTS_MODEL,
                "settings": {"preset": "base", "voice": "reference",
                             "reference": "voice/base/reference.wav",
                             "mode": "x_vector_only (ABI 2 upload)",
                             "seed": 400 + idx},
            })
    # Current Pocket TTS bring-up baseline.
    if args.pocket_url:
        for idx, line in enumerate(["quip", "banter", "calm", "excited", "long"]):
            text, _ = LINES[line]
            requests.append({
                "group": "pocket-tts-baseline", "voice": args.pocket_voice,
                "line": line, "text": text, "instructions": "",
                "seed": 500 + idx, "url": args.pocket_url,
                "model": args.pocket_model,
                "settings": {"preset": "pocket-tts baseline",
                             "voice": args.pocket_voice,
                             "model": args.pocket_model},
            })
    elif args.require_pocket:
        raise SystemExit("--require-pocket requires --pocket-url")

    rng = random.Random(args.blind_seed)
    blind_ids = list(range(len(requests)))
    rng.shuffle(blind_ids)
    manifest = []
    answer_key = {}
    for request_index, req in enumerate(requests):
        blind_id = f"{blind_ids[request_index]:08x}"
        # Use 64-bit decimal seed accepted by the HTTP seed extension.
        raw, headers = synthesize(
            req["url"], req["model"], req["text"], req["voice"],
            req["instructions"], req["seed"])
        assert len(raw) > 0 and len(raw) % 2 == 0, (blind_id, len(raw))
        wav_path = wav_dir / f"{blind_id}.wav"
        save_wav(wav_path, raw)
        frames = len(raw) // 2
        samples = struct.unpack("<%dh" % frames, raw)
        peak = max(abs(v) for v in samples) if samples else 0
        entry = {
            "blind_id": blind_id, "wav": f"wav/{blind_id}.wav",
            "line": req["line"], "text": req["text"],
            "duration_s": round(frames / 24000.0, 3),
            "peak": peak, "sha256": hashlib.sha256(raw).hexdigest(),
        }
        manifest.append(entry)
        answer_key[blind_id] = {
            "group": req["group"],
            "voice": req.get("voice_label", req["voice"]),
            "wire_voice": req["voice"],
            "line": req["line"], "text": req["text"],
            "instructions": req["instructions"],
            "settings": req["settings"], "wav": entry["wav"],
            "duration_s": entry["duration_s"], "peak": peak,
        }
        print(f"{blind_id} {req['group']:24s} {req['voice']:20s} "
              f"{req['line']:7s} {frames/24000.0:5.2f}s peak {peak}", flush=True)

    (out / "manifest.json").write_text(json.dumps({
        "title": "Qwen3-TTS-12Hz companion voice bake-off",
        "model": TTS_MODEL,
        "instructions": "Listen in randomized order using manifest.json; record 1-5 ratings and pairwise preferences in listening_notes.md. Read answer_key.json only after rating.",
        "clips": manifest,
    }, indent=2) + "\n")
    (out / "answer_key.json").write_text(json.dumps(answer_key, indent=2) + "\n")
    notes = ["# Blind listening notes", "",
             "Rate each clip 1-5 (5 best) before opening `answer_key.json`.", "",
             "| Blind ID | Naturalness | Persona fit | Style adherence | Artifacts (5=clean) | Long stability | Notes |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for entry in manifest:
        notes.append(f"| {entry['blind_id']} |  |  |  |  |  |  |")
    notes += ["", "## Pairwise / overall preference", "",
              "1. Best companion voice overall (blind ID and why):",
              "2. Most natural timbre:",
              "3. Best dry/sarcastic banter:",
              "4. Best calm answer:",
              "5. Best excited/style adherence:",
              "6. Long-form stability / consistency:",
              "7. Any clicks, clipping, noise, robotic artifacts, truncation, or repeat loops:",
              "8. Recommended blind ID, exact speaker/voice-description/instruct/seed settings, and listener:", ""]
    (out / "listening_notes.md").write_text("\n".join(notes) + "\n")
    print(f"wrote {len(manifest)} clips to {out}")


if __name__ == "__main__":
    main()
