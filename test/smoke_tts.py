#!/usr/bin/env python3
"""Stdlib-only smoke test for the Qwen3-TTS-12Hz speech server.

Checks model/status metadata, deterministic seeded synthesis, PCM16 geometry
and output-file contract, multilingual input, the loaded variant's voice path,
and (for Base) ABI 2 reference-audio upload/reuse/removal.
"""

import argparse
import io
import json
import math
import pathlib
import struct
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B"


def post(url, body, content_type, timeout=900):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def post_json(url, value):
    status, headers, raw = post(
        url, json.dumps(value).encode("utf-8"), "application/json")
    return status, headers, raw


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def multipart(fields, files):
    boundary = "----qwen3tts-smoke-boundary"
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        out.write(str(value).encode("utf-8"))
        out.write(b"\r\n")
    for name, (filename, data, content_type) in files.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'.encode())
        out.write(f"Content-Type: {content_type}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def synthesize(url, text, voice, instructions="", seed=18446744073709551615):
    payload = {
        "model": MODEL,
        "input": text,
        "voice": voice,
        "seed": seed,
        "response_format": "pcm",
    }
    if instructions:
        payload["instructions"] = instructions
    status, headers, raw = post_json(url + "/v1/audio/speech", payload)
    return status, headers, raw


def check_pcm(label, headers, raw):
    assert len(raw) > 0 and len(raw) % 2 == 0, (label, len(raw))
    samples = struct.unpack("<%dh" % (len(raw) // 2), raw)
    peak = max(abs(v) for v in samples)
    mean = sum(samples) / len(samples)
    clipped = sum(1 for v in samples if v in (-32768, 32767))
    # -1 dBFS ceiling for a normalized s16 waveform.
    ceiling = int(32767 * 10 ** (-1 / 20))
    assert 0 < peak <= ceiling, (label, "peak", peak, ceiling)
    assert clipped == 0, (label, "clipped", clipped)
    assert abs(mean) <= max(8.0, peak * 0.01), (label, "DC", mean, peak)
    threshold = max(16, int(peak * 0.01))
    first = next((i for i, v in enumerate(samples) if abs(v) > threshold), -1)
    last = next((i for i in range(len(samples) - 1, -1, -1)
                 if abs(samples[i]) > threshold), -1)
    assert first >= 0 and last >= first, (label, "silent output")
    duration = len(samples) / 24000.0
    print(f"PASS {label}: {len(samples)} frames ({duration:.2f} s), "
          f"peak {peak}/32767, mean {mean:.2f}, "
          f"lead {first / 24:.1f} ms, tail {(len(samples) - 1 - last) / 24:.1f} ms")
    return samples, duration


def audio_headers_check(headers, label):
    content_type = ""
    for key, value in headers.items():
        if key.lower() == "content-type":
            content_type = value
    assert "audio/pcm" in content_type, (label, content_type)
    assert "rate=24000" in content_type and "channels=1" in content_type, (
        label, content_type)


def save_wav(path, raw):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--preset", choices=["custom", "voicedesign", "base"],
                        default="custom")
    parser.add_argument("--ref-wav", default=str(ROOT / "voice" / "base" / "reference.wav"))
    parser.add_argument("--wav-out", default="")
    parser.add_argument("--quick", action="store_true",
                        help="skip the non-English line on CPU runs")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    status = get_json(url + "/v1/models")
    models = status.get("data", status if isinstance(status, list) else [])
    entry = next((m for m in models if m.get("id") == MODEL), None)
    assert entry is not None, models
    loom = entry.get("loom", {})
    assert loom.get("kind") == "speech", loom
    assert loom.get("registration") == "ready", loom
    status = get_json(url + "/v1/status")
    entries = status.get("data", [])
    model_entry = next((e for e in entries if e.get("id") == MODEL), entries[0])
    model_loom = model_entry.get("loom", {})
    assert model_loom.get("registration") == "ready", model_loom
    # Parameter activation is lazy on the first request for elastic GPU pools;
    # accept idle/preparing here and require ready after the first synthesis.
    print(f"PASS model metadata ({args.preset}): kind=speech registration=ready")

    if args.preset == "custom":
        status, headers, raw = synthesize(
            url, "Hi there, you absolute muppet.", "ryan",
            "Dry and sarcastic.")
        assert status == 200, (status, raw[:300])
        audio_headers_check(headers, "custom")
        check_pcm("custom ryan", headers, raw)
        if args.wav_out:
            save_wav(args.wav_out, raw)

        status, _, raw2 = synthesize(
            url, "Hi there, you absolute muppet.", "ryan",
            "Dry and sarcastic.")
        assert status == 200, (status, raw2[:300])
        assert raw2 == raw, "same-seed synthesis was not bit-identical"
        print("PASS deterministic seeded PCM (same seed bit-identical)")

        if not args.quick:
            status, headers, raw_zh = synthesize(url, "你好，今天过得怎么样？", "vivian-zh")
            assert status == 200, (status, raw_zh[:300])
            audio_headers_check(headers, "custom-zh")
            check_pcm("custom vivian-zh", headers, raw_zh)

    elif args.preset == "voicedesign":
        status, headers, raw = synthesize(
            url, "Yeah, sure, that'll definitely work.", "design",
            "A warm, dry, slightly sarcastic friend in his early thirties.")
        assert status == 200, (status, raw[:300])
        audio_headers_check(headers, "voicedesign")
        check_pcm("voicedesign design", headers, raw)
        if args.wav_out:
            save_wav(args.wav_out, raw)
        status, _, raw2 = synthesize(
            url, "Yeah, sure, that'll definitely work.", "design",
            "A warm, dry, slightly sarcastic friend in his early thirties.")
        assert status == 200 and raw2 == raw, "VoiceDesign determinism failed"
        print("PASS deterministic seeded PCM (same seed bit-identical)")

        status, _, bad = synthesize(url, "Hello.", "design", "")
        assert status == 400, (status, bad[:300])
        print("PASS VoiceDesign requires instructions")

    else:
        status, headers, raw = synthesize(
            url, "Yeah, sure, that'll definitely work.", "reference")
        assert status == 200, (status, raw[:300])
        audio_headers_check(headers, "base-reference")
        check_pcm("base reference", headers, raw)
        if args.wav_out:
            save_wav(args.wav_out, raw)
        status, _, raw2 = synthesize(
            url, "Yeah, sure, that'll definitely work.", "reference")
        assert status == 200 and raw2 == raw, "Base determinism failed"
        print("PASS deterministic seeded PCM (same seed bit-identical)")

        # Upload a second reference recording and synthesize with it.
        wav_bytes = pathlib.Path(args.ref_wav).read_bytes()
        body, content_type = multipart(
            {"model": MODEL, "id": "smokeclone"},
            {"file": ("reference.wav", wav_bytes, "audio/wav")})
        status, _, uploaded = post(url + "/v1/audio/voices", body, content_type)
        assert status == 200, (status, uploaded[:300])
        assert json.loads(uploaded)["id"] == "smokeclone", uploaded
        status, headers, cloned = synthesize(url, "Yeah, sure.", "smokeclone",
                                             seed=7)
        assert status == 200, (status, cloned[:300])
        audio_headers_check(headers, "base-clone")
        check_pcm("base uploaded clone", headers, cloned)
        status, _, removed = post(
            url + "/v1/audio/voices/remove",
            json.dumps({"model": MODEL, "id": "smokeclone"}).encode("utf-8"),
            "application/json")
        assert status == 200, (status, removed[:300])
        print("PASS Base ABI 2 voice upload, synthesis, and removal")

    status = get_json(url + "/v1/status")
    entries = status.get("data", [])
    found = None
    for item in entries:
        if item.get("id") == MODEL or item.get("model") == MODEL:
            found = item
            break
    if found is None and entries:
        found = entries[0]
    assert found is not None, status
    assert found["loom"]["registration"] == "ready", found
    assert found["loom"].get("parameters", {}).get("primary", {}).get("phase") == "ready", found
    print("PASS parameters.primary.phase=ready after synthesis")
    print("all Qwen3-TTS smoke checks passed")


if __name__ == "__main__":
    main()
