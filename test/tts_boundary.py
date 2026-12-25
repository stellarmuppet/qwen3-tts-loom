#!/usr/bin/env python3
"""Boundary, rejection, cancellation, and health checks for Qwen3-TTS ABI 2."""

import argparse
import http.client
import io
import json
import math
import pathlib
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B"
GREEDY = 18446744073709551615


def post(url, body, content_type, timeout=1800):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


def post_json(url, payload):
    return post(url, json.dumps(payload).encode("utf-8"), "application/json")


def get_json(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def multipart(fields, filename, data, content_type="audio/wav"):
    boundary = "----qwen3tts-boundary"
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        out.write(str(value).encode("utf-8"))
        out.write(b"\r\n")
    out.write(f"--{boundary}\r\n".encode())
    out.write((f'Content-Disposition: form-data; name="file"; '
               f'filename="{filename}"\r\n').encode())
    out.write(f"Content-Type: {content_type}\r\n\r\n".encode())
    out.write(data)
    out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def make_wav(path, frames, rate=24000, channels=1, fill=0.05):
    # Deterministic non-silent tone for upload/format tests.
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        data = bytearray()
        for i in range(frames):
            value = int(32767 * fill * math.sin(2 * math.pi * 220.0 * i / rate))
            for _ in range(channels):
                data += struct.pack("<h", value)
        wav.writeframes(bytes(data))


def model_ready(url):
    status = get_json(url + "/v1/status")
    entries = status.get("data", [])
    entry = next((e for e in entries if e.get("id") == MODEL), None)
    if entry is None and entries:
        entry = entries[0]
    if not entry:
        return False, status
    loom = entry["loom"]
    return (loom.get("registration") == "ready" and
            loom.get("parameters", {}).get("primary", {}).get("phase") == "ready"), loom


def synth(url, text, voice, instructions="", seed=GREEDY, speed=1.0):
    payload = {
        "model": MODEL, "input": text, "voice": voice,
        "seed": int(seed), "response_format": "pcm",
    }
    if instructions:
        payload["instructions"] = instructions
    if speed != 1.0:
        payload["speed"] = speed
    return post_json(url + "/v1/audio/speech", payload)


def cancel_request(url, text, voice, instructions=""):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    payload = {
        "model": MODEL, "input": text, "voice": voice,
        "seed": int(GREEDY), "response_format": "pcm",
    }
    if instructions:
        payload["instructions"] = instructions
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=120)
    start = time.time()
    conn.request("POST", "/v1/audio/speech", body=body,
                 headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    assert response.status == 200, response.status
    got = 0
    while got < 32:
        piece = response.read(32)
        if not piece:
            break
        got += len(piece)
    elapsed = time.time() - start
    conn.close()
    return got, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--preset", choices=["custom", "voicedesign", "base"],
                        default="custom")
    parser.add_argument("--ref-wav", default=str(ROOT / "voice" / "base" / "reference.wav"))
    parser.add_argument("--long", action="store_true",
                        help="also synthesize a near-600-character reply")
    parser.add_argument("--voices-capacity", action="store_true",
                        help="exercise Base voice slot capacity/reuse (slow on CPU)")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    ready, info = model_ready(url)
    assert ready, info
    print("PASS initial ready state")

    if args.preset == "custom":
        voice, instr = "ryan", "Dry and sarcastic."
    elif args.preset == "voicedesign":
        voice, instr = "design", "A warm, dry, slightly sarcastic friend."
    else:
        voice, instr = "reference", ""

    # Rejections (must not poison the model).
    bad_requests = [
        ("empty text", {"model": MODEL, "input": "", "voice": voice,
                        "response_format": "pcm"}, 400),
        ("overlong text", {"model": MODEL, "input": "x" * 4097, "voice": voice,
                           "instructions": instr,
                           "response_format": "pcm"}, 400),
        ("overlong instructions",
         {"model": MODEL, "input": "Hello.", "voice": voice,
          "instructions": "a" * 1025, "response_format": "pcm"}, 400),
        ("bad voice", {"model": MODEL, "input": "Hello.",
                       "voice": "no-such-voice",
                       "response_format": "pcm"}, None),
        ("bad speed", {"model": MODEL, "input": "Hello.", "voice": voice,
                       "instructions": instr, "speed": 2.0,
                       "response_format": "pcm"}, 400),
        ("missing response_format",
         {"model": MODEL, "input": "Hello.", "voice": voice,
          "instructions": instr}, None),
    ]
    for label, payload, expected in bad_requests:
        status, _, raw = post_json(url + "/v1/audio/speech", payload)
        if expected is None:
            assert status >= 400, (label, status, raw[:200])
        else:
            assert status == expected, (label, status, raw[:200])
        ready, info = model_ready(url)
        assert ready, (label, "model unhealthy", info)
        print(f"PASS reject {label} (HTTP {status})")

    if args.preset == "voicedesign":
        status, _, raw = synth(url, "Hello.", voice, "")
        assert status == 400, (status, raw[:200])
        print("PASS VoiceDesign rejects empty description")
    if args.preset == "base":
        status, _, raw = synth(url, "Hello.", voice, "Be cheerful.")
        assert status == 400, (status, raw[:200])
        print("PASS Base rejects tag-style instructions")
    else:
        status, _, raw = synth(url, "Hello there, friend.", voice, instr)
        assert status == 200, (status, raw[:300])
        assert len(raw) > 0 and len(raw) % 2 == 0
        print("PASS short synthesis and model health")

    # UTF-8/emoji/multilingual text and punctuation.
    if args.preset == "custom":
        text = "Café, naïve — 你好! 😅 Really?"
    elif args.preset == "voicedesign":
        text = "Café, naïve — 你好! 😅 Really?"
    else:
        text = "Café, naïve — really?"
    status, _, raw = synth(url, text, voice, instr, seed=1234)
    assert status == 200, (status, raw[:300])
    assert len(raw) > 0 and len(raw) % 2 == 0
    print(f"PASS UTF-8/multilingual/emoji text ({len(raw)//48000:.2f} s)")

    if args.long:
        near_cap = (
            "Okay, let's actually think this through instead of panicking. You "
            "have three things to do today, and somehow you have turned that "
            "into a nine-step crisis. First, open the document. Yes, the one "
            "with the title you wrote yourself. Second, fix the two sentences "
            "you already know are wrong. Third, send it. That's it. No, "
            "checking your email again does not count as progress. I'm saying "
            "this because I like you, not because I enjoy watching you spiral. "
            "You have got this, and I will be right here to mock you "
            "affectionately if you need it. Now go, before I start charging "
            "rent for all this excellent advice.")
        status, _, raw = synth(url, near_cap, voice, instr, seed=1234)
        assert status == 200, (status, raw[:300])
        assert len(raw) > 24000 * 2 * 4, len(raw)
        print(f"PASS near-cap long text ({len(raw)//48000:.1f} s)")

    # Disconnect mid-stream and verify health + next response.
    got, elapsed = cancel_request(url, "Count to twenty for me, slowly.", voice, instr)
    time.sleep(0.5)
    ready, info = model_ready(url)
    assert ready, ("after cancel", info)
    status, _, raw = synth(url, "Still here?", voice, instr)
    assert status == 200 and len(raw) > 0, (status, raw[:200])
    print(f"PASS mid-stream disconnect after {elapsed*1000:.0f} ms "
          f"({got} bytes read) and recovery")

    if args.preset == "base" and args.voices_capacity:
        with tempfile.TemporaryDirectory() as directory:
            tiny = pathlib.Path(directory) / "tiny.wav"
            # Minimal accepted reference length for ECAPA upload.
            make_wav(tiny, 2400, rate=24000, channels=1)
            wav_bytes = tiny.read_bytes()
            ids = []
            # Reference occupies one slot; register until capacity/error.
            for idx in range(16):
                vid = f"cap{idx}"
                body, ctype = multipart(
                    {"model": MODEL, "id": vid}, "tiny.wav", wav_bytes)
                status, _, raw = post(url + "/v1/audio/voices", body, ctype)
                if status == 200:
                    ids.append(vid)
                    continue
                assert status == 503, (idx, status, raw[:300])
                print(f"PASS voice capacity exhausted after {len(ids)} uploads (HTTP 503)")
                break
            else:
                raise AssertionError("voice capacity was not enforced")
            body, ctype = multipart(
                {"model": MODEL, "id": ids[0]}, "tiny.wav", wav_bytes)
            status, _, raw = post(url + "/v1/audio/voices", body, ctype)
            assert status == 409, (status, raw[:200])
            print("PASS duplicate voice ID rejected (HTTP 409)")
            for vid in ids:
                status, _, raw = post(
                    url + "/v1/audio/voices/remove",
                    json.dumps({"model": MODEL, "id": vid}).encode("utf-8"),
                    "application/json")
                assert status == 200, (vid, status, raw[:200])
            body, ctype = multipart(
                {"model": MODEL, "id": "reuse"}, "tiny.wav", wav_bytes)
            status, _, raw = post(url + "/v1/audio/voices", body, ctype)
            assert status == 200, (status, raw[:300])
            status, _, raw = synth(url, "Reused slot.", "reuse")
            assert status == 200 and len(raw) > 0
            post(url + "/v1/audio/voices/remove",
                 json.dumps({"model": MODEL, "id": "reuse"}).encode("utf-8"),
                 "application/json")
            print("PASS voice slot removal/reuse")

    # Oversized upload should fail cleanly if Base.
    if args.preset == "base":
        with tempfile.TemporaryDirectory() as directory:
            too_long = pathlib.Path(directory) / "long.wav"
            # >20 s reference must be rejected by the upload program.
            make_wav(too_long, 24000 * 21, rate=24000, channels=1, fill=0.01)
            body, ctype = multipart(
                {"model": MODEL, "id": "toolong"}, "long.wav",
                too_long.read_bytes())
            status, _, raw = post(url + "/v1/audio/voices", body, ctype)
            assert status == 400, (status, raw[:200])
            ready, info = model_ready(url)
            assert ready, info
            print("PASS oversized reference upload rejected and model ready")

    ready, info = model_ready(url)
    assert ready, info
    print("all Qwen3-TTS boundary checks passed")


if __name__ == "__main__":
    main()
