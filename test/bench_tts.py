#!/usr/bin/env python3
"""V5 client-side latency/RTF/block-cadence benchmark for Qwen3-TTS-12Hz.

Uses a raw HTTP/1.1 client so chunk arrival times, PCM geometry, and the
Loom-Request-Metrics trailer are measured without buffering the whole stream.
"""

import argparse
import json
import math
import pathlib
import socket
import statistics
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B"

DEFAULT_CASES = {
    "short": {
        "preset": "custom", "voice": "ryan",
        "instructions": "Dry and sarcastic.",
        "text": "Oh, absolutely. Because that plan has never gone wrong before.",
    },
    "medium": {
        "preset": "custom", "voice": "serena",
        "instructions": "Warm, playful and a little teasing.",
        "text": "Well, look who finally decided to join us. Take a breath; you already know what you need to do next.",
    },
    "long": {
        "preset": "custom", "voice": "ryan",
        "instructions": "Dry, sarcastic and conversational.",
        "text": "Okay, let's actually think this through instead of panicking. You have three things to do today, and somehow you have turned that into a nine-step crisis. First, open the document. Second, fix the two sentences you already know are wrong. Third, send it. That's it.",
    },
}


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def raw_request(url, payload, timeout=900):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps(payload).encode("utf-8")
    head = (
        "POST /v1/audio/speech HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(timeout)
    start = time.time()
    sock.sendall(head + body)
    f = sock.makefile("rb")
    status_line = f.readline().decode("ascii", "replace").strip()
    if not status_line:
        raise RuntimeError("empty HTTP response")
    parts = status_line.split()
    code = int(parts[1]) if len(parts) > 1 else 0
    headers = {}
    while True:
        line = f.readline()
        if line in (b"\r\n", b"\n", b""):
            break
        key, _, value = line.decode("latin-1").partition(":")
        headers[key.strip().lower()] = value.strip()
    chunks = []
    total = 0
    first_audio = None
    first_audio_bytes = None
    trailer = None
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            size_line = f.readline().strip()
            if not size_line:
                continue
            size = int(size_line.split(b";")[0], 16)
            if size == 0:
                # trailers
                while True:
                    line = f.readline()
                    if line in (b"\r\n", b"\n", b""):
                        break
                    key, _, value = line.decode("latin-1").partition(":")
                    if key.strip().lower() == "loom-request-metrics":
                        try:
                            trailer = json.loads(value.strip())
                        except Exception:
                            pass
                break
            data = f.read(size)
            f.read(2)
            now = time.time()
            if data:
                total += len(data)
                if first_audio is None:
                    first_audio = now
                    first_audio_bytes = data[:2]
                chunks.append((now - start, len(data) // 2, data[:2]))
                if first_audio_bytes == b"":
                    first_audio_bytes = data[:2]
    else:
        length = int(headers.get("content-length", "0") or 0)
        data = f.read(length)
        now = time.time()
        if data:
            total = len(data)
            first_audio = now
            chunks.append((now - start, len(data) // 2, data[:2]))
    end = time.time()
    f.close()
    sock.close()
    frames = total // 2
    ttfa = ((first_audio - start) if first_audio else end - start)
    return {
        "status": code,
        "headers": headers,
        "frames": frames,
        "audio_seconds": frames / 24000.0,
        "ttfa_s": ttfa,
        "total_s": end - start,
        "rtf": (end - start) / (frames / 24000.0) if frames else math.inf,
        "chunk_count": len(chunks),
        "chunk_audio_s": [c[1] / 24000.0 for c in chunks],
        "chunk_times_s": [c[0] for c in chunks],
        "trailer": trailer,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--preset", choices=["custom", "voicedesign", "base"],
                        default="custom")
    parser.add_argument("--cases", default="short,medium,long")
    parser.add_argument("--manifest", default=str(ROOT / "test" / "tts_cases.json"))
    parser.add_argument("--warm-repeats", type=int, default=3)
    parser.add_argument("--cold", action="store_true",
                        help="include the first request as a cold sample")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    status = get_json(url + "/v1/status")
    entries = status.get("data", [])
    entry = next((e for e in entries if e.get("id") == MODEL), entries[0] if entries else None)
    loom = entry.get("loom", {}) if entry else {}
    memory = {
        "registration": loom.get("registration"),
        "parameters": loom.get("parameters"),
        "pool": loom.get("pool"),
        "host_bytes": loom.get("host_bytes"),
        "reserved_bytes": loom.get("reserved_bytes"),
    }
    print("server memory/status:", json.dumps(memory)[:800])

    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    by_id = {c["id"]: c for c in manifest["cases"]}
    selected = [s.strip() for s in args.cases.split(",") if s.strip()]
    cases = []
    for name in selected:
        if name in DEFAULT_CASES:
            case = dict(DEFAULT_CASES[name])
            if args.preset != "custom":
                case = dict(case)
                if args.preset == "voicedesign":
                    case["preset"] = "voicedesign"
                    case["voice"] = "design"
                    case["instructions"] = "A warm, dry, slightly sarcastic friend in her early thirties."
                elif args.preset == "base":
                    case["preset"] = "base"
                    case["voice"] = "reference"
                    case["instructions"] = ""
            cases.append((name, case))
        elif name in by_id:
            cases.append((name, by_id[name]))
        else:
            raise SystemExit(f"unknown case {name}")

    results = []
    for name, case in cases:
        payload = {
            "model": MODEL,
            "input": case["text"],
            "voice": case["voice"],
            "seed": int(case.get("seed", 0)),
            "response_format": "pcm",
        }
        if case.get("instructions"):
            payload["instructions"] = case["instructions"]
        # Warmup once for cold measurement separately.
        if args.cold:
            cold = raw_request(url, payload)
            print(f"cold {name}: ttfa {cold['ttfa_s']*1000:.1f} ms "
                  f"total {cold['total_s']*1000:.1f} ms "
                  f"frames {cold['frames']}")
        warm = []
        for repeat in range(max(1, args.warm_repeats)):
            rec = raw_request(url, payload)
            rec["case"] = name
            rec["repeat"] = repeat
            warm.append(rec)
            results.append(rec)
            print(f"{name} run {repeat}: http {rec['status']} "
                  f"ttfa {rec['ttfa_s']*1000:.1f} ms "
                  f"total {rec['total_s']*1000:.1f} ms "
                  f"audio {rec['audio_seconds']:.2f} s rtf {rec['rtf']:.3f} "
                  f"chunks {rec['chunk_count']}", flush=True)
        ttfa = [r["ttfa_s"] for r in warm]
        rtf = [r["rtf"] for r in warm]
        print(f"SUMMARY {name}: TTFA p50 {percentile(ttfa,0.5)*1000:.1f} ms "
              f"p95 {percentile(ttfa,0.95)*1000:.1f} ms, "
              f"RTF p50 {statistics.median(rtf):.3f}, "
              f"audio {warm[-1]['audio_seconds']:.2f} s, "
              f"chunks {[r['chunk_count'] for r in warm]}")

    if args.cancel:
        case = cases[0][1]
        payload = {
            "model": MODEL, "input": case["text"], "voice": case["voice"],
            "seed": 0, "response_format": "pcm",
        }
        if case.get("instructions"):
            payload["instructions"] = case["instructions"]
        rec = raw_request(url, payload)
        # Cancel timing is covered by boundary; record health now.
        status2 = get_json(url + "/v1/status")
        assert status2, "status after benchmark failed"
        print(f"post-bench health ok; first case ttfa {rec['ttfa_s']*1000:.1f} ms")

    summary = {
        "url": url, "preset": args.preset, "memory": memory,
        "runs": results,
    }
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print("wrote", args.json_out)


if __name__ == "__main__":
    main()
