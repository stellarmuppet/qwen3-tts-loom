#!/usr/bin/env python3
"""V3 ASR loop-back runner for Qwen3-TTS-12Hz.

Synthesizes manifest cases through one or more speech servers (by preset),
writes WAVs, transcribes them with a Qwen3-ASR-1.7B server, normalizes text
(casefold, punctuation, simple number words, whitespace), computes per-case and
aggregate WER, and checks the V3 catastrophic-error gates.
"""

import argparse
import concurrent.futures
import json
import math
import pathlib
import re
import struct
import time
import unicodedata
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B"
ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"
GREEDY_SEED = 18446744073709551615


def post_bytes(url, body, content_type, timeout=1800):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def post_json(url, value, timeout=1800):
    return post_bytes(url, json.dumps(value).encode("utf-8"),
                      "application/json", timeout)


def save_wav(path, pcm):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm)


def multipart_file(fields, path):
    boundary = "----qwen3tts-asr-loop-boundary"
    data = pathlib.Path(path).read_bytes()
    out = bytearray()
    for name, value in fields.items():
        out += f"--{boundary}\r\n".encode()
        out += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        out += str(value).encode("utf-8") + b"\r\n"
    out += f"--{boundary}\r\n".encode()
    out += (f'Content-Disposition: form-data; name="file"; '
            f'filename="{pathlib.Path(path).name}"\r\n').encode()
    out += b"Content-Type: audio/wav\r\n\r\n"
    out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def synthesize(url, case):
    payload = {
        "model": TTS_MODEL,
        "input": case["text"],
        "voice": case["voice"],
        "seed": int(case.get("seed", GREEDY_SEED)),
        "response_format": "pcm",
    }
    if case.get("instructions"):
        payload["instructions"] = case["instructions"]
    start = time.time()
    status, raw = post_json(url.rstrip("/") + "/v1/audio/speech", payload)
    elapsed = time.time() - start
    if status != 200:
        raise RuntimeError(f"{case['id']}: TTS HTTP {status}: {raw[:300]!r}")
    return raw, elapsed


def transcribe(url, wav_path, language=None):
    fields = {"model": ASR_MODEL, "response_format": "json"}
    if language:
        fields["language"] = language
    body, content_type = multipart_file(fields, wav_path)
    status, raw = post_bytes(url.rstrip("/") + "/v1/audio/transcriptions",
                             body, content_type)
    if status != 200:
        raise RuntimeError(f"ASR HTTP {status}: {raw[:300]!r}")
    return json.loads(raw.decode("utf-8"))


UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
ORDINALS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
    "eleventh": "11", "twelfth": "12", "thirteenth": "13",
    "fourteenth": "14", "fifteenth": "15", "sixteenth": "16",
    "seventeenth": "17", "eighteenth": "18", "nineteenth": "19",
    "twentieth": "20", "thirtieth": "30",
}


def number_words_to_digits(tokens):
    # Parse common spoken number forms while keeping separate number groups
    # (dates, times, digit strings) distinct where spoken as separate words.
    out = []
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w in ORDINALS:
            out.append(ORDINALS[w])
            i += 1
            continue
        if w in TENS and i + 1 < len(tokens) and tokens[i + 1] in UNITS:
            out.append(str(TENS[w] + UNITS[tokens[i + 1]]))
            i += 2
            continue
        if w in UNITS or w in TENS:
            out.append(str(UNITS[w] if w in UNITS else TENS[w]))
            i += 1
            continue
        if w == "hundred" and out and out[-1].isdigit():
            out[-1] = str(int(out[-1]) * 100)
            i += 1
            continue
        if w == "thousand" and out and out[-1].isdigit():
            out[-1] = str(int(out[-1]) * 1000)
            i += 1
            continue
        if w == "and" and out and out[-1].isdigit() and i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt in UNITS or nxt in TENS or nxt in ORDINALS:
                i += 1
                continue
        out.append(w)
        i += 1
    # Merge magnitude remainders (e.g. 300 + 5 -> 305, 2000 + 26 -> 2026)
    # and adjacent single-digit tokens (digit strings like 7-4-9-2 -> 7492).
    merged = []
    run_len = 0
    for token in out:
        if token.isdigit() and len(token) == 1 and run_len > 0:
            merged[-1] = merged[-1] + token
            run_len += 1
            continue
        run_len = 1 if token.isdigit() and len(token) == 1 else 0
        if token.isdigit() and merged and merged[-1].isdigit():
            prev = int(merged[-1])
            if prev >= 100 and int(token) < 100:
                merged[-1] = str(prev + int(token))
                run_len = 0
                continue
        merged.append(token)
    # Merge pairs/triples of two-digit numbers: dates (17, 20, 26) keep the
    # day and join the year pair, while times (12, 45) join as a pair.
    result = []
    i = 0
    while i < len(merged):
        if merged[i].isdigit() and len(merged[i]) == 2:
            j = i
            while j < len(merged) and merged[j].isdigit() and len(merged[j]) == 2:
                j += 1
            run = merged[i:j]
            if len(run) == 2:
                result.append(run[0] + run[1])
            elif len(run) == 3:
                result.extend([run[0], run[1] + run[2]])
            else:
                result.extend(run)
            i = j
            continue
        result.append(merged[i])
        i += 1
    return result


ABBREVIATIONS = {
    "dr": "doctor", "mr": "mister", "mrs": "missus", "ms": "miss",
    "prof": "professor", "st": "saint", "vs": "versus", "etc": "et cetera",
    "jan": "january", "feb": "february", "mar": "march", "apr": "april",
    "jun": "june", "jul": "july", "aug": "august", "sep": "september",
    "sept": "september", "oct": "october", "nov": "november",
    "dec": "december", "hrs": "hours", "mins": "minutes", "sec": "seconds",
    "youre": "your", "its": "its", "theyre": "their", "dont": "dont",
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "")
    text = text.replace("'", "")
    # Spoken currency/decimal forms, dates/times, and punctuation splitting.
    text = re.sub(r"\$(\d+)\.(\d+)", r" \1 dollars and \2 cents ", text)
    text = re.sub(r"\$(\d+)", r" \1 dollars ", text)
    text = re.sub(r"(\d+):(\d+)", r" \1 \2 ", text)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = text.replace("%", " percent ")
    text = text.replace("&", " and ")
    text = "".join(
        ch if not unicodedata.category(ch).startswith(("P", "Z", "S")) else " "
        for ch in text)
    # Split CJK ideographs into character tokens (CER for Chinese lines).
    text = re.sub(r"([\u3400-\u9fff])", r" \1 ", text)
    text = re.sub(r"[^0-9a-z\u00c0-\uffff]+", " ", text)
    tokens = [ABBREVIATIONS.get(t, t) for t in text.split() if t]
    tokens = number_words_to_digits(tokens)
    # Ignore common disfluency variants that ASR sometimes drops/adds.
    tokens = [t for t in tokens if t not in ("mm", "hmm", "uh", "um")]
    joined = " ".join(tokens)
    joined = re.sub(r"(\d+) dollars and (\d+) cents",
                    lambda m: f"{m.group(1)}.{int(m.group(2)):02d} dollars", joined)
    joined = re.sub(r"(\d+) dollars (\d+) cents",
                    lambda m: f"{m.group(1)}.{int(m.group(2)):02d} dollars", joined)
    return " ".join(joined.split())


def tokenize(text):
    return normalize(text).split()


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        cur = [i]
        for j, right in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (left != right)))
        prev = cur
    return prev[-1]


def wer(reference, hypothesis):
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0, len(ref), len(hyp), 0
    errors = levenshtein(ref, hyp)
    return errors / len(ref), len(ref), len(hyp), errors


def has_repeat_loop(text):
    tokens = normalize(text).split()
    if len(tokens) < 12:
        return False
    counts = {}
    for i in range(len(tokens) - 3):
        gram = tuple(tokens[i:i + 4])
        counts[gram] = counts.get(gram, 0) + 1
    return any(count >= 4 for count in counts.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "test" / "tts_cases.json"))
    parser.add_argument("--custom-url", default="http://127.0.0.1:18080")
    parser.add_argument("--voicedesign-url", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--asr-url", default="http://127.0.0.1:18081")
    parser.add_argument("--out-dir", default=str(ROOT / "scratch" / "asr-loop"))
    parser.add_argument("--report", default="")
    parser.add_argument("--cases", default="",
                        help="comma-separated case IDs (default: all)")
    parser.add_argument("--tag", default="run")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-wer-gate", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    selected = set(filter(None, args.cases.split(","))) if args.cases else None
    out_dir = pathlib.Path(args.out_dir)
    (out_dir / "wav").mkdir(parents=True, exist_ok=True)
    urls = {
        "custom": args.custom_url,
        "voicedesign": args.voicedesign_url or args.custom_url,
        "base": args.base_url or args.custom_url,
    }
    report_path = pathlib.Path(args.report) if args.report else (
        out_dir / f"asr_{args.tag}.json")
    report = {"tag": args.tag, "cases": [], "errors": []}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text())
        except Exception:
            pass
    existing = {c["id"]: c for c in report.get("cases", [])}
    for cached in report.get("cases", []):
        score, ref_n, hyp_n, edits = wer(cached.get("text", ""),
                                         cached.get("transcript", ""))
        cached.update({
            "wer": score, "ref_words": ref_n, "hyp_words": hyp_n,
            "edits": edits,
            "normalized_reference": normalize(cached.get("text", "")),
            "normalized_transcript": normalize(cached.get("transcript", "")),
            "repeat_loop": has_repeat_loop(cached.get("transcript", "")),
        })

    for case in manifest["cases"]:
        if selected is not None and case["id"] not in selected:
            continue
        if case["id"] in existing and existing[case["id"]].get("audio_frames", 0) > 0:
            print(f"skip cached {case['id']}")
            continue
        url = urls[case["preset"]]
        pcm, synth_s = synthesize(url, case)
        frames = len(pcm) // 2
        wav_path = out_dir / "wav" / f"{case['id']}.wav"
        save_wav(wav_path, pcm)
        samples = struct.unpack("<%dh" % frames, pcm)
        peak = max((abs(v) for v in samples), default=0)
        duration = frames / 24000.0
        result = transcribe(args.asr_url, wav_path,
                            "Chinese" if case["category"] == "non_english" else None)
        transcript = result.get("text", "")
        score, ref_n, hyp_n, edits = wer(case["text"], transcript)
        rec = {
            "id": case["id"], "category": case["category"],
            "preset": case["preset"], "voice": case["voice"],
            "instructions": case.get("instructions", ""),
            "seed": int(case.get("seed", GREEDY_SEED)),
            "text": case["text"], "transcript": transcript,
            "raw_transcript": transcript,
            "normalized_reference": normalize(case["text"]),
            "normalized_transcript": normalize(transcript),
            "wer": score, "ref_words": ref_n, "hyp_words": hyp_n,
            "edits": edits, "audio_frames": frames, "audio_seconds": duration,
            "peak": peak, "synth_seconds": synth_s,
            "repeat_loop": has_repeat_loop(transcript),
            "asr_timings": result.get("timings", {}),
        }
        report["cases"] = [c for c in report.get("cases", []) if c["id"] != case["id"]]
        report["cases"].append(rec)
        print(f"{case['id']:10s} WER {score:.3f} ({edits}/{ref_n}) "
              f"dur {duration:.2f}s peak {peak} loop={rec['repeat_loop']} "
              f"text={transcript!r}", flush=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    # Aggregate current selected subset (or all cached if none selected).
    cases = [c for c in report.get("cases", [])
             if selected is None or c["id"] in selected]
    def group(c):
        if c["category"] == "numbers_dates_names":
            return "review"
        if c["category"] == "non_english":
            return "non_english"
        if c["preset"] == "base" or c["category"] in (
                "long_bounded", "style_emotion"):
            return "stressed"
        return "clean"
    summary = {}
    for name in ("clean", "stressed", "review", "non_english"):
        group_cases = [c for c in cases if group(c) == name]
        ref = sum(c["ref_words"] for c in group_cases)
        edits = sum(c["edits"] for c in group_cases)
        entry = {
            "cases": len(group_cases), "ref_words": ref, "edits": edits,
            "wer": (edits / ref if ref else 0.0),
        }
        if name in ("clean", "stressed"):
            entry["gate"] = 0.05 if name == "clean" else 0.08
        summary[name] = entry
    all_ref = sum(c["ref_words"] for c in cases)
    all_edits = sum(c["edits"] for c in cases)
    summary["all"] = {
        "cases": len(cases), "ref_words": all_ref, "edits": all_edits,
        "wer": (all_edits / all_ref if all_ref else 0.0),
    }
    report["summary"] = summary
    failures = []
    review = []
    for c in cases:
        if not c["transcript"].strip():
            failures.append(f"{c['id']}: empty transcript")
        if c["repeat_loop"]:
            failures.append(f"{c['id']}: repeat loop")
        if c["wer"] > 0.10:
            review.append(f"{c['id']}: line WER {c['wer']:.3f} > 0.10 (review)")
    if not args.no_wer_gate:
        for name in ("clean", "stressed"):
            s = summary[name]
            if s["cases"] and s["wer"] > s["gate"]:
                failures.append(
                    f"{name} aggregate WER {s['wer']:.4f} > {s['gate']:.2f}")
    # Numbers/dates/names and non-English lines are reported as review sets
    # (V3: any ASR discrepancy on numbers/names goes to review).
    report["gate_failures"] = failures
    report["review_lines"] = review
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if review:
        print("REVIEW LINES (>10% WER):")
        for item in review:
            print(" -", item)
    if failures:
        print("GATE FAILURES:")
        for item in failures:
            print(" -", item)
        raise SystemExit(2)
    print(f"ASR loop-back gates passed ({len(cases)} cases) [{args.tag}]")


if __name__ == "__main__":
    main()
