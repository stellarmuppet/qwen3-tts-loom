#!/usr/bin/env python3
"""Verify the pinned Qwen3-TTS-12Hz checkpoints and tokenizer asset.

Checks the six pinned HF cache snapshots against the read-only archive
checksum manifests (from /archive/manifests/checksums), and the pinned
Qwen/Qwen3-ASR-1.7B-hf tokenizer.json used by the Loom huggingface-json loader.

Usage:
    python3 tools/verify_checkpoint.py [--skip-hashes] [--repo NAME ...]
"""

import argparse
import hashlib
import pathlib
import sys

REPOS = {
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": (
        "0c0e3051f131929182e2c023b9537f8b1c68adfe",
        "Qwen__Qwen3-TTS-12Hz-1.7B-CustomVoice__0c0e3051.sha256",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": (
        "5ecdb67327fd37bb2e042aab12ff7391903235d3",
        "Qwen__Qwen3-TTS-12Hz-1.7B-VoiceDesign__5ecdb673.sha256",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": (
        "fd4b254389122332181a7c3db7f27e918eec64e3",
        "Qwen__Qwen3-TTS-12Hz-1.7B-Base__fd4b2543.sha256",
    ),
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice": (
        "85e237c12c027371202489a0ec509ded67b5e4b5",
        "Qwen__Qwen3-TTS-12Hz-0.6B-CustomVoice__85e237c1.sha256",
    ),
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base": (
        "5d83992436eae1d760afd27aff78a71d676296fc",
        "Qwen__Qwen3-TTS-12Hz-0.6B-Base__5d839924.sha256",
    ),
    "Qwen/Qwen3-TTS-Tokenizer-12Hz": (
        "7dd38ad4e9bad454aae9cd937d0cd577604fe229",
        "Qwen__Qwen3-TTS-Tokenizer-12Hz__7dd38ad4.sha256",
    ),
}
TOKENIZER_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
TOKENIZER_SHA256 = "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05"
TOKENIZER_SIZE = 11429653


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_repo(repo, revision, checksum_file, checksums_dir, skip_hashes):
    home = pathlib.Path.home()
    snapshot = (home / ".cache/huggingface/hub" /
                f"models--{repo.replace('/', '--')}" / "snapshots" / revision)
    ok = True
    if not snapshot.exists():
        print("missing snapshot", repo, snapshot)
        return False
    rows = []
    for line in (checksums_dir / checksum_file).read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        rows.append((digest, name.strip()))
    count = 0
    for digest, name in rows:
        path = snapshot / name
        if not path.exists():
            print(f"{repo}: missing {name}")
            ok = False
            continue
        count += 1
        if not skip_hashes:
            actual = sha256(path)
            if actual != digest:
                print(f"{repo}: sha256 mismatch {name}")
                ok = False
    if ok:
        extra = sorted(p.name for p in snapshot.iterdir()
                       if p.name not in {n for _, n in rows})
        print(f"verified {repo}@{revision}: {count} files"
              + (f" (+{len(extra)} runtime extras: {', '.join(extra)})" if extra else ""))
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-hashes", action="store_true")
    parser.add_argument("--repo", action="append", default=[])
    parser.add_argument("--checksums-dir",
                        default="/archive/manifests/checksums")
    args = parser.parse_args()
    checksums_dir = pathlib.Path(args.checksums_dir)
    ok = True
    selected = args.repo or list(REPOS)
    for repo in selected:
        if repo not in REPOS:
            print("unknown repo", repo)
            ok = False
            continue
        revision, checksum_file = REPOS[repo]
        ok &= verify_repo(repo, revision, checksum_file, checksums_dir,
                          args.skip_hashes)
    tok = (pathlib.Path.home() / ".cache/huggingface/hub" /
           "models--Qwen--Qwen3-ASR-1.7B-hf" / "snapshots" /
           TOKENIZER_REVISION / "tokenizer.json")
    if not tok.exists():
        print("missing tokenizer asset", tok)
        ok = False
    else:
        if tok.stat().st_size != TOKENIZER_SIZE:
            print("tokenizer size mismatch", tok.stat().st_size)
            ok = False
        if not args.skip_hashes and sha256(tok) != TOKENIZER_SHA256:
            print("tokenizer sha256 mismatch")
            ok = False
        if ok:
            print(f"verified tokenizer Qwen/Qwen3-ASR-1.7B-hf@{TOKENIZER_REVISION}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
