#!/usr/bin/env python3
"""Build and run the Qwen3-TTS-12Hz Loom kernel unit checks.

Usage:
    python3 test/run_loom_unit.py --device=amdgpu://1
    python3 test/run_loom_unit.py --device=task
    python3 test/run_loom_unit.py --device=amdgpu://1 --sanitizer=access
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

LIBRARIES = {
    "kernels": [
        "test/loom/test_kernels.cxx",
    ],
}

TESTS = [("kernels_test.loom", "kernels")]


def run(command, cwd, timeout=1800):
    return subprocess.run(command, cwd=cwd, text=True, capture_output=True,
                          timeout=timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default=None)
    parser.add_argument("--device", default="amdgpu://1")
    parser.add_argument("--target", default=None)
    parser.add_argument("--out", default="scratch/loom-test")
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--sanitizer", default="")
    args = parser.parse_args()

    explicit = args.loom_bin_dir or os.environ.get("LOOM_BIN_DIR", "")
    bin_dir = pathlib.Path(explicit) if explicit else None

    def tool(name):
        candidates = []
        if bin_dir:
            candidates.append(bin_dir / name)
        resolved = shutil.which(name)
        if resolved:
            candidates.append(pathlib.Path(resolved))
        candidates.append(pathlib.Path("/home/stella/workspace/venvs/hrx-serve/bin") / name)
        candidates.append(ROOT.parent.parent / ".venv" / "bin" / name)
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        raise SystemExit(f"missing tool: {name}; pass --loom-bin-dir")

    loom_link = tool("loom-link")
    loom_test = tool("loom-test")
    loom_import_cxx = tool("loom-import-cxx")

    target = args.target
    if target is None:
        target = ("amdgpu:gfx11-generic" if args.device.startswith("amdgpu")
                  else "x86:avx2")
    out_dir = (ROOT / args.out / target.replace(":", "_")).resolve()
    imported_dir = out_dir / "imported"
    imported_dir.mkdir(parents=True, exist_ok=True)

    def materialize(sources):
        result_paths = []
        for source in sources:
            path = ROOT / source
            if path.suffix != ".cxx":
                result_paths.append(source)
                continue
            rel = path.relative_to(ROOT)
            output = imported_dir / rel.with_suffix(".loom")
            output.parent.mkdir(parents=True, exist_ok=True)
            cmd = [loom_import_cxx, str(path),
                   f"--I={ROOT / 'program' / 'model'}", f"--I={ROOT}",
                   f"--output={output}"]
            result = run(cmd, cwd=ROOT)
            if result.returncode != 0:
                sys.stderr.write(result.stdout + result.stderr)
                raise SystemExit(f"failed to import {source}")
            result_paths.append(str(output))
        return result_paths

    selected = set(args.only)
    libs = {}
    for name, sources in LIBRARIES.items():
        needed = any((not selected or test in selected) and lib == name
                     for test, lib in TESTS)
        if not needed:
            continue
        output = out_dir / f"{name}.loombc"
        cmd = [loom_link, "--mode=merge", *materialize(sources), "--to=bc",
               f"--target={target}", f"--output={output}"]
        result = run(cmd, cwd=ROOT)
        if result.returncode != 0:
            sys.stderr.write(result.stdout + result.stderr)
            raise SystemExit(f"failed to link {name} for {target}")
        libs[name] = output

    failed = 0
    for test, lib in TESTS:
        if selected and test not in selected:
            continue
        cmd = [loom_test, str(ROOT / "test" / "loom" / test),
               f"--target={target}", f"--library={libs[lib]}",
               f"--device={args.device}"]
        if args.sanitizer:
            cmd.append(f"--sanitizer={args.sanitizer}")
        if args.device.startswith("amdgpu"):
            time.sleep(args.delay)
        result = run(cmd, cwd=ROOT)
        try:
            payload = json.loads(result.stdout)
            cases = payload["sample_count"]
            failures = payload["failed_sample_count"]
        except (json.JSONDecodeError, KeyError):
            print(f"FAIL {test}: could not parse loom-test output")
            sys.stderr.write(result.stdout + result.stderr)
            failed += 1
            continue
        if result.returncode != 0 or failures != 0:
            print(f"FAIL {test}: {failures}/{cases} case(s) failed")
            sys.stderr.write(result.stdout + result.stderr)
            failed += 1
        else:
            print(f"PASS {test}: {cases} case(s) [{target} {args.device}]")
    if failed:
        raise SystemExit(f"{failed} test file(s) failed")
    print(f"all Loom unit checks passed [{target} {args.device}]")


if __name__ == "__main__":
    main()
