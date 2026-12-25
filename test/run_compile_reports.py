#!/usr/bin/env python3
"""Compile report sweep for Qwen3-TTS kernels + control roots (both targets)."""

import argparse
import concurrent.futures
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = pathlib.Path("/home/stella/workspace/venvs/hrx-serve/bin")


def run(cmd, cwd=ROOT, timeout=1800):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True,
                          timeout=timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default=str(BIN))
    parser.add_argument("--out", default=str(ROOT / "scratch" / "compile_reports"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--targets", default="x86:avx2,amdgpu:gfx11-generic")
    parser.add_argument("--skip-control", action="store_true")
    args = parser.parse_args()
    bin_dir = pathlib.Path(args.loom_bin_dir)
    out = pathlib.Path(args.out)
    imp = out / "import"
    imp.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    import_specs = [
        ("commands", "program/model/commands.cxx",
         ["--I=program/model", "--I=."]),
        ("prepare", "program/service/speech/prepare.cxx",
         ["--I=program/model", "--I=program/service/speech", "--I=."]),
        ("control", "program/service/speech/control.cxx",
         ["--I=program/model", "--I=program/service/speech", "--I=."]),
        ("config", "program/model/config.cxx",
         ["--I=program/model", "--I=."]),
    ]
    imported = {}
    for name, path, includes in import_specs:
        dest = imp / f"{name}.loom"
        cmd = [str(bin_dir / "loom-import-cxx"), path, *includes,
               f"--output={dest}"]
        res = run(cmd)
        if res.returncode != 0:
            sys.stderr.write(res.stdout + res.stderr)
            raise SystemExit(f"import failed: {path}")
        imported[name] = dest
        print("imported", name, dest)

    text = imported["commands"].read_text()
    roots = sorted(set(re.findall(r"(?m)^kernel\.def @([A-Za-z0-9_]+)", text)))
    print(f"kernel roots: {len(roots)}")

    jobs = []
    for root in roots:
        for target in targets:
            tag = "gpu" if target.startswith("amdgpu") else "x86"
            jobs.append(("kernel", root, target, tag,
                         f"{root}_{tag}", "commands"))
    control_roots = [
        ("speech_prepare_v2", "prepare"),
        ("speech_prepare_voice_v2", "control"),
        ("speech_prepare_request_v2", "control"),
        ("speech_prepare_work_v2", "control"),
        ("speech_prepare_batch_v2", "control"),
        ("speech_generate_v2", "control"),
        ("speech_complete_v2", "control"),
    ]
    if not args.skip_control:
        for root, src in control_roots:
            jobs.append(("control", root, "vm:core", "core", root, src))

    def execute(job):
        kind, root, target, tag, stem, src_name = job
        if kind == "kernel":
            src = imported[src_name]
            extra = []
            if target.startswith("amdgpu"):
                extra = ["--format=amdgpu-hsaco"]
            report = out / f"{stem}.json"
            artifact = out / f"{stem}.out"
        else:
            src = imported[src_name]
            extra = ["--config=tts.variant_type=0",
                     "--config=tts.model_size=0"]
            report = out / "control" / f"{stem}.json"
            artifact = out / "control" / f"{stem}.out"
            report.parent.mkdir(parents=True, exist_ok=True)
        err_path = report.with_suffix(".err")
        cmd = [str(bin_dir / "loom-compile"), str(src),
               f"--target={target}", f"--root=@{root}",
               f"--output={artifact}", "--compile-report=summary",
               f"--compile-report-output={report}", *extra]
        res = run(cmd)
        err_path.write_text(res.stdout + res.stderr)
        ok = (res.returncode == 0 and
              not re.search(r"(?i)warning:|error:", res.stdout + res.stderr))
        return (kind, root, target, ok, res.returncode,
                res.stdout + res.stderr)

    failures = []
    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for kind, root, target, ok, rc, log in pool.map(execute, jobs):
            if ok:
                ok_count += 1
            else:
                failures.append((kind, root, target, rc, log[-600:]))
                print(f"FAIL {kind} {root} {target} rc={rc}")
                print(log[-600:])
    print(f"PASS {ok_count}/{len(jobs)} compile reports (both targets)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
