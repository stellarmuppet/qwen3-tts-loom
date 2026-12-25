#!/usr/bin/env python3
"""Run isolated production-shape Qwen3-TTS kernel benchmarks.

Imports program/model/commands.cxx (which includes the talker/linear/codec
kernels), appends the benchmark cases from test/loom/bench_kernels.loom, and
invokes loom-benchmark with dispatch_complete timing.
"""

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def tool(bin_dir, name):
    if bin_dir:
        candidate = pathlib.Path(bin_dir) / name
        if candidate.exists():
            return str(candidate)
    resolved = shutil.which(name)
    if resolved:
        return resolved
    raise SystemExit(f"missing tool {name}; pass --loom-bin-dir")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default="")
    parser.add_argument("--device", default="amdgpu://1")
    parser.add_argument("--target", default="amdgpu:gfx11-generic")
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--measure", default="dispatch_complete")
    parser.add_argument("--output", default=str(ROOT / "scratch/bench_kernels.json"))
    args = parser.parse_args()

    out_dir = ROOT / "scratch/bench-kernels"
    out_dir.mkdir(parents=True, exist_ok=True)
    imported = out_dir / "commands.loom"
    subprocess.run([
        tool(args.loom_bin_dir, "loom-import-cxx"),
        str(ROOT / "program/model/commands.cxx"),
        f"--I={ROOT / 'program/model'}",
        f"--output={imported}",
    ], check=True, cwd=ROOT)

    fixture_dir = out_dir / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    for fixture in (ROOT / "test/loom/fixtures").glob("bench_work_*.npy"):
        shutil.copy2(fixture, fixture_dir / fixture.name)
    body = (ROOT / "test/loom/bench_kernels.loom").read_text()
    merged = out_dir / "bench_merged.loom"
    merged.write_text(imported.read_text() + "\n" + body + "\n")

    output_path = pathlib.Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    command = [
        tool(args.loom_bin_dir, "loom-benchmark"),
        str(merged),
        f"--device={args.device}",
        f"--target={args.target}",
        f"--measure={args.measure}",
        f"--batch-size={args.batch_size}",
        f"--max-batches={args.max_batches}",
        f"--output={output_path}",
    ]
    for benchmark in args.benchmark:
        command.append(f"--benchmark={benchmark}")
    print(" ".join(command), file=sys.stderr)
    subprocess.run(command, check=True, cwd=ROOT)
    print(output_path.read_text())


if __name__ == "__main__":
    main()
