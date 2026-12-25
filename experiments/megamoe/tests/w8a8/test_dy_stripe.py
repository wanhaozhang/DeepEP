"""Run the host-side dY stripe and source-worker checks under pytest."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_dy_stripe(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("C++17 compiler required")
    source = Path(__file__).with_name("dy_stripe32_test.cpp")
    csrc = source.parents[2] / "csrc"
    exe = tmp_path / ("stripe.exe" if os.name == "nt" else "stripe")
    cmd = [compiler] if compiler else [zig, "c++"]
    subprocess.run(
        [*cmd, "-std=c++17", "-O2", "-UNDEBUG", f"-I{csrc}", f"-I{csrc.parents[2]}", str(source), "-o", str(exe)],
        check=True, timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=30)
