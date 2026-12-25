"""Verify the W8A8 include trees without requiring the device toolchain."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not shutil.which("cmake"), reason="CMake is required to stage the kernel sources")
def test_w8a8_include_trees(tmp_path):
    project = tmp_path / "CMakeLists.txt"
    project.write_text(
        'cmake_minimum_required(VERSION 3.20)\n'
        'project(w8a8_sources NONE)\n'
        'include("${MEGAMOE}/cmake/W8A8.cmake")\n'
        'foreach(variant IN ITEMS native flexbal)\n'
        '    megamoe_stage_w8a8_sources("${variant}" "${CMAKE_CURRENT_BINARY_DIR}/${variant}")\n'
        'endforeach()\n',
        encoding="utf-8",
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build), f"-DMEGAMOE={ROOT.as_posix()}"], check=True)
    src = ROOT / "csrc"
    core = ROOT.parents[1] / "csrc"
    for variant in ("native", "flexbal"):
        tree = build / variant
        kernels = tree / "kernels/mega_moe"
        assert (kernels / "moonep_rank.cpp").exists() == (variant == "flexbal")
        assert (kernels / "common/moonep_rank_barrier.hpp").exists() == (variant == "flexbal")
        for layer in ("common", variant):
            base = src / "w8a8" / layer
            for path in base.rglob("*"):
                if path.suffix in (".h", ".hpp", ".cpp"):
                    assert (tree / path.relative_to(base)).read_bytes() == path.read_bytes()
        for base, relative in (
            (core, "kernels/common/mega_moe_wave_math.hpp"),
            (src, "kernels/mega_moe/stage/mega_moe_send_mask.hpp"),
        ):
            assert (tree / relative).read_bytes() == (base / relative).read_bytes()
