"""CPU-only checks of the MegaMoE device dependency and object cache contract."""

import hashlib
import os
from pathlib import Path
import subprocess

import pytest

from experiments.megamoe.scripts import compile_device as device


@pytest.fixture
def entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPEP_MEGAMOE_OBJECT_CACHE", raising=False)
    for name in ("bisheng", "f.cpp", "b.cpp", "shared.h", "host.hpp", "cube.h", "private b.h"):
        Path(name).write_bytes(name.encode())
    builds = []

    def invoke(cmd, check):
        assert check
        if "-M" in cmd:
            files = ["shared.h"]
            if "--cce-host-only" in cmd:
                files += ["host.hpp"]
            elif "-D__DAV_C310_CUBE__=1" in cmd:
                files += ["cube.h"]
            elif cmd[-1] == "b.cpp":
                files += ["private\\ b.h"]
            Path(cmd[cmd.index("-MF") + 1]).write_text("entry: " + " \\\n ".join(files) + "\n")
        else:
            assert cmd[-4] == "-c"
            builds.append(cmd)
            Path(cmd[-1]).write_bytes(b"binary")

    monkeypatch.setattr(device.subprocess, "run", invoke)
    return builds


def test_device_passes_and_unchanged_compiler_command(entries):
    for name in ("f", "b"):
        command = ["bisheng", "-O2", "-xasc"]
        device.compile_entry(name + ".o", name + ".cpp", command)
        assert entries[-1] == command + ["-c", name + ".cpp", "-o", name + ".o"]
        text = Path(name + ".o.d").read_text()
        assert text.startswith(name + ".o:")
        assert all(path in text for path in ("host.hpp", "shared.h", "cube.h", name + ".cpp"))
        assert ("private\\ b.h" in text) == (name == "b")


@pytest.mark.skipif(os.name != "posix", reason="Linux object-cache directory permissions")
def test_device_cache_invalidation(entries, tmp_path, monkeypatch):
    root = tmp_path / "objects"
    monkeypatch.setenv("DEEPEP_MEGAMOE_OBJECT_CACHE", str(root))

    def build(name="b", flags=()):
        device.compile_entry(name + ".o", name + ".cpp", ["bisheng", *flags])

    build()
    saved, = root.iterdir()
    for file in ("b.o", "b.o.d"):
        Path(file).unlink()
    build()
    assert len(entries) == 1 and Path("b.o").read_bytes() == b"binary"
    assert "cube.h" in Path("b.o.d").read_text()
    saved.write_bytes(hashlib.sha256(b"binary").digest() + b"broken")
    build()
    assert len(entries) == 2
    build("f")
    for header in ("private b.h", "shared.h", "cube.h", "host.hpp", "bisheng"):
        before = len(entries)
        path = Path(header)
        stat = path.stat()
        path.write_bytes(b"modified")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        build()
        build("f")
        assert len(entries) - before == (1 if header == "private b.h" else 2)
    before = len(entries)
    build(flags=["-DTIMER=1"])
    build(flags=["-DTIMER=1"])
    assert len(entries) == before + 1


def test_no_publication_on_scan_failure(entries, monkeypatch):
    def fail(*args, **kw):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(device.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        device.compile_entry("b.o", "b.cpp", ["bisheng"])
    assert not Path("b.o.d").exists() and not Path("b.o").exists()
