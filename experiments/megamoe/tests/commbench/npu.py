"""Optional single-session NPU runner. Only used by the explicit run command."""

import ctypes as C
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

import numpy as np

from .verify import aggregate, check_plan, chunks, POISON

PTR, U32, SIZE = C.c_void_p, C.c_uint32, C.c_size_t


def node_identity(source):
    if source == "hostname":
        return socket.gethostname()
    from ipaddress import ip_address

    return str(ip_address(os.environ["HCCL_IF_IP"]))


def validate_nodes(hosts, ep):
    if len(hosts) != ep or len(set(hosts)) != ep // 8 or any(
        host != hosts[i // 8 * 8] for i, host in enumerate(hosts)
    ):
        raise ValueError("unexpected rank placement, need eight consecutive ranks on each host")
    return hosts[::8]


def init_gloo(dist, rank, ep, store):
    kwargs = {}
    if store is not None:
        path = Path(store)
        if not path.is_absolute() or not path.parent.is_dir():
            raise ValueError("--gloo-store needs an absolute path in a shared directory")
        # All ranks open the same file concurrently. Existence does not imply
        # staleness. The launcher must supply a fresh path per invocation.
        kwargs.update(store=dist.FileStore(str(path), ep), rank=rank, world_size=ep)
    dist.init_process_group("gloo", timeout=timedelta(seconds=3600), **kwargs)


def check(status):
    if status:
        raise RuntimeError(f"ACL/launch status={status}")


def audit_qps(rank, ep):
    logs = Path(os.environ["SHMEM_LOG_PATH"])
    expected = {(p, q): (2 if q % 4 == 3 else 6, 1) for p in range(ep) if p // 8 != rank // 8 for q in range(32)}
    pattern = re.compile(
        rb"UDMA route selected, myRank (\d+), targetRank (\d+), routeIdx (\d+), "
        rb"[^\n]*?portCount (\d+),[^\n]*?portWeighted=([01])"
    )
    for _ in range(15):
        routes = {}
        for log in logs.glob(f"aclshmem_{os.getpid()}_*.log"):
            for match in pattern.findall(log.read_bytes()):
                src, peer, qp, ports, weighted = map(int, match)
                if src == rank and peer // 8 != rank // 8:
                    if routes.setdefault((peer, qp), (ports, weighted)) != (ports, weighted):
                        raise ValueError("conflicting physical QP records")
        if routes == expected:
            return len(routes)
        time.sleep(0.5)
    raise ValueError(f"rank {rank}: 24:8 audit failed, got {len(routes)}/{len(expected)} routes")


class Device:
    def __init__(self, stream, so, shmem):
        self.stream = stream
        self.acl = a = C.CDLL("libascendcl.so")
        self.launch = C.CDLL(str(so)).launch_commbench
        self.launch.argtypes = [PTR] * 6 + [U32]
        self.barrier = C.CDLL(str(shmem)).aclshmemx_barrier_all_on_stream
        self.barrier.argtypes, self.barrier.restype = [PTR], None
        a.aclrtCreateEventExWithFlag.argtypes = [C.POINTER(PTR), U32]
        a.aclrtRecordEvent.argtypes = [PTR, PTR]
        a.aclrtSynchronizeStream.argtypes = [PTR]
        a.aclrtEventElapsedTime.argtypes = [C.POINTER(C.c_float), PTR, PTR]
        a.aclrtDestroyEvent.argtypes = [PTR]
        a.aclrtMemcpy.argtypes = [PTR, SIZE, PTR, SIZE, C.c_int]
        a.aclrtMemset.argtypes = [PTR, SIZE, C.c_int, SIZE]
        self.start, self.end = PTR(), PTR()
        for event in (self.start, self.end):
            check(a.aclrtCreateEventExWithFlag(C.byref(event), 8))

    def close(self):
        for event in (self.start, self.end):
            check(self.acl.aclrtDestroyEvent(event))

    def sync(self):
        check(self.acl.aclrtSynchronizeStream(self.stream))

    def payload(self, program, buffers, nonce, verify):
        for src, symmetric, off, block in chunks(program, nonce):
            addr = buffers[int(symmetric)] + off
            n = block.nbytes
            if verify:
                if src:
                    continue
                got = np.empty_like(block)
                check(self.acl.aclrtMemcpy(got.ctypes.data, n, addr, n, 2))
                if not np.array_equal(got, block):
                    i, j = np.argwhere(got != block)[0]
                    raise ValueError(
                        f"rank {program.rank}: wrong payload sym={symmetric} byte={off + i * block.strides[0] + j * 8}"
                    )
            elif src:
                check(self.acl.aclrtMemcpy(addr, n, block.ctypes.data, n, 1))
            else:
                check(self.acl.aclrtMemset(addr, n, POISON, n))

    def execute(self, program, sym, warmup, loops, cycles, case_index):
        import torch

        bounds, cmds, ids, local_size, _ = program.encode()
        # An empty rank still joins every collective and kernel.
        arrays = [
            torch.from_numpy(np.frombuffer(x.tobytes() or b"\0" * 4, np.uint8).copy()).to("npu")
            for x in (bounds, cmds, ids)
        ]
        local = torch.empty(max(32, local_size), device="npu", dtype=torch.uint8)
        args = (self.stream, sym, local.data_ptr(), *(x.data_ptr() for x in arrays), cycles)
        self.sync()
        elapsed, times = C.c_float(), []
        for attempt, count in enumerate((warmup + loops, 1)):
            nonce = 2 * case_index + 1 + attempt
            self.payload(program, (local.data_ptr(), sym), nonce, False)
            for i in range(count):
                self.barrier(self.stream)
                check(self.acl.aclrtRecordEvent(self.start, self.stream))
                check(self.launch(*args))
                check(self.acl.aclrtRecordEvent(self.end, self.stream))
                self.sync()
                if not attempt and i >= warmup:
                    check(self.acl.aclrtEventElapsedTime(C.byref(elapsed), self.start, self.end))
                    times.append(elapsed.value * 1000)
            self.barrier(self.stream)
            self.sync()
            self.payload(program, (local.data_ptr(), sym), nonce, True)
            self.barrier(self.stream)
            self.sync()
        return times


def _wheel_modules(root):
    """Running from the DeepEP checkout puts the unbuilt source tree on sys.path first."""
    sys.path.insert(0, str(root))
    try:
        from deep_ep import _native
        from deep_ep_experimental.megamoe import _C
    finally:
        sys.path.pop(0)
    for module in (_native, _C):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"{module.__name__} must come from P1_PACKAGE: {module.__file__}")
    return _native, _C


def run(args, programs, metadata):
    """Launched via torchrun in a preconfigured training environment. Never provisions machines."""
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    root = Path(os.environ["P1_PACKAGE"]).resolve(strict=True)
    package, _C = _wheel_modules(root)

    rank = int(os.environ["RANK"])
    ep = int(os.environ["WORLD_SIZE"])
    if ep != args.ep or int(os.environ["LOCAL_RANK"]) != rank % 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise ValueError("expected contiguous 8-rank nodes")
    if _C.training_udma_qps() != 32 or not 1 <= args.cycles_per_us <= 10000:
        raise ValueError("check QP count or device clock")
    torch.npu.set_device(rank % 8)
    torch.set_num_threads(1)
    host = node_identity(args.node_id)
    init_gloo(dist, rank, ep, args.gloo_store)
    metadata["node_id_source"] = args.node_id
    metadata["gloo_store"] = "file" if args.gloo_store is not None else "env"
    runtime = dev = None
    try:
        native = package.require_native("MegaMoE")
        so = Path(args.lib).resolve(strict=True)
        shmem = (root / "deep_ep/.libs/libshmem.so").resolve(strict=True)
        dev = Device(torch.npu.current_stream().npu_stream, so, shmem)
        loaded = {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libshmem.so" in line
        }
        if loaded != {shmem}:
            raise ValueError(f"unexpected SHMEM runtime {loaded}")
        metadata.update(
            probe_sha256=sha256(so.read_bytes()).hexdigest(),
            shmem_sha256=sha256(shmem.read_bytes()).hexdigest(),
            cycles_per_us=args.cycles_per_us,
            warmup=args.warmup,
            loops=args.loops,
        )
        programs = list(programs)
        if any(p.case.pipe_layout == "unpack" for p in programs):
            abi = getattr(C.CDLL(str(so)), "commbench_pipe_abi", None)
            if abi is None or abi() != 1:
                raise ValueError("rebuild libcommbench.so for the six-slot packet pipeline")
        if any(p.case.mx_unpack or p.case.submit > 32 for p in programs):
            abi = getattr(C.CDLL(str(so)), "commbench_mx_abi", None)
            if abi is None or abi() != 1:
                raise ValueError("rebuild libcommbench.so for 64-WQE scratch and destination unpack")
        cap = 0
        for p in programs:
            check_plan(p)
            cap = max(cap, sum(c.sym_rows * (c.width + c.scale) for c in p.channels))
        cap = (cap + 2097151) // 2097152 * 2097152
        fingerprints = [None] * ep
        ident = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        dist.all_gather_object(fingerprints, (ident, cap, host))
        if len({record[:2] for record in fingerprints}) != 1:
            raise ValueError("rank case, routing, probe or runtime mismatch")
        hosts = [record[2] for record in fingerprints]
        metadata["hosts_in_rank_order"] = validate_nodes(hosts, ep)
        runtime = native.create_megamoe_runtime(
            rank,
            ep,
            cap,
            os.environ["DEEPEP_SHMEM_ENDPOINT"],
            3600,
            bf16=True,
            udma_qps=32,
            udma_port_weighted_qps=True,
        )
        qp_count = audit_qps(rank, ep)
        sym = native.megamoe_workspace_address(runtime)
        results = []
        for i, p in enumerate(programs):
            times = dev.execute(p, sym, args.warmup, args.loops, args.cycles_per_us, i)
            row = dict(p.summary(), verified=True, qp_routes=qp_count, us=times)
            ranks = [None] * ep if rank == 0 else None
            dist.gather_object(row, ranks, dst=0)
            if rank == 0:
                results.append(dict(aggregate=aggregate(ranks, ep), ranks=ranks))
                print(json.dumps({"case": i, **results[-1]["aggregate"]}), flush=True)
            dist.barrier()
        if rank == 0:
            with Path(args.out).open("x", encoding="utf8") as f:
                json.dump(dict(metadata, status="device_verified", results=results), f, ensure_ascii=False)
    finally:
        if runtime is not None:
            runtime.close()
        if dev is not None:
            dev.close()
        dist.destroy_process_group()
