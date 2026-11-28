"""IFRT proxy server that appends every op to one sequence-numbered log replayed by all workers.

Usage: python -m ifrt_sequencer.sequencer --grpc-port P --worker-port Q --num-workers N
"""
import argparse
import asyncio
import base64
import functools
import hashlib
import itertools
import json
import os
import pickle
import sys
import time
import traceback

import grpc

from ifrt_sequencer import wire
from ifrt_sequencer.pb import (gpb, gsvc, ipb, sharding_pb2, sharding_serdes_pb2, types_pb2, xla_compiler_pb2,
                               xla_data_pb2, xla_sharding_pb2)

PROTOCOL_MIN, PROTOCOL_MAX = 16, 25
SERDES_MAX = 1
MINTED_HANDLE_BASE = 1 << 48
WRITE_HIGH_WATER = 64 << 20
STATUS_SECONDS = 60.0
PLUGIN_PREFIX = b"__serialized_plugin_program "
SINGLE = "xla::ifrt::SingleDeviceSharding"
HLO = "xla::ifrt::HloSharding"
EVEN = "xla::ifrt::ConcreteEvenSharding"


class ProxyError(Exception):
    def __init__(self, code: grpc.StatusCode, msg: str):
        super().__init__(msg)
        self.code = code


def unimplemented(msg):
    return ProxyError(grpc.StatusCode.UNIMPLEMENTED, msg)


def sharding_devices(sp: sharding_pb2.ShardingProto) -> tuple[int, ...]:
    s = sp.serialized_sharding
    if s.type_name == SINGLE:
        return (sharding_serdes_pb2.SingleDeviceShardingProto.FromString(s.data).device_id,)
    if s.type_name == HLO:
        return tuple(xla_sharding_pb2.HloShardingProto.FromString(s.data).devices.device_ids)
    if s.type_name == EVEN:
        return tuple(sharding_serdes_pb2.ConcreteEvenShardingProto.FromString(s.data).devices.device_ids)
    raise unimplemented(f"sharding type {s.type_name}")


def with_devices(sp: sharding_pb2.ShardingProto, device_ids) -> sharding_pb2.ShardingProto:
    s = sp.serialized_sharding
    if s.type_name == SINGLE:
        p = sharding_serdes_pb2.SingleDeviceShardingProto.FromString(s.data)
        (p.device_id,) = device_ids
    elif s.type_name == HLO:
        p = xla_sharding_pb2.HloShardingProto.FromString(s.data)
        p.devices.device_ids[:] = device_ids
    elif s.type_name == EVEN:
        p = sharding_serdes_pb2.ConcreteEvenShardingProto.FromString(s.data)
        p.devices.device_ids[:] = device_ids
    else:
        raise unimplemented(f"sharding type {s.type_name}")
    out = sharding_pb2.ShardingProto()
    out.serialized_sharding.type_name = s.type_name
    out.serialized_sharding.data = p.SerializeToString()
    return out


def single_device_sharding(device_id: int) -> sharding_pb2.ShardingProto:
    out = sharding_pb2.ShardingProto()
    out.serialized_sharding.type_name = SINGLE
    out.serialized_sharding.data = sharding_serdes_pb2.SingleDeviceShardingProto(
        device_id=device_id, memory_kind="device").SerializeToString()
    return out


def read_file(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def write_file_atomic(path: str, data: bytes):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


class ArrayMeta:
    __slots__ = ("sharding", "devices", "deleted", "generation")

    def __init__(self, sharding: sharding_pb2.ShardingProto, devices: tuple[int, ...], generation: int):
        self.sharding = sharding
        self.devices = devices
        self.deleted = False
        self.generation = generation


class Executable:
    def __init__(self, key, program, options, devices, plugin=None):
        self.key = key
        self.program = program
        self.options = options
        self.devices = devices
        self.plugin = plugin  # checkpoint request (ifrt_sequencer.checkpoint) run by every worker instead of XLA

    def set_meta(self, meta):
        self.meta = meta
        self.out_shardings = [sharding_pb2.ShardingProto.FromString(b) for _, _, b in meta["out_specs"]]
        self.donated = frozenset(meta["donated"])


class Worker:
    def __init__(self, index, reader, writer, devices):
        self.index = index
        self.reader = reader
        self.writer = writer
        self.devices = devices
        self.progress = None


class Sequencer:
    """Owns the global log. Every method that appends runs on the event loop without awaiting in between."""

    def __init__(self, generation: int, workers: list[Worker], device_info: list[dict], watchdog_timeout: float,
                 compile_cache: str, callbacks: "Callbacks"):
        self.generation = generation
        self.compile_cache = compile_cache
        self.workers = workers
        self.device_info = device_info
        self.owner = {d: w.index for w in workers for d in w.devices}
        self.watchdog_timeout = watchdog_timeout
        self.seq = itertools.count(1)
        self.waiting: dict[int, tuple[asyncio.Future, set[int], dict]] = {}
        self.failed: str | None = None
        self.lost = asyncio.Event()
        self.callbacks = callbacks

    def owners(self, devices) -> set[int]:
        return {self.owner[d] for d in devices}

    def append(self, op: str, args: tuple, payloads: dict[int, object] | None = None,
               reply_from: set[int] | None = None) -> asyncio.Future | None:
        if self.failed is not None:
            raise ProxyError(grpc.StatusCode.ABORTED, f"sequencer failed: {self.failed}")
        seq = next(self.seq)
        fut = None
        if reply_from:
            fut = asyncio.get_running_loop().create_future()
            self.waiting[seq] = (fut, set(reply_from), {})
        shared = None if payloads else wire.encode((seq, op, args, None))
        for w in self.workers:
            w.writer.write(shared if shared is not None else wire.encode((seq, op, args, payloads.get(w.index))))
        return fut

    async def drain(self):
        for w in self.workers:
            if w.writer.transport.get_write_buffer_size() > WRITE_HIGH_WATER:
                await w.writer.drain()

    def on_reply(self, worker: int, seq: int, value):
        fut, needed, results = self.waiting[seq]
        needed.discard(worker)
        results[worker] = value
        if not needed:
            del self.waiting[seq]
            if not fut.done():
                fut.set_result(results)

    def landed(self, senders: set[int], key: int, fut: asyncio.Future):
        """Tell the senders of a cross-host copy that its receivers hold the data (see Worker.await_transfers)."""
        if fut.exception() is None:
            for w in self.workers:
                if w.index in senders:
                    w.writer.write(wire.encode(("landed", key)))

    def fail(self, reason: str):
        if self.failed is not None:
            return
        self.failed = reason
        print(f"[sequencer] FAIL-STOP: {reason}", file=sys.stderr, flush=True)
        for fut, _, _ in self.waiting.values():
            if not fut.done():
                fut.set_exception(ProxyError(grpc.StatusCode.ABORTED, f"sequencer failed: {reason}"))
        self.waiting.clear()
        for w in self.workers:
            w.writer.write(wire.encode(("abort", reason)))
        self.lost.set()

    async def read_worker(self, w: Worker):
        try:
            while True:
                msg = await wire.read(w.reader)
                kind = msg[0]
                if kind == "reply":
                    self.on_reply(w.index, msg[1], msg[2])
                elif kind == "progress":
                    w.progress = (time.monotonic(), *msg[1:])
                elif kind == "error":
                    self.fail(f"worker {w.index} failed at seq {msg[1]}: {msg[2]}")
                elif kind == "callback":
                    self.callbacks.call(w, *msg[1:])
                else:
                    raise RuntimeError(f"unknown worker message {kind}")
        except (asyncio.IncompleteReadError, ConnectionError) as e:
            self.fail(f"worker {w.index} connection lost: {e!r}")
        except Exception:  # noqa: BLE001 - a dead reader would silently stall every reply from this worker
            self.fail(f"sequencer error handling worker {w.index}: {traceback.format_exc()}")

    def compile(self, exe: Executable):
        # One worker compiles and every participant loads that binary. Compiling on each participant lets the
        # executables diverge (autotuning), which the fingerprint check below would turn into a failure.
        digest = hashlib.sha256(b"\0".join([exe.program, exe.options, repr(exe.devices).encode(),
                                             self.device_info[0]["kind"].encode(),
                                             self.device_info[0]["runtime"].encode()])).hexdigest()
        path = os.path.join(self.compile_cache, digest)
        hit = os.path.exists(path)
        print(f"[sequencer] compile {exe.key & 0xFFFFFFFF:x} cache {'hit' if hit else 'miss'}", file=sys.stderr,
              flush=True)
        owners = self.owners(exe.devices)
        compiler = min(owners)
        compiled = None
        if not hit:
            options = xla_compiler_pb2.XlaCompileOptionsProto.FromString(exe.options)
            # Sharded autotuning would wait for the other participants, which do not compile.
            options.compile_options.executable_build_options.debug_options.xla_gpu_shard_autotuning = False
            compiled = self.append("compile", (exe.devices,), {compiler: (exe.program, options.SerializeToString())},
                                   reply_from={compiler})

        async def finish():
            if compiled is None:
                binary = await asyncio.to_thread(read_file, path)
            else:
                binary = (await compiled)[compiler]
                await asyncio.to_thread(write_file_atomic, path, binary)
            results = await self.append("load", (exe.key, exe.options, exe.devices),
                                        {w: (exe.program, binary) for w in owners}, reply_from=owners)
            fingerprints = {w: r["fingerprint"] for w, r in results.items()}
            if len(set(fingerprints.values())) != 1:
                self.fail(f"workers loaded different executables: {fingerprints}")
                raise ProxyError(grpc.StatusCode.ABORTED, "executable fingerprint mismatch across workers")
            exe.set_meta(results[compiler])
            self.append("exe_meta", (exe.key, exe.meta["out_specs"]))
        return finish()

    async def watchdog(self):
        last_status = time.monotonic()
        while self.failed is None:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            if now - last_status > STATUS_SECONDS and all(w.progress for w in self.workers):
                last_status = now
                print(f"[sequencer] status: applied={min(w.progress[1] for w in self.workers)} "
                      f"arrays(max/worker)={max(w.progress[6] for w in self.workers)} "
                      f"bytes_in_use(max/device)={max(w.progress[7] for w in self.workers)}",
                      file=sys.stderr, flush=True)
            for w in self.workers:
                if w.progress is None:
                    continue
                seen, applied, applying, applying_age, completed, pending_age, _, _ = w.progress
                stale = now - seen
                if applying_age is not None and applying_age + stale > self.watchdog_timeout:
                    self.fail(f"watchdog: worker {w.index} stuck applying seq {applying} for "
                              f"{applying_age + stale:.0f}s; {self.progress_table()}")
                elif pending_age is not None and pending_age + stale > self.watchdog_timeout:
                    self.fail(f"watchdog: worker {w.index} has an execution launched at seq {completed + 1}.."
                              f"{applied} pending for {pending_age + stale:.0f}s; {self.progress_table()}")

    def progress_table(self):
        return "progress(worker: applied/applying/completed)=" + ", ".join(
            f"{w.index}:{w.progress[1]}/{w.progress[2]}/{w.progress[4]}" if w.progress else f"{w.index}:?"
            for w in self.workers)


class Callbacks:
    """Host callbacks run in the controller: workers forward each call here, and the controller's callback stream
    (client.py) runs it and sends the results back."""

    def __init__(self):
        self.owner: dict[int, asyncio.Queue] = {}  # callback set id -> its controller's stream
        self.calls: dict[tuple[int, int], Worker] = {}

    def call(self, worker: Worker, call_id: int, cid: int, index: int, operands):
        if cid not in self.owner:
            worker.writer.write(wire.encode(("callback_result", call_id, None, f"no controller for callbacks {cid}")))
            return
        self.calls[(worker.index, call_id)] = worker
        self.owner[cid].put_nowait(((worker.index, call_id), cid, index, operands))

    async def serve(self, request_iterator, context):
        outbox: asyncio.Queue = asyncio.Queue()

        async def read():
            async for msg in request_iterator:
                if msg[0] == "register":
                    self.owner[msg[1]] = outbox
                else:
                    _, (index, call_id), results, error = msg
                    self.calls.pop((index, call_id)).writer.write(
                        wire.encode(("callback_result", call_id, results, error)))

        reader = asyncio.create_task(read())
        try:
            while True:
                yield await outbox.get()
        finally:
            reader.cancel()


class Session:
    def __init__(self, session_id: int, version):
        self.seqr: Sequencer | None = None  # the current generation, set before each request
        self.id = session_id
        self.version = version
        self.arrays: dict[int, ArrayMeta] = {}
        self.executables: dict[int, Executable] = {}
        self.host_buffers: dict[int, bytes] = {}
        self.host_waiters: dict[int, asyncio.Future] = {}
        self.minted = itertools.count(MINTED_HANDLE_BASE)
        self.layouts = {}
        self.futures: dict[int, asyncio.Future] = {}

    def key(self, handle: int) -> int:
        return (self.id << 64) | handle

    def mint(self) -> int:
        return next(self.minted)

    def put_array(self, handle, sharding):
        self.arrays[handle] = ArrayMeta(sharding, sharding_devices(sharding), self.seqr.generation)

    def array(self, handle) -> ArrayMeta:
        meta = self.arrays.get(handle)
        if meta is None:
            raise ProxyError(grpc.StatusCode.NOT_FOUND, f"unknown array handle {handle}")
        if meta.deleted:
            raise ProxyError(grpc.StatusCode.FAILED_PRECONDITION, f"array {handle} was deleted or donated")
        if meta.generation != self.seqr.generation:
            raise ProxyError(grpc.StatusCode.DATA_LOSS, f"array {handle} was lost when its workers failed")
        return meta

    def store_host_buffer(self, handle, data):
        assert handle not in self.host_buffers, handle
        self.host_buffers[handle] = data
        waiter = self.host_waiters.pop(handle, None)
        if waiter is not None:
            waiter.set_result(None)

    async def take_host_buffer(self, handle) -> bytes:
        if handle not in self.host_buffers:
            await self.host_waiters.setdefault(handle, asyncio.get_running_loop().create_future())
        return self.host_buffers.pop(handle)

    # Handlers return a response message, or an awaitable that produces one. They must append to the log
    # synchronously (before their first await) so the log order equals the request order.

    def init(self, req):
        resp = ipb.InitResponse(session_id=self.id, platform_name=self.seqr.device_info[0]["platform"],
                                platform_version="ifrt-sequencer",
                                process_index=0, runtime_type="pjrt_ifrt")
        for d in self.seqr.device_info:
            resp.all_devices.add(
                id=d["id"], local_device_id=d["id"], local_hardware_id=d["id"], platform_name=d["platform"],
                device_kind=d["kind"], default_memory_id=d["memory_ids"][0], memory_ids=d["memory_ids"],
                debug_string=d["repr"], to_string=d["repr"])
            dev = resp.all_devices[-1]
            for name, value in d["attributes"].items():
                if isinstance(value, bool):
                    dev.attributes.attributes[name].bool_value = value
                elif isinstance(value, int):
                    dev.attributes.attributes[name].int64_value = value
                else:
                    dev.attributes.attributes[name].string_value = str(value).encode()
            resp.addressable_device_ids.append(d["id"])
            resp.primary_device_ids.append(d["id"])
            for mem_id, kind in zip(d["memory_ids"], d["memory_kinds"]):
                resp.memories.add(id=mem_id, memory_space_kind=kind, kind_id=d["memory_kinds"].index(kind),
                                  device_ids=[d["id"]], debug_string=f"{kind}_{d['id']}",
                                  to_string=f"{kind}_{d['id']}")
        return resp

    async def make_array_from_host_buffer(self, req):
        data = await self.take_host_buffer(req.host_buffer_handle)
        handle = req.array_handle if req.HasField("array_handle") else self.mint()
        self.put_array(handle, req.sharding)
        strides = tuple(req.byte_strides.strides) if req.HasField("byte_strides") else None
        args = (self.key(handle), req.dtype.kind, tuple(req.shape.dims), strides,
                req.sharding.SerializeToString())
        self.seqr.append("put", args, {w: data for w in self.seqr.owners(self.arrays[handle].devices)})
        return ipb.MakeArrayFromHostBufferResponse(array_handle=handle)

    async def make_arrays_from_host_buffer_shards(self, req):
        handles = list(req.array_handles) or [self.mint() for _ in req.specs]
        if len(handles) != len(req.specs):
            raise ProxyError(grpc.StatusCode.INVALID_ARGUMENT, "array_handles/specs length mismatch")
        buffers = [[await self.take_host_buffer(b.host_buffer_handle) for b in spec.host_buffers]
                   for spec in req.specs]
        for handle, spec, datas in zip(handles, req.specs, buffers):
            self.put_array(handle, spec.array_spec.sharding)
            devices = self.arrays[handle].devices
            payloads: dict[int, list] = {}
            for indices, buf, data in zip(spec.addressable_shard_indices, spec.host_buffers, datas):
                strides = tuple(buf.byte_strides.strides) if buf.HasField("byte_strides") else None
                for i in indices.indices:
                    payloads.setdefault(self.seqr.owner[devices[i]], []).append(
                        (i, buf.dtype.kind, tuple(buf.shape.dims), strides, data))
            args = (self.key(handle), spec.array_spec.dtype.kind, tuple(spec.array_spec.shape.dims),
                    spec.array_spec.sharding.SerializeToString())
            self.seqr.append("put_shards", args, payloads)
        return ipb.MakeArraysFromHostBufferShardsResponse(array_handles=handles)

    def assemble_array_from_single_device_arrays(self, req):
        for h in req.single_device_array_handles:
            self.array(h)
        handle = req.result_handle or self.mint()
        self.put_array(handle, req.sharding)
        self.seqr.append("assemble", (self.key(handle), [self.key(h) for h in req.single_device_array_handles],
                                      req.dtype.kind, tuple(req.shape.dims), req.sharding.SerializeToString()))
        return ipb.AssembleArrayFromSingleDeviceArraysResponse(array_handle=handle)

    def disassemble_into_single_device_arrays(self, req):
        meta = self.array(req.array_handle)
        handles = list(req.result_handles) or [self.mint() for _ in meta.devices]
        if len(handles) != len(meta.devices):
            raise ProxyError(grpc.StatusCode.INVALID_ARGUMENT, "result_handles length mismatch")
        for h, d in zip(handles, meta.devices):
            self.put_array(h, single_device_sharding(d))
        self.seqr.append("disassemble", (self.key(req.array_handle), [self.key(h) for h in handles]))
        return ipb.DisassembleIntoSingleDeviceArraysResponse(array_handles=handles)

    def fully_replicated_shard(self, req):
        meta = self.array(req.array_handle)
        handle = req.result_handle or self.mint()
        self.put_array(handle, single_device_sharding(meta.devices[0]))
        self.seqr.append("replicated_shard", (self.key(req.array_handle), self.key(handle)))
        return ipb.FullyReplicatedShardResponse(array_handle=handle)

    def copy_arrays(self, req):
        if req.HasField("memory_kind") and req.memory_kind not in ("", "device"):
            raise unimplemented(f"CopyArrays to memory kind {req.memory_kind}")
        metas = [self.array(h) for h in req.array_handles]
        handles = list(req.result_handles) or [self.mint() for _ in metas]
        dst = tuple(req.device_ids)
        for h, meta in zip(handles, metas):
            self.put_array(h, with_devices(meta.sharding, dst))
        if req.copy_semantics == types_pb2.ARRAY_COPY_SEMANTICS_DONATE_INPUT:
            for meta in metas:
                meta.deleted = True
        owner = self.seqr.owner
        remote = [(s, d) for meta in metas for s, d in zip(meta.devices, dst, strict=True) if owner[s] != owner[d]]
        fut = self.seqr.append("copy", ([self.key(h) for h in req.array_handles], dst, int(req.copy_semantics),
                                        [self.key(h) for h in handles],
                                        [self.arrays[h].sharding.SerializeToString() for h in handles]),
                               reply_from={owner[d] for _, d in remote})
        if fut is not None:
            fut.add_done_callback(functools.partial(self.seqr.landed, {owner[s] for s, _ in remote},
                                                    self.key(handles[0])))
        return ipb.CopyArraysResponse(array_handles=handles)

    def remap_arrays(self, req):
        # JAX emits RemapArrays only to relist one array's shards in another device order (device_put onto the same
        # devices in a different mesh order); nothing moves.
        plan = req.plan
        if len(req.array_handles) != 1 or len(plan.output_specs) != 1 or len(plan.mappings) != 1:
            raise unimplemented("RemapArrays other than reordering the shards of one array")
        meta = self.array(req.array_handles[0])
        out_sharding = plan.output_specs[0].sharding
        out_devices = sharding_devices(out_sharding)
        m = plan.mappings[0]
        moves = [(f, t) for fs, fe, fst, ts, te, tst in zip(m.from_start, m.from_end, m.from_step, m.to_start,
                                                             m.to_end, m.to_step, strict=True)
                 for f, t in zip(range(fs, fe, fst), range(ts, te, tst), strict=True)]
        if (sorted(t for _, t in moves) != list(range(len(out_devices)))
                or any(meta.devices[f] != out_devices[t] for f, t in moves)):
            raise unimplemented("RemapArrays that moves shards between devices")
        handle = req.result_handles[0] if req.result_handles else self.mint()
        self.put_array(handle, out_sharding)
        if req.copy_semantics == types_pb2.ARRAY_COPY_SEMANTICS_DONATE_INPUT:
            meta.deleted = True
        self.seqr.append("remap", (self.key(req.array_handles[0]), self.key(handle), out_devices))
        return ipb.RemapArraysResponse(array_handles=[handle])

    def copy_to_host_buffer(self, req):
        meta = self.array(req.array_handle)
        owner = self.seqr.owner[meta.devices[0]]
        strides = tuple(req.byte_strides.strides) if req.HasField("byte_strides") else None
        fut = self.seqr.append("fetch", (self.key(req.array_handle), meta.devices[0], strides), reply_from={owner})

        async def finish():
            self.store_host_buffer(req.host_buffer_handle, (await fut)[owner])
            return ipb.CopyToHostBufferResponse()
        return finish()

    def check_value_ready(self, req):
        devices = {d for h in req.value_handles for d in self.array(h).devices}
        fut = self.seqr.append("ready", ([self.key(h) for h in req.value_handles],),
                               reply_from=self.seqr.owners(devices))

        async def finish():
            await fut
            return ipb.CheckValueReadyResponse()
        return finish()

    def future(self, handle, response):
        fut = self.futures.pop(handle, None)
        if fut is None:
            return response

        async def finish():
            await fut
            return response
        return finish()

    def check_future(self, req):
        return self.future(req.future_handle, ipb.CheckFutureResponse())

    def loaded_executable_fetch_execute_result(self, req):
        return self.future(req.result_status_handle, ipb.LoadedExecutableFetchExecuteResultResponse())

    def is_array_deleted(self, req):
        meta = self.arrays.get(req.array_handle)
        if meta is None:
            raise ProxyError(grpc.StatusCode.NOT_FOUND, f"unknown array handle {req.array_handle}")
        return ipb.IsArrayDeletedResponse(deleted=meta.deleted)

    def live(self, handles) -> list[int]:
        """Worker keys of the handles whose arrays exist in the current generation."""
        return [self.key(h) for h in handles if self.arrays[h].generation == self.seqr.generation]

    def delete_array(self, req):
        for h in req.array_handle:
            self.arrays[h].deleted = True
        self.seqr.append("delete", (self.live(req.array_handle),))
        return ipb.DeleteArrayResponse(deletion_future_handle=self.mint())

    def destruct_array(self, req):
        missing = [h for h in req.array_handle if h not in self.arrays]
        if missing:
            raise ProxyError(grpc.StatusCode.NOT_FOUND, f"unknown array handles {missing}")
        keys = self.live(req.array_handle)
        for h in req.array_handle:
            del self.arrays[h]
        self.seqr.append("destruct", (keys,))
        return ipb.DestructArrayResponse()

    def get_default_layout(self, req):
        cache_key = (req.dtype.kind, tuple(req.dims), req.memory_kind)
        if cache_key in self.layouts:
            return ipb.GetDefaultLayoutResponse(serialized_pjrt_layout=self.layouts[cache_key])
        owner = self.seqr.owner[req.device_id]
        fut = self.seqr.append("layout", (req.dtype.kind, tuple(req.dims), req.device_id, req.memory_kind),
                               reply_from={owner})

        async def finish():
            self.layouts[cache_key] = (await fut)[owner]
            return ipb.GetDefaultLayoutResponse(serialized_pjrt_layout=self.layouts[cache_key])
        return finish()

    def compile(self, req):
        if req.program.type_name == "xla::ifrt::PluginProgram":
            return self.compile_plugin(req)
        if req.program.type_name != "xla::ifrt::XlaProgram":
            raise unimplemented(f"program type {req.program.type_name}")
        if req.compile_options.type_name != "xla::ifrt::XlaCompileOptions":
            raise unimplemented(f"compile options type {req.compile_options.type_name}")
        if req.host_callbacks:
            raise unimplemented("host callbacks")
        build = xla_compiler_pb2.XlaCompileOptionsProto.FromString(
            req.compile_options.data).compile_options.executable_build_options
        if not build.HasField("device_assignment"):
            raise unimplemented("compile without device_assignment")
        if not build.HasField("debug_options"):
            raise unimplemented("compile without debug_options")
        da = build.device_assignment
        devices = tuple(da.computation_devices[c].replica_device_ids[r]
                        for r in range(da.replica_count) for c in range(da.computation_count))
        handle = self.mint()
        exe = Executable(self.key(handle), req.program.data, req.compile_options.data, devices)
        compiled = self.seqr.compile(exe)

        async def finish():
            await compiled
            self.executables[handle] = exe
            meta = exe.meta
            return ipb.CompileResponse(
                loaded_executable_handle=handle, name=meta["name"], num_devices=len(devices),
                device_ids=devices, addressable_device_ids=devices, fingerprint_value=meta["fingerprint"],
                ready_future_handle=self.mint())
        return finish()

    def compile_plugin(self, req):
        if not req.program.data.startswith(PLUGIN_PREFIX):
            raise ProxyError(grpc.StatusCode.INVALID_ARGUMENT, "malformed plugin program")
        request = json.loads(req.program.data[len(PLUGIN_PREFIX):])
        if request.get("op") not in ("save", "restore"):
            raise unimplemented(f"plugin program {request.get('op')!r}")
        outputs = request.get("outputs", [])
        shardings = [base64.b64decode(o["sharding"]) for o in outputs]
        devices = tuple(request["devices"])
        handle = self.mint()
        exe = Executable(self.key(handle), req.program.data, b"", devices, plugin=json.dumps(request))
        exe.set_meta(dict(
            name=f"ifrt_sequencer_{request['op']}", fingerprint=hashlib.sha256(req.program.data).digest()[:16],
            out_specs=[(o["kind"], tuple(o["shape"]), s) for o, s in zip(outputs, shardings)],
            parameter_shardings=None,
            output_shardings=[xla_sharding_pb2.HloShardingProto.FromString(
                sharding_pb2.ShardingProto.FromString(s).serialized_sharding.data).xla_op_sharding.SerializeToString()
                for s in shardings],
            parameter_layouts=[], output_layouts=[list(range(len(o["shape"]) - 1, -1, -1)) for o in outputs],
            output_memory_kinds=[["device"] * len(outputs)], donated=[], code_size=0))
        self.executables[handle] = exe
        return ipb.CompileResponse(
            loaded_executable_handle=handle, name=exe.meta["name"], num_devices=len(devices), device_ids=devices,
            addressable_device_ids=devices, fingerprint_value=exe.meta["fingerprint"], ready_future_handle=self.mint())

    def executable(self, handle) -> Executable:
        exe = self.executables.get(handle)
        if exe is None:
            raise ProxyError(grpc.StatusCode.NOT_FOUND, f"unknown executable handle {handle}")
        return exe

    def loaded_executable_metadata(self, req):
        meta = self.executable(req.loaded_executable_handle).meta
        resp = ipb.LoadedExecutableMetadataResponse()
        for field in ("parameter_shardings", "output_shardings"):
            if meta[field] is not None:
                getattr(resp, field).shardings.extend(xla_data_pb2.OpSharding.FromString(b) for b in meta[field])
        for field in ("parameter_layouts", "output_layouts"):
            layouts = getattr(resp, field + "_list").layouts
            for minor_to_major in meta[field]:
                layouts.add(minor_to_major=minor_to_major)
        for kinds in meta["output_memory_kinds"]:
            resp.output_memory_kinds.memory_kind_lists.add(memory_kinds=kinds)
        resp.donated_input_indices.donated_input_indices.extend(sorted(meta["donated"]))
        resp.compiled_memory_stats_error.code = grpc.StatusCode.UNIMPLEMENTED.value[0]
        resp.compiled_memory_stats_error.message = "ifrt-sequencer does not report memory stats"
        resp.size_of_generated_code_in_bytes = meta["code_size"]
        return resp

    def loaded_executable_execute(self, req):
        exe = self.executable(req.loaded_executable_handle)
        if req.device_ids and tuple(req.device_ids) != exe.devices:
            raise unimplemented("execute on a device subset")
        metas = [self.array(h) for h in req.args_handles]
        for i in exe.donated:
            metas[i].deleted = True
        handles = list(req.result_array_handle) or [self.mint() for _ in exe.out_shardings]
        for h, sharding in zip(handles, exe.out_shardings):
            self.put_array(h, sharding)
        if exe.plugin is None:  # with fill_status (programs with side effects) the participants report completion
            fill_status = req.execute_options.fill_status
            done = self.seqr.append(
                "exec", (self.key(req.loaded_executable_handle), [self.key(h) for h in req.args_handles],
                         [self.key(h) for h in handles], fill_status),
                reply_from=self.seqr.owners(exe.devices) if fill_status else None)
            if fill_status:
                self.futures[req.result_status_handle] = done
        else:  # every worker takes part (orbax synchronizes all processes); the status future completes after all
            self.futures[req.result_status_handle] = self.seqr.append(
                "plugin", (exe.plugin, [self.key(h) for h in req.args_handles], [self.key(h) for h in handles],
                           [s for _, _, s in exe.meta["out_specs"]]),
                reply_from={w.index for w in self.seqr.workers})
        resp = ipb.LoadedExecutableExecuteResponse()
        if not req.result_array_handle:
            for (kind, shape, _), sharding, h in zip(exe.meta["out_specs"], exe.out_shardings, handles):
                out = resp.outputs.add(array_handle=h)
                out.shape.dims.extend(shape)
                out.dtype.kind = kind
                out.sharding.CopyFrom(sharding)
        return resp

    def loaded_executable_destruct(self, req):
        exe = self.executables.pop(req.loaded_executable_handle, None)
        if exe is None:
            raise ProxyError(grpc.StatusCode.NOT_FOUND, f"unknown executable {req.loaded_executable_handle}")
        if exe.plugin is None:
            self.seqr.append("exe_destruct", (self.key(req.loaded_executable_handle),))
        return ipb.LoadedExecutableDestructResponse()

    def handle(self, request):
        kind = request.WhichOneof("request")
        handler = getattr(self, kind.removesuffix("_request"), None)
        if handler is None:
            raise unimplemented(f"request type {kind}")
        return kind.replace("_request", "_response"), handler(getattr(request, kind))


def error_response(op_id, e: Exception) -> ipb.IfrtResponse:
    print(f"[sequencer] op {op_id} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    resp = ipb.IfrtResponse()
    resp.response_metadata.op_id = op_id
    if isinstance(e, ProxyError):
        resp.response_metadata.status.code = e.code.value[0]
    else:
        resp.response_metadata.status.code = grpc.StatusCode.INTERNAL.value[0]
    resp.response_metadata.status.message = f"{type(e).__name__}: {e}"
    return resp


class Service(gsvc.GrpcIfrtServiceServicer):
    def __init__(self, args):
        self.args = args
        self.current: asyncio.Future = asyncio.get_running_loop().create_future()
        self.workers_lost_at = time.monotonic()
        self.sessions: dict[int, Session] = {}
        self.session_ids = itertools.count(1)
        self.callbacks = Callbacks()

    async def run(self):
        """Run worker generations forever: when one fails, wait for a fresh set of workers (the launcher restarts
        them), recompile every live executable on it, and resume. Arrays of the failed generation are lost."""
        for generation in itertools.count():
            workers, device_info = await accept_workers(self.args.worker_port, self.args.num_workers)
            seqr = Sequencer(generation, workers, device_info, self.args.watchdog_timeout, self.args.compile_cache,
                             self.callbacks)
            print(f"[sequencer] generation {generation}: {len(workers)} workers, {len(device_info)} devices",
                  file=sys.stderr, flush=True)
            tasks = [asyncio.create_task(seqr.read_worker(w)) for w in workers]
            tasks.append(asyncio.create_task(seqr.watchdog()))
            try:
                await asyncio.gather(*(seqr.compile(exe) for session in self.sessions.values()
                                       for exe in session.executables.values() if exe.plugin is None))
                self.current.set_result(seqr)
            except ProxyError:
                pass
            await seqr.lost.wait()
            self.workers_lost_at = time.monotonic()
            self.current = asyncio.get_running_loop().create_future()
            for t in tasks:
                t.cancel()
            for w in workers:
                w.writer.close()

    async def GetVersion(self, request, context):
        lo = max(PROTOCOL_MIN, request.min_version.protocol_version)
        hi = min(PROTOCOL_MAX, request.max_version.protocol_version)
        if lo > hi:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"no common protocol version in [{lo},{hi}]")
        serdes = min(SERDES_MAX, request.max_version.ifrt_serdes_version_number)
        return gpb.GrpcGetVersionResponse(
            version=ipb.IfrtProxyVersion(protocol_version=hi, ifrt_serdes_version_number=serdes))

    async def IfrtSession(self, request_iterator, context):
        md = dict(context.invocation_metadata())
        meta = gpb.GrpcIfrtSessionMetadata.FromString(md["ifrt-proxy-grpc-ifrt-session-metadata-bin"])
        session = Session(next(self.session_ids), meta.version)
        self.sessions[session.id] = session
        responses: asyncio.Queue = asyncio.Queue()
        seq_num = itertools.count()

        async def complete(op_id, field, awaitable):
            try:
                msg = await awaitable
                resp = ipb.IfrtResponse()
                resp.response_metadata.op_id = op_id
                getattr(resp, field).CopyFrom(msg)
            except Exception as e:  # noqa: BLE001 - every failure must reach the client as a status
                resp = error_response(op_id, e)
            responses.put_nowait(resp)

        async def writer():
            while True:
                resp = await responses.get()
                resp.response_metadata.seq_num = next(seq_num)
                await context.write(resp)

        write_task = asyncio.create_task(writer())
        pending = set()
        try:
            async for request in request_iterator:
                op_id = request.request_metadata.op_id
                try:  # after a failure, wait for the launcher's replacement workers, but not forever
                    session.seqr = await asyncio.wait_for(
                        asyncio.shield(self.current),
                        max(0.0, self.workers_lost_at + self.args.watchdog_timeout - time.monotonic()))
                except TimeoutError:
                    responses.put_nowait(error_response(op_id, ProxyError(
                        grpc.StatusCode.UNAVAILABLE, f"no workers connected within {self.args.watchdog_timeout:.0f}s")))
                    continue
                try:
                    field, result = session.handle(request)
                except Exception as e:  # noqa: BLE001
                    responses.put_nowait(error_response(op_id, e))
                    continue
                if asyncio.iscoroutine(result):
                    task = asyncio.create_task(complete(op_id, field, result))
                    pending.add(task)
                    task.add_done_callback(pending.discard)
                    if request.WhichOneof("request").startswith("make_array"):
                        await task
                else:
                    resp = ipb.IfrtResponse()
                    resp.response_metadata.op_id = op_id
                    getattr(resp, field).CopyFrom(result)
                    responses.put_nowait(resp)
                await session.seqr.drain()
            await asyncio.gather(*pending)
            while not responses.empty():
                await asyncio.sleep(0)
        finally:
            write_task.cancel()
            del self.sessions[session.id]

    async def HostBufferStore(self, request_iterator, context):
        md = gpb.GrpcHostBufferStoreMetadata.FromString(
            dict(context.invocation_metadata())["ifrt-proxy-grpc-host-buffer-store-metadata-bin"])
        data = b"".join([r.data async for r in request_iterator])
        if len(data) != md.buffer_size:
            await context.abort(grpc.StatusCode.DATA_LOSS, f"got {len(data)} of {md.buffer_size} bytes")
        self.sessions[md.session_id].store_host_buffer(md.handle, data)
        return gpb.GrpcHostBufferStoreResponse()

    async def HostBufferLookup(self, request, context):
        data = await self.sessions[request.session_id].take_host_buffer(request.handle)
        chunk = 1 << 22
        if not data:
            yield gpb.GrpcHostBufferLookupResponse()
        for off in range(0, len(data), chunk):
            yield gpb.GrpcHostBufferLookupResponse(data=data[off:off + chunk])

    async def HostBufferDelete(self, request, context):
        self.sessions[request.session_id].host_buffers.pop(request.handle, None)
        return gpb.GrpcHostBufferDeleteResponse()


async def accept_workers(port: int, num_workers: int) -> tuple[list[Worker], list[dict]]:
    arrived: asyncio.Queue = asyncio.Queue()

    async def on_connect(reader, writer):
        arrived.put_nowait((reader, writer, await wire.read(reader)))

    server = await asyncio.start_server(on_connect, host="0.0.0.0", port=port)
    hellos = [await arrived.get() for _ in range(num_workers)]
    server.close()
    workers, device_info, host = [], None, {}
    for reader, writer, (kind, index, hostname, devices, info) in sorted(hellos, key=lambda h: h[2][1]):
        assert kind == "hello", kind
        workers.append(Worker(index, reader, writer, devices))
        host.update(dict.fromkeys(devices, hostname))
        if index == 0:
            device_info = info
    if [w.index for w in workers] != list(range(num_workers)):
        raise RuntimeError(f"worker indices {[w.index for w in workers]} are not 0..{num_workers - 1}")
    # Programs take devices in jax.devices() order (meshes, devices()[:k]); interleaved hosts silently turn
    # intra-node collectives into inter-node ones.
    hosts = [host[d["id"]] for d in device_info]
    runs = [h for prev, h in zip([None, *hosts], hosts) if h != prev]
    if len(runs) != len(set(runs)):
        raise RuntimeError(f"devices are not host-major: hosts in jax.devices() order run {runs}. Start the workers "
                           "with srun --distribution=block; an enclosing srun step exports SLURM_DISTRIBUTION=cyclic.")
    return workers, device_info


async def serve(args):
    # Serve the client right away; requests wait until a generation of workers is ready.
    service = Service(args)
    server = grpc.aio.server(options=[("grpc.max_send_message_length", -1),
                                      ("grpc.max_receive_message_length", -1)])
    gsvc.add_GrpcIfrtServiceServicer_to_server(service, server)
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("ifrt_sequencer.Callbacks", {
        "Serve": grpc.stream_stream_rpc_method_handler(service.callbacks.serve, request_deserializer=pickle.loads,
                                                       response_serializer=pickle.dumps)}),))
    server.add_insecure_port(f"0.0.0.0:{args.grpc_port}")
    await server.start()
    print(f"[sequencer] serving IFRT proxy on port {args.grpc_port}", file=sys.stderr, flush=True)
    await asyncio.gather(service.run(), server.wait_for_termination())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpc-port", type=int, required=True)
    parser.add_argument("--worker-port", type=int, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--watchdog-timeout", type=float, default=600.0)
    parser.add_argument("--compile-cache", required=True, help="directory for compiled executables")
    asyncio.run(serve(parser.parse_args()))


if __name__ == "__main__":
    main()
