"""Multi-controller JAX worker that replays the sequencer's op log in order.

Usage (one process per host or per GPU, inside a Slurm step): python -m ifrt_sequencer.worker --sequencer HOST:PORT
"""
import argparse
import collections
import itertools
import faulthandler
import importlib
import json
import os
import queue
import re
import signal
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import jax
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
from etils import epath
from jax._src import array as jax_array
from jax._src import core
from jax._src import sharding_impls
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax, xla_client
from jax._src.lib.mlir import ir

from ifrt_sequencer import wire
from ifrt_sequencer.pb import (dtype_pb2, hlo_pb2, sharding_pb2, sharding_serdes_pb2, xla_compiler_pb2,
                               xla_sharding_pb2)
from ifrt_sequencer.sequencer import EVEN, HLO, SINGLE

K = dtype_pb2.DTypeProto
KIND_TO_NP = {
    K.KIND_PRED: np.dtype(bool), K.KIND_S8: np.dtype(np.int8), K.KIND_S16: np.dtype(np.int16),
    K.KIND_S32: np.dtype(np.int32), K.KIND_S64: np.dtype(np.int64), K.KIND_U8: np.dtype(np.uint8),
    K.KIND_U16: np.dtype(np.uint16), K.KIND_U32: np.dtype(np.uint32), K.KIND_U64: np.dtype(np.uint64),
    K.KIND_F16: np.dtype(np.float16), K.KIND_F32: np.dtype(np.float32), K.KIND_F64: np.dtype(np.float64),
    K.KIND_BF16: np.dtype(ml_dtypes.bfloat16), K.KIND_C64: np.dtype(np.complex64),
    K.KIND_C128: np.dtype(np.complex128),
}
NP_TO_KIND = {v: k for k, v in KIND_TO_NP.items()}
MLIR_TO_NP = {
    "i1": np.dtype(bool), "i8": np.dtype(np.int8), "i16": np.dtype(np.int16), "i32": np.dtype(np.int32),
    "i64": np.dtype(np.int64), "ui8": np.dtype(np.uint8), "ui16": np.dtype(np.uint16),
    "ui32": np.dtype(np.uint32), "ui64": np.dtype(np.uint64), "f16": np.dtype(np.float16),
    "f32": np.dtype(np.float32), "f64": np.dtype(np.float64), "bf16": np.dtype(ml_dtypes.bfloat16),
    "complex<f32>": np.dtype(np.complex64), "complex<f64>": np.dtype(np.complex128),
}
COPY_SEMANTICS = {1: xla_client.ArrayCopySemantics.ALWAYS_COPY, 2: xla_client.ArrayCopySemantics.REUSE_INPUT,
                  3: xla_client.ArrayCopySemantics.DONATE_INPUT}
DEVICE_ATTRIBUTES = ("compute_capability", "core_count", "device_vendor", "slice_index")
HEARTBEAT_SECONDS = 1.0
# The controller (client.py) tags each callback's index with its callback set: (set id << 20) | index.
CALLBACK_INDEX = re.compile(r"(@xla_ffi(?:_partitioned)?_python_(?:cpu|gpu)_callback\b.*?index = )(\d+)( : ui64)")


def host_view(data: bytes, dt: np.dtype, shape, strides) -> np.ndarray:
    flat = np.frombuffer(data, dtype=np.uint8)
    if strides is None:
        return flat.view(dt).reshape(shape)
    return np.lib.stride_tricks.as_strided(flat.view(dt), shape, strides)


def host_bytes(host: np.ndarray, strides) -> bytes:
    if strides is None or strides == np.ascontiguousarray(host).strides:
        return np.ascontiguousarray(host).tobytes()
    size = sum((d - 1) * s for d, s in zip(host.shape, strides)) + host.dtype.itemsize if host.size else 0
    buf = np.zeros(size, np.uint8)
    np.lib.stride_tricks.as_strided(buf.view(host.dtype), host.shape, strides)[...] = host
    return buf.tobytes()


def main_result_types(mlir_text: str) -> list[tuple[tuple[int, ...], np.dtype]]:
    with jmlir.make_ir_context():
        module = ir.Module.parse(mlir_text)
        for op in module.body.operations:
            if ir.StringAttr(op.attributes["sym_name"]).value == "main":
                ftype = ir.FunctionType(ir.TypeAttr(op.attributes["function_type"]).value)
                return [(tuple(ir.RankedTensorType(t).shape), MLIR_TO_NP[str(ir.RankedTensorType(t).element_type)])
                        for t in ftype.results]
    raise ValueError("program has no main function")


def donated_parameters(exe) -> list[int]:
    module = hlo_pb2.HloModuleProto.FromString(exe.hlo_modules()[0].as_serialized_hlo_module_proto())
    return sorted({e.parameter_number for e in module.input_output_alias.entries}
                  | {e.parameter_number for e in module.buffer_donor.entries})


def nest(paths, leaves) -> dict:
    """The nested dicts orbax stores for leaves at these pytree key paths."""
    tree: dict = {}
    for path, leaf in zip(paths, leaves, strict=True):
        node = tree
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = leaf
    return tree


def compile_options(options: bytes) -> xla_client.CompileOptions:
    return xla_client.CompileOptions.ParseFromString(
        xla_compiler_pb2.XlaCompileOptionsProto.FromString(options).compile_options.SerializeToString())


def device_table() -> list[dict]:
    local = jax.local_devices()[0]
    kinds = [m.kind for m in local.addressable_memories()]
    attributes = {a: getattr(local, a) for a in DEVICE_ATTRIBUTES if hasattr(local, a)}
    runtime = f"jaxlib {jax.lib.__version__}; {local.client.platform_version}"
    return [dict(id=d.id, platform=d.client.platform, kind=d.device_kind, repr=repr(d), attributes=attributes,
                 memory_kinds=kinds, memory_ids=[d.id * len(kinds) + k for k in range(len(kinds))], runtime=runtime)
            for d in jax.devices()]


def hello() -> tuple:
    return ("hello", jax.process_index(), socket.gethostname(), [d.id for d in jax.local_devices()],
            device_table() if jax.process_index() == 0 else None)


class Worker:
    def __init__(self, conn: wire.Conn):
        self.conn = conn
        self.index = jax.process_index()
        self.client = jax.devices()[0].client
        self.devices = {d.id: d for d in jax.devices()}
        self.arrays: dict[int, jax.Array] = {}
        self.exes = {}
        self.exe_out: dict[int, list] = {}
        self.shardings = {}
        self.inbox: queue.SimpleQueue = queue.SimpleQueue()
        self.pending: collections.deque = collections.deque()
        self.pending_cv = threading.Condition()
        self.pool = ThreadPoolExecutor(8)
        self.applied = 0
        self.applying = None
        self.applying_since = None
        self.completed = 0
        self.transfers: list = []
        self.landed: dict[int, threading.Event] = collections.defaultdict(threading.Event)
        self.landed_lock = threading.Lock()
        self.callback_ids = itertools.count()
        self.callback_results: dict[int, list] = {}

    def fatal(self, seq, msg):
        try:
            self.conn.send(("error", seq, msg))
        finally:
            print(f"[worker {self.index}] fatal at seq {seq}: {msg}", file=sys.stderr, flush=True)
            os._exit(1)

    def read_loop(self):
        try:
            while True:
                msg = self.conn.recv()
                if msg[0] == "abort":
                    print(f"[worker {self.index}] abort: {msg[1]}", file=sys.stderr, flush=True)
                    os._exit(1)
                if msg[0] == "landed":
                    with self.landed_lock:
                        self.landed[msg[1]].set()
                    continue
                if msg[0] == "callback_result":
                    _, call_id, results, error = msg
                    waiter = self.callback_results[call_id]
                    waiter[1:] = [results, error]
                    waiter[0].set()
                    continue
                self.inbox.put(msg)
        except Exception as e:  # noqa: BLE001
            print(f"[worker {self.index}] lost sequencer: {e!r}", file=sys.stderr, flush=True)
            os._exit(1)

    def heartbeat_loop(self):
        while True:
            time.sleep(HEARTBEAT_SECONDS)
            now = time.monotonic()
            with self.pending_cv:
                pending_age = now - self.pending[0][2] if self.pending else None
            applying_since = self.applying_since
            in_use = max((d.memory_stats() or {}).get("bytes_in_use", 0) for d in jax.local_devices())
            self.conn.send(("progress", self.applied, self.applying,
                            None if applying_since is None else now - applying_since, self.completed,
                            pending_age, len(self.arrays), in_use))

    def completion_loop(self):
        while True:
            with self.pending_cv:
                while not self.pending:
                    self.pending_cv.wait()
                seq, token, _ = self.pending[0]
            try:
                token.block_until_ready()
            except Exception:  # noqa: BLE001
                self.fatal(seq, traceback.format_exc())
            with self.pending_cv:
                self.pending.popleft()
                self.completed = seq

    def run(self):
        for target in (self.read_loop, self.heartbeat_loop, self.completion_loop):
            threading.Thread(target=target, daemon=True).start()
        while True:
            seq, op, args, payload = self.inbox.get()
            if seq != self.applied + 1:
                self.fatal(seq, f"sequence gap: expected {self.applied + 1}, got {seq}")
            self.applying, self.applying_since = seq, time.monotonic()
            try:
                getattr(self, "op_" + op)(seq, payload, *args)
            except Exception:  # noqa: BLE001
                self.fatal(seq, traceback.format_exc())
            self.applying_since = None
            self.applying = None
            self.applied = seq

    def reply(self, seq, value):
        self.conn.send(("reply", seq, value))

    def reply_async(self, seq, fn):
        def task():
            try:
                self.reply(seq, fn())
            except Exception:  # noqa: BLE001
                self.fatal(seq, traceback.format_exc())
        self.pool.submit(task)

    def sharding(self, data: bytes):
        sharding = self.shardings.get(data)
        if sharding is not None:
            return sharding
        s = sharding_pb2.ShardingProto.FromString(data).serialized_sharding
        if s.type_name == SINGLE:
            p = sharding_serdes_pb2.SingleDeviceShardingProto.FromString(s.data)
            sharding = jax.sharding.SingleDeviceSharding(self.devices[p.device_id], memory_kind=p.memory_kind or None)
        elif s.type_name == HLO:
            p = xla_sharding_pb2.HloShardingProto.FromString(s.data)
            op = xla_client.OpSharding()
            op.ParseFromString(p.xla_op_sharding.SerializeToString())
            sharding = sharding_impls.GSPMDSharding(tuple(self.devices[i] for i in p.devices.device_ids), op,
                                                    memory_kind=p.memory_kind or None)
        elif s.type_name == EVEN:
            p = sharding_serdes_pb2.ConcreteEvenShardingProto.FromString(s.data)
            if not p.is_fully_replicated:
                raise NotImplementedError("non-replicated ConcreteEvenSharding")
            sharding = sharding_impls.GSPMDSharding.get_replicated(
                tuple(self.devices[i] for i in p.devices.device_ids), memory_kind=p.memory_kind or None)
        else:
            raise NotImplementedError(f"sharding type {s.type_name}")
        self.shardings[data] = sharding
        return sharding

    @staticmethod
    def placeholder(shape, dtype, sharding):
        return jax_array.ArrayImpl(core.ShapedArray(shape, dtype), sharding, [], committed=True)

    def op_put(self, seq, payload, key, kind, shape, strides, sharding_data):
        dt = KIND_TO_NP[kind]
        sharding = self.sharding(sharding_data)
        if payload is None:
            self.arrays[key] = self.placeholder(shape, dt, sharding)
            return
        host = host_view(payload, dt, shape, strides)
        self.arrays[key] = jax.make_array_from_callback(shape, sharding, lambda index: host[index])

    def op_put_shards(self, seq, payload, key, kind, shape, sharding_data):
        sharding = self.sharding(sharding_data)
        devices = sharding._device_assignment
        shards = [jax.device_put(host_view(data, KIND_TO_NP[shard_kind], shard_shape, strides), devices[i])
                  for i, shard_kind, shard_shape, strides, data in payload or ()]
        self.arrays[key] = jax.make_array_from_single_device_arrays(shape, sharding, shards, dtype=KIND_TO_NP[kind])

    def op_assemble(self, seq, payload, key, shard_keys, kind, shape, sharding_data):
        sharding = self.sharding(sharding_data)
        shards = [a for a in (self.arrays[k] for k in shard_keys) if a.is_fully_addressable]
        self.arrays[key] = jax.make_array_from_single_device_arrays(shape, sharding, shards, dtype=KIND_TO_NP[kind])

    def op_disassemble(self, seq, payload, key, out_keys):
        arr = self.arrays[key]
        local = {s.device.id: s.data for s in arr.addressable_shards}
        shard_shape = arr.sharding.shard_shape(arr.shape)
        for k, d in zip(out_keys, arr.sharding._device_assignment, strict=True):
            self.arrays[k] = local[d.id] if d.id in local else self.placeholder(
                shard_shape, arr.dtype, jax.sharding.SingleDeviceSharding(d))

    def op_replicated_shard(self, seq, payload, key, out_key):
        arr = self.arrays[key]
        d = arr.sharding._device_assignment[0]
        local = {s.device.id: s.data for s in arr.addressable_shards}
        self.arrays[out_key] = local[d.id] if d.id in local else self.placeholder(
            arr.shape, arr.dtype, jax.sharding.SingleDeviceSharding(d))

    def await_transfers(self):
        # PjRt launches cross-host transfers from its per-device threads but a single-device program on this thread,
        # so a later program could reach the GPU before an earlier transfer and deadlock against a peer that launched
        # in log order. PjRt exposes no launch signal, so wait until this worker's transfers have landed.
        while self.transfers:
            self.transfers.pop(0)()

    def op_copy(self, seq, payload, keys, dst_ids, semantics, out_keys, out_shardings):
        self.await_transfers()
        arrays = [self.arrays[k] for k in keys]
        dst = _jax.DeviceList(tuple(self.devices[i] for i in dst_ids))
        shardings = [self.sharding(s) for s in out_shardings]
        pairs = [(s.id, d) for a in arrays for s, d in zip(a.sharding._device_assignment, dst_ids, strict=True)]
        sends = any(self.owns([s]) and not self.owns([d]) for s, d in pairs)
        received = {self.devices[d] for s, d in pairs if self.owns([d]) and not self.owns([s])}
        outs = xla_client.batched_copy_array_to_devices_with_sharding(
            arrays, [dst] * len(arrays), shardings, [COPY_SEMANTICS[semantics]] * len(arrays))
        for k, out in zip(out_keys, outs, strict=True):
            self.arrays[k] = out
        if received:
            shards = [s.data for out in outs for s in out.addressable_shards if s.device in received]
            self.reply_async(seq, lambda: [s.block_until_ready() for s in shards] and None)
            self.transfers.append(lambda: [s.block_until_ready() for s in shards])
        if sends:
            self.transfers.append(lambda: self.wait_landed(out_keys[0]))

    def wait_landed(self, key):
        with self.landed_lock:
            event = self.landed[key]
        event.wait()
        with self.landed_lock:
            del self.landed[key]

    def op_remap(self, seq, payload, key, out_key, out_ids):
        arr = self.arrays[key]
        devices = tuple(self.devices[i] for i in out_ids)
        hlo = arr.sharding._to_xla_hlo_sharding(arr.ndim)
        if hlo.is_replicated():
            sharding = sharding_impls.GSPMDSharding.get_replicated(devices, memory_kind=arr.sharding.memory_kind)
        else:  # the same tiles on the same devices, numbered by their position in the new device list
            position = {d.id: i for i, d in enumerate(devices)}
            src = arr.sharding._device_assignment
            op = hlo.to_proto()
            op.iota_reshape_dims, op.iota_transpose_perm = [], []
            op.tile_assignment_devices = [position[src[p].id] for p in hlo.tile_assignment_devices()]
            sharding = sharding_impls.GSPMDSharding(devices, op, memory_kind=arr.sharding.memory_kind)
        local = {s.device.id: s.data for s in arr.addressable_shards}
        self.arrays[out_key] = jax.make_array_from_single_device_arrays(
            arr.shape, sharding, [local[d.id] for d in devices if d.id in local], dtype=arr.dtype)

    def owns(self, device_ids) -> bool:
        return any(self.devices[d].process_index == self.index for d in device_ids)

    def op_fetch(self, seq, payload, key, device_id, strides):
        if not self.owns([device_id]):
            return
        (shard,) = [s.data for s in self.arrays[key].addressable_shards if s.device.id == device_id]
        self.reply_async(seq, lambda: host_bytes(np.asarray(shard), strides))

    def op_ready(self, seq, payload, keys):
        shards = [s.data for k in keys for s in self.arrays[k].addressable_shards]
        if not shards:
            return
        self.reply_async(seq, lambda: [s.block_until_ready() for s in shards] and None)

    def op_delete(self, seq, payload, keys):
        for k in keys:
            self.arrays[k].delete()

    def op_destruct(self, seq, payload, keys):
        for k in keys:
            del self.arrays[k]

    def op_layout(self, seq, payload, kind, dims, device_id, memory_kind):
        if not self.owns([device_id]):
            return
        if memory_kind not in ("", "device"):
            raise NotImplementedError(f"default layout for memory kind {memory_kind}")
        layout = self.client.get_default_layout(KIND_TO_NP[kind], dims, self.devices[device_id])
        (serialized,) = layout.__getstate__()
        self.reply(seq, serialized)

    def host_callbacks(self, mlir_text: str) -> tuple[str, list]:
        """Renumber tagged callback indices 0.. and return a forwarder to the controller for each."""
        tagged = sorted({int(m.group(2)) for m in CALLBACK_INDEX.finditer(mlir_text)})
        local = {t: i for i, t in enumerate(tagged)}
        mlir_text = CALLBACK_INDEX.sub(lambda m: f"{m.group(1)}{local[int(m.group(2))]}{m.group(3)}", mlir_text)
        return mlir_text, [self.forwarder(t >> 20, t & 0xFFFFF) for t in tagged]

    def forwarder(self, cid: int, index: int):
        def call(*operands):
            call_id = next(self.callback_ids)
            waiter = self.callback_results[call_id] = [threading.Event(), None, None]
            self.conn.send(("callback", call_id, cid, index, [np.asarray(x) for x in operands]))
            waiter[0].wait()
            del self.callback_results[call_id]
            if waiter[2] is not None:
                raise RuntimeError(f"host callback failed in the controller: {waiter[2]}")
            return tuple(waiter[1])  # XLA's callback handler takes a tuple, not a list
        return call

    def op_compile(self, seq, payload, device_ids):
        if payload is None:
            return
        program, options = payload
        mlir_text, callbacks = self.host_callbacks(xla_client._xla.mlir.deserialize_portable_artifact(program))
        with jmlir.make_ir_context():  # only the ir.Module overload takes host callbacks
            exe = self.client.compile_and_load(ir.Module.parse(mlir_text),
                                               _jax.DeviceList(tuple(self.devices[i] for i in device_ids)),
                                               compile_options(options), host_callbacks=callbacks)
        self.reply(seq, self.client.serialize_executable(exe))

    def op_load(self, seq, payload, key, options, device_ids):
        if payload is None:
            return
        program, binary = payload
        devices = tuple(self.devices[i] for i in device_ids)
        mlir_text, callbacks = self.host_callbacks(xla_client._xla.mlir.deserialize_portable_artifact(program))
        exe = self.client.deserialize_executable(binary, _jax.DeviceList(devices), compile_options(options),
                                                 host_callbacks=callbacks)
        self.exes[key] = exe
        result_types = main_result_types(mlir_text)
        op_shardings = exe.get_output_shardings()
        memory_kinds = exe.get_output_memory_kinds()[0]
        out_specs = []
        for i, (shape, dt) in enumerate(result_types):
            sp = sharding_pb2.ShardingProto()
            if op_shardings is None:
                sp.serialized_sharding.type_name = SINGLE
                sp.serialized_sharding.data = sharding_serdes_pb2.SingleDeviceShardingProto(
                    device_id=devices[0].id, memory_kind=memory_kinds[i]).SerializeToString()
            else:
                p = xla_sharding_pb2.HloShardingProto(memory_kind=memory_kinds[i])
                p.devices.device_ids.extend(device_ids)
                p.xla_op_sharding.ParseFromString(op_shardings[i].SerializeToString())
                sp.serialized_sharding.type_name = HLO
                sp.serialized_sharding.data = p.SerializeToString()
            out_specs.append((NP_TO_KIND[dt], shape, sp.SerializeToString()))

        def layouts(getter):
            out = []
            for layout in getter():
                xl = layout._xla_layout()
                if xl.tiling():
                    raise NotImplementedError(f"tiled layout {xl}")
                out.append(list(xl.minor_to_major()))
            return out

        param_shardings = exe.get_parameter_shardings()
        self.reply(seq, dict(
            name=exe.hlo_modules()[0].name, fingerprint=exe.fingerprint, out_specs=out_specs,
            parameter_shardings=None if param_shardings is None else [s.SerializeToString() for s in param_shardings],
            output_shardings=None if op_shardings is None else [s.SerializeToString() for s in op_shardings],
            parameter_layouts=layouts(exe.get_parameter_layouts), output_layouts=layouts(exe.get_output_layouts),
            output_memory_kinds=exe.get_output_memory_kinds(), donated=donated_parameters(exe),
            code_size=exe.size_of_generated_code_in_bytes()))

    def op_exe_meta(self, seq, payload, key, out_specs):
        self.exe_out[key] = [(core.ShapedArray(shape, KIND_TO_NP[kind]), self.sharding(sp))
                             for kind, shape, sp in out_specs]

    def op_exec(self, seq, payload, key, arg_keys, out_keys, report):
        outs = self.exe_out[key]
        exe = self.exes.get(key)
        if exe is None:
            for k, (aval, sharding) in zip(out_keys, outs, strict=True):
                self.arrays[k] = jax_array.ArrayImpl(aval, sharding, [], committed=True)
            return
        self.await_transfers()
        results = exe.execute_sharded([self.arrays[k] for k in arg_keys], with_tokens=True)
        token = results.consume_token()
        for k, (aval, sharding), shards in zip(out_keys, outs, results.disassemble_into_single_device_arrays(),
                                               strict=True):
            self.arrays[k] = jax_array.ArrayImpl(aval, sharding, shards, committed=True)
        with self.pending_cv:
            self.pending.append((seq, token, time.monotonic()))
            self.pending_cv.notify()
        if report:
            self.reply_async(seq, token.block_until_ready)

    def op_plugin(self, seq, payload, request, arg_keys, out_keys, out_shardings):
        # orbax's handler without its Checkpointer: the controller's orbax made the directory and finalizes it.
        request = json.loads(request)
        paths = [tuple(p) for p in request["paths"]]
        handler = ocp.PyTreeCheckpointHandler()
        if request["op"] == "save":
            self.await_transfers()
            leaves = [self.named(self.arrays[k], mesh) for k, mesh in zip(arg_keys, request["meshes"], strict=True)]
            leaves = [x if impl is None else jax.random.wrap_key_data(x, impl=impl)
                      for x, impl in zip(leaves, request["key_impls"], strict=True)]
            handler.save(epath.Path(request["path"]), args=ocp.args.PyTreeSave(nest(paths, leaves)))
        else:
            target = nest(paths, [jax.ShapeDtypeStruct(tuple(o["shape"]), KIND_TO_NP[o["kind"]],
                                                       sharding=self.sharding(s))
                                  for o, s in zip(request["outputs"], out_shardings, strict=True)])
            restored = handler.restore(epath.Path(request["path"]), args=ocp.args.PyTreeRestore(
                target, restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
            for k, path in zip(out_keys, paths, strict=True):
                leaf = restored
                for key in path:
                    leaf = leaf[key]
                # orbax wraps key data saved from a PRNG key array; the controller holds the key data.
                is_key = jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                self.arrays[k] = jax.random.key_data(leaf) if is_key else leaf
        handler.close()
        self.reply(seq, None)

    def named(self, arr, mesh):
        """`arr` under the controller's NamedSharding (same layout, no copy)."""
        if mesh is None:
            return arr
        sharding = jax.sharding.NamedSharding(
            jax.sharding.Mesh(np.vectorize(self.devices.get, otypes=[object])(np.array(mesh["device_ids"])),
                              tuple(mesh["axis_names"])),
            jax.sharding.PartitionSpec(*(tuple(a) if isinstance(a, list) else a for a in mesh["spec"])),
            memory_kind=arr.sharding.memory_kind)
        assert sharding.is_equivalent_to(arr.sharding, arr.ndim), (sharding, arr.sharding)
        shards = {s.device: s.data for s in arr.addressable_shards}
        return jax_array.ArrayImpl(arr.aval, sharding, [shards[d] for d in sharding._addressable_device_assignment],
                                   committed=True)

    def op_exe_destruct(self, seq, payload, key):
        self.exes.pop(key, None)
        del self.exe_out[key]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequencer", required=True, help="HOST:PORT of the sequencer's worker port")
    args = parser.parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    jax.distributed.initialize()
    if jax.devices()[0].platform == "gpu":
        # Programs with Pallas Mosaic GPU kernels compile here: this registers the mosaic_gpu custom call, its MLIR
        # passes and the CUDA paths they need (in a stock JAX process the kernel's own import does it).
        importlib.import_module("jax.experimental.mosaic.gpu")
    conn = wire.Conn(args.sequencer)
    conn.send(hello())
    Worker(conn).run()


if __name__ == "__main__":
    main()
