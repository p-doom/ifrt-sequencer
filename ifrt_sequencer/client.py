"""Point this process's JAX at a sequencer. Call before the first JAX backend use."""
import itertools
import os
import pickle
import queue
import threading

import grpc
import jax
import numpy as np
from jax._src import compiler, xla_bridge
from jax._src.lib.mlir import ir
from jax.extend.backend import ifrt_proxy

CONNECT_TIMEOUT_SECONDS = 300
CALLBACK_TARGETS = {f"xla_ffi{p}_python_{d}_callback" for p in ("", "_partitioned") for d in ("cpu", "gpu")}


def connect(address: str) -> None:
    # OSS jaxlib's proxy client defaults to ALTS credentials (xla/python/ifrt_proxy/common/grpc_credentials.cc).
    os.environ["IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS"] = "true"
    options = ifrt_proxy.ClientConnectionOptions()
    options.connection_timeout_in_seconds = CONNECT_TIMEOUT_SECONDS  # the sequencer may still be starting
    proxy = ifrt_proxy.get_client(f"grpc://{address}", options)
    # JAX resolves the device platform "gpu" to the backend named "cuda", so the proxy must be registered under
    # that name, after installed plugins (which register "cuda" themselves) are discovered.
    platform = {"gpu": "cuda", "cpu": "cpu"}[proxy.platform]
    xla_bridge._discover_and_register_pjrt_plugins()
    xla_bridge.register_backend_factory(platform, lambda: proxy, priority=1000)
    jax.config.update("jax_platforms", platform if platform == "cpu" else f"{platform},cpu")
    if platform != "cpu":  # JAX runs callbacks on the "cpu" backend; with a CPU proxy that is the proxy itself
        _serve_host_callbacks(proxy, address)


def _serve_host_callbacks(proxy, address: str) -> None:
    """Host callbacks (jax.debug.print, io_callback) run here, in the controller. The proxy client cannot ship
    them, so they are kept here: each compile's callback indices are tagged with a callback set id, workers
    forward calls to the sequencer, and this thread runs them and returns the results."""
    callbacks: dict[int, list] = {}
    set_ids = itertools.count(1)
    outbox: queue.SimpleQueue = queue.SimpleQueue()
    stream = grpc.insecure_channel(address).stream_stream(
        "/ifrt_sequencer.Callbacks/Serve", request_serializer=pickle.dumps, response_deserializer=pickle.loads)

    def serve():
        for call, cid, index, operands in stream(iter(outbox.get, None)):
            try:
                outbox.put(("result", call, [np.asarray(r) for r in callbacks[cid][index](*operands)], None))
            except Exception as e:  # noqa: BLE001 - the worker raises it inside the program's execution
                outbox.put(("result", call, None, repr(e)))

    threading.Thread(target=serve, daemon=True, name="ifrt_sequencer_host_callbacks").start()
    compile_and_load = compiler.backend_compile_and_load

    def compile_and_load_tagged(backend, module, executable_devices, options, host_callbacks):
        if backend is proxy and host_callbacks:
            cid = next(set_ids)
            _tag_callbacks(module, cid)
            callbacks[cid] = list(host_callbacks)
            outbox.put(("register", cid))
            host_callbacks = []
        return compile_and_load(backend, module, executable_devices, options, host_callbacks)

    compiler.backend_compile_and_load = compile_and_load_tagged


def _tag_callbacks(module: ir.Module, cid: int) -> None:
    def walk(op):
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    inner = inner.operation
                    if (inner.name == "stablehlo.custom_call"
                            and ir.StringAttr(inner.attributes["call_target_name"]).value in CALLBACK_TARGETS):
                        index = ir.IntegerAttr(ir.DictAttr(inner.attributes["mhlo.backend_config"])["index"]).value
                        inner.attributes["mhlo.backend_config"] = ir.DictAttr.get(
                            {"index": ir.IntegerAttr.get(ir.IntegerType.get_unsigned(64), (cid << 20) | index)})
                    walk(inner)

    with module.context:
        walk(module.operation)
