"""Orbax PyTree checkpoints written and read by the workers, so the data never passes through the controller.

The on-disk format is orbax's PyTreeCheckpointHandler format: `save` writes what `ocp.args.PyTreeSave` writes, and
`restore` reads such a checkpoint (for example the `train_state` item of an omegalax checkpoint step).
"""
import base64
import json

import jax
import numpy as np
from jax.extend import ifrt_programs
from jax.interpreters import pxla

from ifrt_sequencer.pb import dtype_pb2, sharding_pb2, xla_sharding_pb2

_programs = ifrt_programs.ifrt_programs


def _key(entry):
    for attr in ("key", "name", "idx"):
        if hasattr(entry, attr):
            return getattr(entry, attr)
    raise TypeError(f"unsupported pytree path entry {entry!r}")


def _sharding(sharding: jax.sharding.Sharding, ndim: int) -> str:
    p = xla_sharding_pb2.HloShardingProto(memory_kind=sharding.memory_kind or "")
    p.devices.device_ids.extend(d.id for d in sharding._device_assignment)
    p.xla_op_sharding.ParseFromString(sharding._to_xla_hlo_sharding(ndim).to_proto().SerializeToString())
    sp = sharding_pb2.ShardingProto()
    sp.serialized_sharding.type_name = "xla::ifrt::HloSharding"
    sp.serialized_sharding.data = p.SerializeToString()
    return base64.b64encode(sp.SerializeToString()).decode()


def _kind(dtype) -> int:
    name = {"bool": "PRED", "bfloat16": "BF16"}.get(np.dtype(dtype).name)
    if name is None:
        name = {"i": "S", "u": "U", "f": "F", "c": "C"}[np.dtype(dtype).kind] + str(8 * np.dtype(dtype).itemsize)
    return dtype_pb2.DTypeProto.Kind.Value("KIND_" + name)


def _run(request: dict, args, out_avals=(), out_shardings=()):
    devices = {d for leaf in args for d in leaf.sharding._device_assignment}
    devices |= {d for s in out_shardings for d in s._device_assignment}
    request["devices"] = sorted(d.id for d in devices)
    client = jax.devices()[0].client
    exe = client.compile_ifrt_program(_programs.make_plugin_program(json.dumps(request)),
                                      _programs.make_plugin_compile_options())
    results = exe.execute_sharded(list(args), with_tokens=True)
    outs = results.consume_with_handlers(
        pxla.global_avals_to_results_handler(list(out_avals), list(out_shardings), True).handlers)
    results.consume_token().block_until_ready()
    return outs


def save(path: str, tree) -> None:
    """Blocks until every worker has written its shards of `tree` to `path`."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    _run({"op": "save", "path": str(path), "paths": [[_key(e) for e in p] for p, _ in flat]}, [x for _, x in flat])


def restore(path: str, abstract_tree):
    """`abstract_tree` holds jax.ShapeDtypeStruct leaves with shardings; returns the restored tree."""
    flat, treedef = jax.tree_util.tree_flatten_with_path(abstract_tree)
    leaves = [x for _, x in flat]
    request = {"op": "restore", "path": str(path), "paths": [[_key(e) for e in p] for p, _ in flat],
               "outputs": [dict(kind=_kind(x.dtype), shape=list(x.shape), sharding=_sharding(x.sharding, len(x.shape)))
                           for x in leaves]}
    outs = _run(request, [], [jax.core.ShapedArray(x.shape, x.dtype) for x in leaves], [x.sharding for x in leaves])
    return jax.tree.unflatten(treedef, outs)
