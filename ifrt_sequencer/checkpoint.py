"""Orbax PyTree checkpoints whose array data the workers write and read, so it never passes through the controller.

`PyTreeCheckpointHandler` stands in for orbax's under the sequencer: orbax on the controller keeps the bookkeeping
(temporary paths, step metadata, the OCDBT merge in `finalize`, commit) and the workers write orbax's PyTree format.
Register it for an item of a `CheckpointManager`, or wrap it in an `ocp.Checkpointer`.
"""
import base64
import dataclasses
import json

import jax
import numpy as np
import orbax.checkpoint as ocp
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


def _is_key(x) -> bool:
    return jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)


def _require_item_only(args, **canonical) -> None:
    extra = [f.name for f in dataclasses.fields(args) if f.name != "item" and getattr(args, f.name) is not f.default
             and (f.name not in canonical or getattr(args, f.name) != canonical[f.name])]
    if extra:
        raise NotImplementedError(f"{type(args).__name__}: only the item is supported, got {extra}")


def _mesh(sharding):
    """A NamedSharding's mesh and spec, so workers save under the sharding orbax records for stock restores."""
    if not isinstance(sharding, jax.sharding.NamedSharding):
        return None
    return dict(device_ids=np.vectorize(lambda d: d.id)(sharding.mesh.devices).tolist(),
                axis_names=list(sharding.mesh.axis_names),
                spec=[list(a) if isinstance(a, tuple) else a for a in sharding.spec])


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


class PyTreeCheckpointHandler(ocp.handlers.CheckpointHandler):
    """orbax's `PyTreeCheckpointHandler` for arrays held by the sequencer's workers. PRNG key arrays are written as
    orbax writes them (key data plus the key implementation). Restores go into the item's shardings; `save_args`,
    transforms and other `restore_args` are not supported."""

    def __init__(self):
        self._finalizer = ocp.handlers.PyTreeCheckpointHandler()

    @classmethod
    def typestr(cls) -> str:
        return ocp.handlers.PyTreeCheckpointHandler.typestr()  # same format, so stock orbax restores it

    def save(self, directory, args: ocp.args.PyTreeSave):
        _require_item_only(args)
        flat, _ = jax.tree_util.tree_flatten_with_path(args.item)
        leaves = [x for _, x in flat]
        _run({"op": "save", "path": str(directory), "paths": [[_key(e) for e in p] for p, _ in flat],
              "key_impls": [str(jax.random.key_impl(x)) if _is_key(x) else None for x in leaves],
              "meshes": [_mesh(x.sharding) for x in leaves]},
             [jax.random.key_data(x) if _is_key(x) else x for x in leaves])

    def finalize(self, directory):
        self._finalizer.finalize(directory)

    def restore(self, directory, args: ocp.args.PyTreeRestore):
        _require_item_only(args, restore_args=ocp.checkpoint_utils.construct_restore_args(args.item))
        flat, treedef = jax.tree_util.tree_flatten_with_path(args.item)
        leaves = [x for _, x in flat]
        # Key leaves come back as their key data (what orbax stores) and are wrapped here.
        physical = [jax.eval_shape(jax.random.key_data, x) if _is_key(x) else x for x in leaves]
        request = {"op": "restore", "path": str(directory), "paths": [[_key(e) for e in p] for p, _ in flat],
                   "outputs": [dict(kind=_kind(p.dtype), shape=list(p.shape),
                                    sharding=_sharding(x.sharding, len(p.shape)))
                               for x, p in zip(leaves, physical, strict=True)]}
        outs = _run(request, [], [jax.core.ShapedArray(p.shape, p.dtype) for p in physical],
                    [x.sharding for x in leaves])
        return jax.tree.unflatten(treedef, [jax.random.wrap_key_data(o, impl=x.dtype._impl.name) if _is_key(x) else o
                                            for x, o in zip(leaves, outs, strict=True)])

    def close(self):
        self._finalizer.close()

