"""Checkpoint as omegalax does (CheckpointManager, a `train_state` item with a PRNG key) through ifrt_sequencer's
handler, restore with other shardings, and check that stock orbax reads the result and writes what it reads.
python checkpoint_client.py ADDRESS DIR    (controller of a sequencer)
python checkpoint_client.py stock DIR      (plain JAX, 4 CPU devices; run by the controller)"""
import os
import subprocess
import sys

import numpy as np

mode, directory = sys.argv[1:3]
if mode != "stock":
    from ifrt_sequencer import client
    client.connect(mode)
import jax  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

HOST = {"layers": {0: {"w": np.arange(64, dtype=np.float32).reshape(8, 8)},
                   1: {"w": np.ones((8, 8), np.float32) * 3}},
        "step": np.arange(4, dtype=np.int32)}


def manager(handler):
    registry = ocp.handlers.DefaultCheckpointHandlerRegistry()
    registry.add("train_state", ocp.args.PyTreeSave, handler)
    registry.add("train_state", ocp.args.PyTreeRestore, handler)
    return ocp.CheckpointManager(directory, handler_registry=registry)


def state(seed, sharding):
    return {"params": jax.tree.map(lambda x: jax.device_put(x, sharding), HOST),
            "rng": jax.jit(lambda: jax.random.key(seed), out_shardings=NamedSharding(sharding.mesh, P()))()}


def check(restored, abstract, seed):
    for got, want, spec in zip(jax.tree.leaves(restored["params"]), jax.tree.leaves(HOST),
                               jax.tree.leaves(abstract["params"]), strict=True):
        assert got.sharding == spec.sharding, got.sharding
        np.testing.assert_array_equal(np.asarray(got), want)
    assert restored["rng"].dtype == abstract["rng"].dtype, restored["rng"].dtype
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(restored["rng"])),
                                  np.asarray(jax.random.key_data(jax.random.key(seed))))


devs = jax.devices()
auto = (jax.sharding.AxisType.Auto,)
a = NamedSharding(Mesh(np.array(devs), ("x",), axis_types=auto), P("x"))
mesh_b = Mesh(np.array(devs[::-1]), ("x",), axis_types=auto)
abstract = {"params": jax.tree.map(lambda x: jax.ShapeDtypeStruct(
                x.shape, x.dtype, sharding=NamedSharding(mesh_b, P(None, "x") if x.ndim == 2 else P("x"))), HOST),
            "rng": jax.ShapeDtypeStruct((), jax.random.key(0).dtype, sharding=NamedSharding(mesh_b, P()))}
restore_args = ocp.args.Composite(train_state=ocp.args.PyTreeRestore(
    abstract, restore_args=ocp.checkpoint_utils.construct_restore_args(abstract)))

if mode == "stock":
    with manager(ocp.handlers.PyTreeCheckpointHandler) as m:
        # Saved under the controller's NamedSharding, as multi-controller orbax records it.
        assert m.item_metadata(1)["train_state"]["params"]["layers"]["0"]["w"].sharding.partition_spec == ("x",)
        check(m.restore(1, args=restore_args)["train_state"], abstract, 1)
        m.save(2, args=ocp.args.Composite(train_state=ocp.args.PyTreeSave(state(2, a))))
    print("STOCK ok", flush=True)
    sys.exit(0)

from ifrt_sequencer import checkpoint  # noqa: E402

with manager(checkpoint.PyTreeCheckpointHandler) as m:
    m.save(1, args=ocp.args.Composite(train_state=ocp.args.PyTreeSave(state(1, a))))
    m.wait_until_finished()
    check(m.restore(1, args=restore_args)["train_state"], abstract, 1)
    stock = subprocess.run([sys.executable, __file__, "stock", directory], capture_output=True, text=True,
                           timeout=300, env=dict(os.environ, JAX_PLATFORMS="cpu",
                                                 XLA_FLAGS=f"--xla_force_host_platform_device_count={len(devs)}"))
    assert "STOCK ok" in stock.stdout, stock.stdout[-2000:] + stock.stderr[-4000:]
    m.reload()
    check(m.restore(2, args=restore_args)["train_state"], abstract, 2)
print("RESULT ok", flush=True)
os._exit(0)
