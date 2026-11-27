"""Save a sharded pytree with ifrt_sequencer.checkpoint, restore it with other shardings, compare against numpy.
python checkpoint_client.py ADDRESS DIR"""
import os
import sys

import numpy as np

from ifrt_sequencer import client

client.connect(sys.argv[1])
import jax  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from ifrt_sequencer import checkpoint  # noqa: E402

devs = jax.devices()
auto = (jax.sharding.AxisType.Auto,)
a = NamedSharding(Mesh(np.array(devs), ("x",), axis_types=auto), P("x"))
mesh_b = Mesh(np.array(devs[::-1]), ("x",), axis_types=auto)
host = {"layers": {0: {"w": np.arange(64, dtype=np.float32).reshape(8, 8)},
                   1: {"w": np.ones((8, 8), np.float32) * 3}},
        "step": np.arange(4, dtype=np.int32)}
tree = jax.tree.map(lambda x: jax.device_put(x, a), host)
checkpoint.save(os.path.join(sys.argv[2], "ckpt"), tree)
abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(
    x.shape, x.dtype, sharding=NamedSharding(mesh_b, P(None, "x") if x.ndim == 2 else P("x"))), host)
out = checkpoint.restore(os.path.join(sys.argv[2], "ckpt"), abstract)
for got, want, spec in zip(jax.tree.leaves(out), jax.tree.leaves(host), jax.tree.leaves(abstract), strict=True):
    assert got.sharding == spec.sharding, got.sharding
    np.testing.assert_array_equal(np.asarray(got), want)
print("RESULT ok", flush=True)
os._exit(0)
