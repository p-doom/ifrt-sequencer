"""Host callbacks on a GPU sequencer: jax.debug.print and io_callback run in this process.
python callback_client.py ADDRESS   (needs GPU workers: JAX runs callbacks on the controller's local CPU backend)"""
import os
import sys

import numpy as np

from ifrt_sequencer import client

client.connect(sys.argv[1])
import jax  # noqa: E402
from jax.experimental import io_callback  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

seen = []


def record(v):
    seen.append(np.array(v))
    return np.asarray(v) * 3


def f(x):
    jax.debug.print("x0={}", x[0])
    return x * 2 + io_callback(record, jax.ShapeDtypeStruct(x.shape, x.dtype), x)


s = NamedSharding(Mesh(np.array(jax.devices()), ("x",)), P("x"))
x = np.arange(4 * jax.device_count(), dtype=np.float32)
out = np.asarray(jax.jit(f, out_shardings=s)(jax.device_put(x, s)))
assert np.array_equal(out, x * 5), out
assert len(seen) == 1 and np.array_equal(seen[0], x), seen
print("RESULT ok", flush=True)
os._exit(0)
