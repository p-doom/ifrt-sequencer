"""Randomized soak: concurrent programs on overlapping and disjoint meshes plus cross-mesh copies, checked
against numpy. python soak_client.py ADDRESS SEED OPS THREADS [--copies]"""
import json
import os
import sys
import threading
import time

import numpy as np

from ifrt_sequencer import client

address, seed, num_ops, num_threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
copies = "--copies" in sys.argv
client.connect(address)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

devs = jax.devices()
rng = np.random.default_rng(seed)
auto = (jax.sharding.AxisType.Auto,)
sizes = [s for s in (1, 2, 4, 8, 16, 32, 64) if s <= len(devs)]
meshes = []
for _ in range(8):
    size = int(rng.choice(sizes))
    meshes.append(Mesh(np.array([devs[i] for i in rng.choice(len(devs), size, replace=False)]), ("x",),
                       axis_types=auto))
ROWS = 64


def program(mesh):
    s = NamedSharding(mesh, P("x"))
    return s, jax.jit(lambda a: a + jnp.sum(a, axis=0, keepdims=True) * 0.0 + 1.0, out_shardings=s)


programs = [program(m) for m in meshes]
errors, done = [], [0]
lock = threading.Lock()


def worker(tid):
    r = np.random.default_rng(seed * 1000 + tid)
    state = {}
    try:
        for _ in range(num_ops // num_threads):
            i = int(r.integers(len(meshes)))
            sharding, fn = programs[i]
            n = meshes[i].devices.size
            if i not in state or r.random() < 0.1:
                base = float(r.integers(100))
                state[i] = (jax.device_put(np.full((ROWS * n, 16), base, np.float32), sharding), base)
            arr, val = state[i]
            k = int(r.integers(1, 4))
            for _ in range(k):
                arr = fn(arr)
            val += k
            state[i] = (arr, val)
            if copies:
                j = int(r.integers(len(meshes)))
                if j != i and meshes[j].devices.size == n:
                    state[j] = (jax.device_put(arr, programs[j][0]), val)
            if r.random() < 0.2:
                got = np.asarray(arr)
                if not np.all(got == val):
                    raise AssertionError(f"mesh {i}: expected {val}, got {np.unique(got)[:4]}")
            with lock:
                done[0] += 1
    except Exception as e:  # noqa: BLE001
        errors.append(f"{type(e).__name__}: {str(e)[:300]}")


t0 = time.monotonic()
threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("RESULT " + json.dumps(dict(seed=seed, devices=len(devs), ops_done=done[0], errors=errors,
                                  seconds=time.monotonic() - t0, mesh_sizes=[m.devices.size for m in meshes])),
      flush=True)
os._exit(0)
