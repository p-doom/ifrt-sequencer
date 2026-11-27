"""Controller for fail-stop tests: runs work until JAX raises, then prints the error and elapsed seconds."""
import json
import os
import sys
import time

import numpy as np

from ifrt_sequencer import client

scenario, address = sys.argv[1], sys.argv[2]
client.connect(address)
import jax  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

devs = jax.devices()
auto = (jax.sharding.AxisType.Auto,)


def report(**kw):
    print("RESULT " + json.dumps(kw), flush=True)
    os._exit(0)


if scenario == "kill":
    mesh = Mesh(np.array(devs), ("x",), axis_types=auto)
    f = jax.jit(lambda v: v + v.sum(), out_shardings=NamedSharding(mesh, P("x")))
    v = jax.device_put(np.ones((len(devs) * 4,), np.float32), NamedSharding(mesh, P("x")))
    float(f(v).sum())
    print("READY", flush=True)
    t0 = None
    try:
        while True:
            v = f(v)
            float(v[0])
            if t0 is None and os.path.exists(sys.argv[3]):
                t0 = time.monotonic()
    except jax.errors.JaxRuntimeError as e:
        error, seconds_after_kill, t1 = str(e)[:300], time.monotonic() - t0 if t0 else None, time.monotonic()
    try:  # no replacement workers come: a new request must fail, not wait forever
        float(f(jax.device_put(np.ones((len(devs) * 4,), np.float32), NamedSharding(mesh, P("x"))))[0])
        next_error = None
    except jax.errors.JaxRuntimeError as e:
        next_error = str(e)[:300]
    report(error=error, seconds_after_kill=seconds_after_kill, next_error=next_error,
           next_seconds=time.monotonic() - t1)

if scenario == "reorder":
    # Independent programs on overlapping device sets; with a sequencer their order is identical everywhere.
    meshes = [Mesh(np.array(devs[i:] + devs[:i]), ("x",), axis_types=auto) for i in range(len(devs))]
    fns, inputs = [], []
    for m in meshes:
        fns.append(jax.jit(lambda v: v.sum(), out_shardings=NamedSharding(m, P())))
        inputs.append(jax.device_put(np.ones((len(devs) * 4,), np.float32), NamedSharding(m, P("x"))))
    t0 = time.monotonic()
    try:
        for rnd in range(int(sys.argv[3])):
            outs = [f(x) for f, x in zip(fns, inputs)]
            assert all(float(o) == len(devs) * 4 for o in outs)
        report(rounds=int(sys.argv[3]), seconds=time.monotonic() - t0)
    except jax.errors.JaxRuntimeError as e:
        report(error=str(e)[:300], seconds=time.monotonic() - t0)

if scenario == "compile":
    s = NamedSharding(Mesh(np.array(devs), ("x",), axis_types=auto), P("x"))
    v = jax.device_put(np.ones((len(devs),), np.float32), s)
    t0 = time.monotonic()
    try:
        jax.jit(lambda v: v * 2, out_shardings=s)(v).block_until_ready()
        report(error=None)
    except jax.errors.JaxRuntimeError as e:
        report(error=str(e)[:300], seconds=time.monotonic() - t0)

if scenario == "recover":
    # The same jitted function must keep working after the workers are replaced; only arrays are lost.
    mesh = Mesh(np.array(devs), ("x",), axis_types=auto)
    s = NamedSharding(mesh, P("x"))
    f = jax.jit(lambda v: v * 2 + v.sum(), out_shardings=s)
    x = np.arange(len(devs) * 4, dtype=np.float32)
    want = x * 2 + x.sum()
    v = jax.device_put(x, s)
    assert np.array_equal(np.asarray(f(v)), want)
    print("READY", flush=True)
    while not os.path.exists(sys.argv[3]):
        time.sleep(0.1)
    t0 = time.monotonic()
    error = None
    while error is None:
        try:
            np.asarray(f(v))
        except jax.errors.JaxRuntimeError as e:
            error = str(e)[:200]
    while True:
        try:
            got = np.asarray(f(jax.device_put(x, s)))
            break
        except jax.errors.JaxRuntimeError as e:
            if time.monotonic() - t0 > 240:
                report(error=error, recovered=False, last=str(e)[:200])
            time.sleep(0.5)
    report(error=error, recovered=bool(np.array_equal(got, want)), seconds=time.monotonic() - t0)
