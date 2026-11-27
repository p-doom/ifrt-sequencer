"""Single-controller JAX over 2 multi-controller CPU workers x 2 devices; numpy is the oracle."""
import numpy as np
import pytest
from cluster import CpuCluster


@pytest.fixture(scope="module")
def jax():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2)
    from ifrt_sequencer import client
    client.connect(cluster.address)
    import jax
    yield jax
    cluster.close()


def test_devices(jax):
    assert len(jax.devices()) == 4
    assert jax.process_count() == 1
    assert all(d.platform == "cpu" for d in jax.devices())


def test_put_jit_get(jax):
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    y = jax.jit(lambda a: a * 2 + 1)(jax.device_put(x))
    np.testing.assert_array_equal(np.asarray(y), x * 2 + 1)


def test_sharded_across_workers(jax):
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = jax.make_mesh((4,), ("x",), axis_types=(jax.sharding.AxisType.Auto,))
    x = np.arange(64, dtype=np.float32).reshape(8, 8)
    xs = jax.device_put(x, NamedSharding(mesh, P("x")))
    assert {s.device.id for s in xs.addressable_shards} == {d.id for d in jax.devices()}
    total = jax.jit(lambda a: a.sum(), out_shardings=NamedSharding(mesh, P()))(xs)
    assert float(total) == x.sum()
    y = jax.jit(lambda a: a @ a.T, out_shardings=NamedSharding(mesh, P("x")))(xs)
    np.testing.assert_allclose(np.asarray(y), x @ x.T, rtol=1e-6)
    for s in y.addressable_shards:
        np.testing.assert_allclose(np.asarray(s.data), (x @ x.T)[s.index], rtol=1e-6)


def test_disjoint_meshes(jax):
    from jax.sharding import NamedSharding, PartitionSpec as P
    a, b = jax.devices()[:2], jax.devices()[2:]
    mesh_a, mesh_b = jax.sharding.Mesh(np.array(a), ("x",)), jax.sharding.Mesh(np.array(b), ("x",))
    x = np.arange(16, dtype=np.int32).reshape(4, 4)
    ya = jax.jit(lambda v: v + 1, out_shardings=NamedSharding(mesh_a, P("x")))(
        jax.device_put(x, NamedSharding(mesh_a, P("x"))))
    yb = jax.jit(lambda v: v * 3, out_shardings=NamedSharding(mesh_b, P(None, "x")))(
        jax.device_put(x, NamedSharding(mesh_b, P(None, "x"))))
    np.testing.assert_array_equal(np.asarray(ya), x + 1)
    np.testing.assert_array_equal(np.asarray(yb), x * 3)


def test_same_devices_other_order(jax):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    devs, auto = jax.devices(), (jax.sharding.AxisType.Auto,)
    x = np.arange(32, dtype=np.float32).reshape(8, 4)
    for spec in (P("x"), P()):
        a = NamedSharding(Mesh(np.array(devs), ("x",), axis_types=auto), spec)
        b = NamedSharding(Mesh(np.array(devs[::-1]), ("x",), axis_types=auto), spec)
        y = jax.device_put(jax.device_put(x, a), b)
        np.testing.assert_array_equal(np.asarray(y), x)
        for s in y.addressable_shards:
            np.testing.assert_array_equal(np.asarray(s.data), x[s.index])


def test_donation(jax):
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = jax.make_mesh((4,), ("x",), axis_types=(jax.sharding.AxisType.Auto,))
    s = NamedSharding(mesh, P("x"))
    step = jax.jit(lambda w, g: w - 0.5 * g, donate_argnums=0)
    w = jax.device_put(np.ones((8, 4), np.float32), s)
    g = jax.device_put(np.full((8, 4), 2.0, np.float32), s)
    for _ in range(5):
        old, w = w, step(w, g)
        assert old.is_deleted()
    np.testing.assert_array_equal(np.asarray(w), np.full((8, 4), -4.0, np.float32))


def test_many_steps_async(jax):
    f = jax.jit(lambda v: v + 1)
    v = jax.device_put(np.zeros((128,), np.float32))
    for _ in range(500):
        v = f(v)
    np.testing.assert_array_equal(np.asarray(v), np.full((128,), 500, np.float32))


def test_checkpoint_on_workers():
    import os
    import subprocess
    import sys
    import tempfile
    cluster = CpuCluster(num_workers=2, devices_per_worker=2)
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        p = subprocess.run([sys.executable, os.path.join(here, "checkpoint_client.py"), cluster.address,
                            tempfile.mkdtemp()], capture_output=True, text=True, timeout=300)
        assert "RESULT ok" in p.stdout, p.stdout[-2000:] + p.stderr[-4000:]
    finally:
        cluster.close()
