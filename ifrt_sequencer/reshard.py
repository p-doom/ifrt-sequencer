"""Move a pytree onto other devices and/or another sharding without passing through the controller's host."""
import functools

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding


@functools.cache
def _stage(shardings: tuple[NamedSharding, ...]):
    return jax.jit(lambda *xs: xs, out_shardings=shardings)


def reshard(tree, dst_shardings):
    """`dst_shardings` is a pytree of NamedShardings matching `tree`.

    Arrays are first resharded on their own devices into the destination layout (one program), then moved with
    one batched device-to-device copy (NCCL point-to-point between hosts). JAX's own `device_put` between
    different shardings on disjoint devices falls back to gathering on the controller's host.
    """
    leaves, treedef = jax.tree.flatten(tree)
    dsts = treedef.flatten_up_to(dst_shardings)
    staged_shardings = []
    for x, dst in zip(leaves, dsts, strict=True):
        src_devices = x.sharding._device_assignment
        if len(src_devices) != dst.mesh.devices.size:
            raise ValueError(f"source has {len(src_devices)} devices, destination {dst.mesh.devices.size}; "
                             "reshard between equal-size device sets")
        mesh = Mesh(np.array(src_devices).reshape(dst.mesh.devices.shape), dst.mesh.axis_names,
                    axis_types=dst.mesh.axis_types)
        staged_shardings.append(NamedSharding(mesh, dst.spec, memory_kind=dst.memory_kind))
    staged = _stage(tuple(staged_shardings))(*leaves)
    return jax.tree.unflatten(treedef, jax.device_put(list(staged), dsts))
