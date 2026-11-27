"""Point this process's JAX at a sequencer. Call before the first JAX backend use."""
import os

import jax
from jax.extend import backend
from jax.extend.backend import ifrt_proxy


def connect(address: str) -> None:
    # OSS jaxlib's proxy client defaults to ALTS credentials (xla/python/ifrt_proxy/common/grpc_credentials.cc).
    os.environ["IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS"] = "true"
    jax.config.update("jax_platforms", "proxy,cpu")
    backend.register_backend_factory(
        "proxy", lambda: ifrt_proxy.get_client(f"grpc://{address}", ifrt_proxy.ClientConnectionOptions()),
        priority=-1)
