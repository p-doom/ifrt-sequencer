"""Point this process's JAX at a sequencer. Call before the first JAX backend use."""
import os

import jax
from jax._src import xla_bridge
from jax.extend.backend import ifrt_proxy


def connect(address: str) -> None:
    # OSS jaxlib's proxy client defaults to ALTS credentials (xla/python/ifrt_proxy/common/grpc_credentials.cc).
    os.environ["IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS"] = "true"
    proxy = ifrt_proxy.get_client(f"grpc://{address}", ifrt_proxy.ClientConnectionOptions())
    # JAX resolves the device platform "gpu" to the backend named "cuda", so the proxy must be registered under
    # that name, after installed plugins (which register "cuda" themselves) are discovered.
    platform = {"gpu": "cuda", "cpu": "cpu"}[proxy.platform]
    xla_bridge._discover_and_register_pjrt_plugins()
    xla_bridge.register_backend_factory(platform, lambda: proxy, priority=1000)
    jax.config.update("jax_platforms", platform if platform == "cpu" else f"{platform},cpu")
