import os
import sys

_GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gen")
if not os.path.isdir(_GEN):
    raise ImportError(f"protobuf stubs missing at {_GEN}; run `python -m ifrt_sequencer.build_protos`")
sys.path.insert(0, _GEN)

from xla import xla_data_pb2  # noqa: E402
from xla.python.ifrt import device_pb2, dtype_pb2, serdes_pb2, sharding_pb2, sharding_serdes_pb2, shape_pb2  # noqa: E402
from xla.python.ifrt_proxy.common import grpc_ifrt_service_pb2 as gpb  # noqa: E402
from xla.python.ifrt_proxy.common import grpc_ifrt_service_pb2_grpc as gsvc  # noqa: E402
from xla.python.ifrt_proxy.common import ifrt_service_pb2 as ipb  # noqa: E402
from xla.python.ifrt_proxy.common import types_pb2  # noqa: E402
from xla.service import hlo_pb2  # noqa: E402
from xla.python.pjrt_ifrt import xla_compiler_pb2, xla_sharding_pb2  # noqa: E402

__all__ = ["xla_data_pb2", "device_pb2", "dtype_pb2", "serdes_pb2", "sharding_pb2", "sharding_serdes_pb2",
           "shape_pb2", "gpb", "gsvc", "ipb", "types_pb2", "hlo_pb2", "xla_compiler_pb2", "xla_sharding_pb2"]
