"""Generate Python stubs for the vendored IFRT proxy protos (XLA 187a5eb58277, the commit jaxlib 0.9.2 ships)."""
import os
import sys

from grpc_tools import protoc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOS = os.path.join(ROOT, "protos")
GEN = os.path.join(ROOT, "ifrt_sequencer", "_gen")


def main():
    files = sorted(
        os.path.relpath(os.path.join(d, f), PROTOS)
        for d, _, fs in os.walk(PROTOS) for f in fs if f.endswith(".proto"))
    os.makedirs(GEN, exist_ok=True)
    include = os.path.join(os.path.dirname(protoc.__file__), "_proto")
    rc = protoc.main(["protoc", f"-I{PROTOS}", f"-I{include}", f"--python_out={GEN}",
                      f"--grpc_python_out={GEN}", *files])
    sys.exit(rc)


if __name__ == "__main__":
    main()
