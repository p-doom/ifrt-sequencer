"""Length-prefixed pickle frames between the sequencer and its workers (trusted cluster network only)."""
import pickle
import socket
import struct
import threading
import time

_HEADER = struct.Struct("<Q")
CONNECT_TIMEOUT_SECONDS = 300.0


def encode(obj) -> bytes:
    data = pickle.dumps(obj, protocol=5)
    return _HEADER.pack(len(data)) + data


async def read(reader):
    (n,) = _HEADER.unpack(await reader.readexactly(_HEADER.size))
    return pickle.loads(await reader.readexactly(n))


class Conn:
    """Blocking worker-side connection; `send` is safe from any thread, `recv` from one thread only."""

    def __init__(self, address: str):
        host, port = address.rsplit(":", 1)
        deadline = time.monotonic() + CONNECT_TIMEOUT_SECONDS
        while True:  # workers usually start before the sequencer listens
            try:
                self.sock = socket.create_connection((host, int(port)))
                break
            except ConnectionRefusedError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("rb", buffering=1 << 20)
        self.lock = threading.Lock()

    def send(self, obj):
        data = encode(obj)
        with self.lock:
            self.sock.sendall(data)

    def recv(self):
        header = self.rfile.read(_HEADER.size)
        if len(header) < _HEADER.size:
            raise EOFError("sequencer closed the connection")
        (n,) = _HEADER.unpack(header)
        return pickle.loads(self.rfile.read(n))
