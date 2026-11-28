"""Worker that reports a fake host: two hosts, with processes laid out as srun's HOST_LAYOUT (block or cyclic)."""
import os
import socket

from ifrt_sequencer import worker as w

procid = int(os.environ["SLURM_PROCID"])
node = {"block": procid // 2, "cyclic": procid % 2}[os.environ["HOST_LAYOUT"]]
socket.gethostname = lambda: f"node{node}"

if __name__ == "__main__":
    w.main()
