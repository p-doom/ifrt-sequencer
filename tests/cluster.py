"""Launch a sequencer plus multi-controller CPU workers on this host, with the Slurm env JAX auto-detects."""
import os
import socket
import subprocess
import sys
import tempfile
import time


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class CpuCluster:
    def __init__(self, num_workers: int, devices_per_worker: int, watchdog_timeout: float = 120.0, env=None,
                 worker_module: str = "ifrt_sequencer.worker"):
        self.grpc_port, worker_port, coord_port = free_port(), free_port(), free_port()
        base = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1",
                    PYTHONPATH=os.path.dirname(os.path.abspath(__file__)), **(env or {}))
        self.log_dir = tempfile.mkdtemp(prefix="ifrtseq-")
        print(f"cluster logs: {self.log_dir}", flush=True)
        self.procs = [subprocess.Popen(
            [sys.executable, "-m", "ifrt_sequencer.sequencer", "--grpc-port", str(self.grpc_port),
             "--worker-port", str(worker_port), "--num-workers", str(num_workers),
             "--watchdog-timeout", str(watchdog_timeout)], env=base, **self.logs("sequencer"))]
        for i in range(num_workers):
            env_i = dict(base, JAX_PLATFORMS="cpu", JAX_CPU_COLLECTIVES_IMPLEMENTATION="gloo",
                         XLA_FLAGS=f"--xla_force_host_platform_device_count={devices_per_worker}",
                         SLURM_JOB_ID="1", SLURM_STEP_NODELIST="localhost", SLURM_NTASKS=str(num_workers),
                         SLURM_PROCID=str(i), SLURM_LOCALID=str(i), JAX_COORDINATOR_PORT=str(coord_port))
            self.procs.append(subprocess.Popen(
                [sys.executable, "-m", worker_module, "--sequencer", f"localhost:{worker_port}"],
                env=env_i, **self.logs(f"worker{i}")))
        self.address = f"localhost:{self.grpc_port}"
        deadline = time.monotonic() + 120
        while True:
            try:
                socket.create_connection(("localhost", self.grpc_port), timeout=1).close()
                return
            except OSError:
                if time.monotonic() > deadline or any(p.poll() is not None for p in self.procs):
                    self.close()
                    raise RuntimeError("cluster did not come up")
                time.sleep(0.2)

    def logs(self, name):
        f = open(os.path.join(self.log_dir, f"{name}.log"), "w")
        return dict(stdout=f, stderr=subprocess.STDOUT)

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            p.wait()
