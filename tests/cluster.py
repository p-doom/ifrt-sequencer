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
        self.num_workers, self.devices_per_worker, self.worker_module = num_workers, devices_per_worker, worker_module
        self.grpc_port, self.worker_port = free_port(), free_port()
        self.base = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1",
                         PYTHONPATH=os.path.dirname(os.path.abspath(__file__)), **(env or {}))
        self.log_dir = tempfile.mkdtemp(prefix="ifrtseq-")
        print(f"cluster logs: {self.log_dir}", flush=True)
        self.generation = 0
        self.sequencer = subprocess.Popen(
            [sys.executable, "-m", "ifrt_sequencer.sequencer", "--grpc-port", str(self.grpc_port),
             "--worker-port", str(self.worker_port), "--num-workers", str(num_workers),
             "--watchdog-timeout", str(watchdog_timeout), "--compile-cache", tempfile.mkdtemp(prefix="cache-")],
            env=self.base, **self.logs("sequencer"))
        self.workers = self.start_workers()
        self.address = f"localhost:{self.grpc_port}"
        deadline = time.monotonic() + 120
        while True:
            try:
                socket.create_connection(("localhost", self.grpc_port), timeout=1).close()
                return
            except OSError:
                if time.monotonic() > deadline or self.sequencer.poll() is not None:
                    self.close()
                    raise RuntimeError("cluster did not come up")
                time.sleep(0.2)

    @property
    def procs(self):
        return [self.sequencer, *self.workers]

    def start_workers(self):
        coord_port = free_port()
        workers = []
        for i in range(self.num_workers):
            env_i = dict(self.base, JAX_PLATFORMS="cpu", JAX_CPU_COLLECTIVES_IMPLEMENTATION="gloo",
                         XLA_FLAGS=f"--xla_force_host_platform_device_count={self.devices_per_worker}",
                         SLURM_JOB_ID="1", SLURM_STEP_NODELIST="localhost", SLURM_NTASKS=str(self.num_workers),
                         SLURM_PROCID=str(i), SLURM_LOCALID=str(i), JAX_COORDINATOR_PORT=str(coord_port))
            workers.append(subprocess.Popen(
                [sys.executable, "-m", self.worker_module, "--sequencer", f"localhost:{self.worker_port}"],
                env=env_i, **self.logs(f"worker{i}_gen{self.generation}")))
        return workers

    def respawn_workers(self):
        """What the Slurm launcher does after a failure: kill what is left, start a fresh set."""
        for p in self.workers:
            if p.poll() is None:
                p.kill()
            p.wait()
        self.generation += 1
        self.workers = self.start_workers()

    def logs(self, name):
        f = open(os.path.join(self.log_dir, f"{name}.log"), "w")
        return dict(stdout=f, stderr=subprocess.STDOUT)

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            p.wait()
