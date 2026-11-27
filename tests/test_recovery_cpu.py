"""A worker failure surfaces as JaxRuntimeError; after the workers are replaced the controller keeps going."""
import json
import os
import signal
import subprocess
import sys
import tempfile

from cluster import CpuCluster

HERE = os.path.dirname(os.path.abspath(__file__))


def test_recover_after_worker_killed():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2)
    try:
        marker = os.path.join(tempfile.mkdtemp(), "killed")
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "failstop_client.py"), "recover",
                                 cluster.address, marker], stdout=subprocess.PIPE, text=True)
        assert proc.stdout.readline().strip() == "READY"
        os.kill(cluster.workers[1].pid, signal.SIGKILL)
        open(marker, "w").close()
        cluster.respawn_workers()
        out, _ = proc.communicate(timeout=300)
        result = json.loads([l for l in out.splitlines() if l.startswith("RESULT ")][-1][len("RESULT "):])
        assert result["error"] and result["recovered"], result
        log = open(os.path.join(cluster.log_dir, "sequencer.log")).read()
        assert "generation 1" in log and "cache hit" in log, log[-2000:]
    finally:
        cluster.close()
