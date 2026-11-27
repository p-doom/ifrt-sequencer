"""Randomized concurrent programs on overlapping/disjoint meshes, workers drifting apart in time."""
import json
import os
import subprocess
import sys

import pytest
from cluster import CpuCluster

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.parametrize("seed", range(4))
def test_soak(seed):
    cluster = CpuCluster(num_workers=4, devices_per_worker=2, watchdog_timeout=60, worker_module="jitter_worker")
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "soak_client.py"), cluster.address, str(seed), "300",
                            "3"], capture_output=True, text=True, timeout=600)
        lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        assert lines, p.stdout[-2000:] + p.stderr[-4000:]
        result = json.loads(lines[-1][len("RESULT "):])
        assert result["errors"] == [] and result["ops_done"] == 300, result
    finally:
        cluster.close()
