"""Fail-stop: worker death and collective-order deadlock must surface as JaxRuntimeError, never as a hang."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from cluster import CpuCluster

HERE = os.path.dirname(os.path.abspath(__file__))


def run_client(scenario, address, *extra, timeout=180):
    p = subprocess.run([sys.executable, os.path.join(HERE, "failstop_client.py"), scenario, address, *extra],
                       capture_output=True, text=True, timeout=timeout)
    lines = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    assert lines, p.stdout[-2000:] + p.stderr[-4000:]
    return json.loads(lines[-1][len("RESULT "):])


def test_worker_killed():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2, watchdog_timeout=10)
    try:
        marker = os.path.join(tempfile.mkdtemp(), "killed")
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "failstop_client.py"), "kill", cluster.address,
                                 marker], stdout=subprocess.PIPE, text=True)
        assert proc.stdout.readline().strip() == "READY"
        os.kill(cluster.procs[2].pid, signal.SIGKILL)
        open(marker, "w").close()
        out, _ = proc.communicate(timeout=120)
        result = json.loads([l for l in out.splitlines() if l.startswith("RESULT ")][-1][len("RESULT "):])
        assert "error" in result, result
        assert result["seconds_after_kill"] is None or result["seconds_after_kill"] < 30, result
        assert "no workers connected" in (result["next_error"] or ""), result
        assert result["next_seconds"] < 30, result
    finally:
        cluster.close()


def test_compile_failure_on_one_worker():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2, worker_module="compile_fault_worker")
    try:
        result = run_client("compile", cluster.address)
        assert "worker 1 failed" in (result["error"] or ""), result
    finally:
        cluster.close()


def test_sequenced_overlapping_programs_complete():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2)
    try:
        result = run_client("reorder", cluster.address, "20")
        assert "error" not in result, result
    finally:
        cluster.close()


def test_bypass_control_deadlocks_and_watchdog_fires():
    cluster = CpuCluster(num_workers=2, devices_per_worker=2, watchdog_timeout=20,
                         worker_module="reorder_worker")
    try:
        t0 = time.monotonic()
        result = run_client("reorder", cluster.address, "20")
        assert "error" in result, result
        assert "watchdog" in result["error"], result
        assert time.monotonic() - t0 < 120
    finally:
        cluster.close()
