#!/bin/bash
# Run a single-controller JAX program inside a Slurm allocation: sequencer and controller on the first node,
# WORKERS_PER_NODE workers on every node: 1 (one per host) or the node's GPU count (one per GPU). With one per host,
# XLA's NCCL clique setup hangs on any program that places different numbers of devices in different processes
# (its clique-id key includes the local device count).
# Usage: slurm_run.sh WORKERS_PER_NODE COMMAND...  (COMMAND sees IFRT_SEQUENCER_ADDRESS)
set -euo pipefail
# All in one function: bash parses it completely before running, so editing this file cannot break a running job.
main() {
wpn=$1
shift
gpus=$SLURM_GPUS_ON_NODE
case $wpn in
  1) local_ids=$(seq -s, 0 $((gpus - 1))) ;;
  "$gpus") local_ids= ;;
  *) echo "WORKERS_PER_NODE must be 1 or $gpus" >&2; exit 2 ;;
esac
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# Cluster firewalls typically admit only the high port range Slurm-launched JAX coordinators use, so other jobs on
# this node listen there too: take the first free pair from a job-dependent start.
read -r grpc_port worker_port < <(python - "$SLURM_JOB_ID" <<'PY'
import socket, sys
def free(port):
    with socket.socket() as s:
        try:
            s.bind(("", port))
            return True
        except OSError:
            return False
for i in range(2047):
    port = 61440 + (int(sys.argv[1]) * 2 + 2 * i) % 4094
    if free(port) and free(port + 1):
        print(port, port + 1)
        break
PY
)
num_workers=$((SLURM_JOB_NUM_NODES * wpn))
cpus_per_node=${SLURM_JOB_CPUS_PER_NODE%%[(,]*}
# NCCL runs kernels of different communicators on one device in host launch order only with this set (NCCL >= 2.26);
# without it, two such kernels deadlock whenever they cannot be resident at once. Workers launch in log order.
export NCCL_LAUNCH_ORDER_IMPLICIT=${NCCL_LAUNCH_ORDER_IMPLICIT:-1}
python -m ifrt_sequencer.sequencer --grpc-port "$grpc_port" --worker-port "$worker_port" \
  --num-workers "$num_workers" --compile-cache "${IFRT_SEQUENCER_COMPILE_CACHE:?cache directory}" \
  ${IFRT_SEQUENCER_ARGS:-} &
sequencer=$!
# After a worker failure the sequencer aborts every worker; a fresh step reconnects as the next generation.
# Three steps in a row that die within a minute mean the workers cannot start: give up.
run_workers() {
  local quick=0
  while [ $quick -lt 3 ]; do
    local started=$SECONDS
    # Host-major process order, so jax.devices() lists a node's GPUs together as in multi-controller JAX; an
    # enclosing srun step exports SLURM_DISTRIBUTION=cyclic, which would put consecutive devices on different nodes.
    srun --overlap --propagate=NONE --ntasks="$num_workers" --ntasks-per-node="$wpn" --distribution=block \
      --kill-on-bad-exit=1 --cpus-per-task=$((cpus_per_node / wpn)) \
      bash -c "ulimit -l unlimited; ${local_ids:+export JAX_LOCAL_DEVICE_IDS=$local_ids;} \
               exec python -m ifrt_sequencer.worker --sequencer $head:$worker_port" || true
    if [ $((SECONDS - started)) -lt 60 ]; then quick=$((quick + 1)); else quick=0; fi
    sleep 2
  done
}
run_workers &
workers=$!
IFRT_SEQUENCER_ADDRESS="$head:$grpc_port" "$@" &
command=$!
rc=0
wait -n -p finished "$sequencer" "$command" "$workers" || rc=$?
if [ "$finished" != "$command" ]; then
  what=$([ "$finished" = "$sequencer" ] && echo "the sequencer exited" || echo "workers keep failing at startup")
  echo "slurm_run.sh: $what; stopping" >&2
  kill "$command" 2>/dev/null || true
  rc=1
fi
pkill -P "$workers" srun 2>/dev/null || true
kill "$workers" "$sequencer" "$command" 2>/dev/null || true
wait || true
exit $rc
}
main "$@"
