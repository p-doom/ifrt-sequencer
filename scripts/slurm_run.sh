#!/bin/bash
# Run a single-controller JAX program inside a Slurm allocation: sequencer and controller on the first node,
# WORKERS_PER_NODE workers on every node: 1 (one per host) or the node's GPU count (one per GPU). With one per host,
# XLA's NCCL clique setup hangs on any program that places different numbers of devices in different processes
# (its clique-id key includes the local device count).
# Usage: slurm_run.sh WORKERS_PER_NODE COMMAND...  (COMMAND sees IFRT_SEQUENCER_ADDRESS)
set -euo pipefail
wpn=$1
shift
gpus=$SLURM_GPUS_ON_NODE
case $wpn in
  1) local_ids=$(seq -s, 0 $((gpus - 1))) ;;
  "$gpus") local_ids= ;;
  *) echo "WORKERS_PER_NODE must be 1 or $gpus" >&2; exit 2 ;;
esac
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# Cluster firewalls typically admit only the high port range Slurm-launched JAX coordinators use.
grpc_port=$((61440 + (SLURM_JOB_ID * 2 + 1024) % 4096))
worker_port=$((grpc_port + 1))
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
run_workers() {
  while true; do
    srun --overlap --propagate=NONE --ntasks="$num_workers" --ntasks-per-node="$wpn" --kill-on-bad-exit=1 \
      --cpus-per-task=$((cpus_per_node / wpn)) \
      bash -c "ulimit -l unlimited; ${local_ids:+export JAX_LOCAL_DEVICE_IDS=$local_ids;} \
               exec python -m ifrt_sequencer.worker --sequencer $head:$worker_port" || true
    sleep 2
  done
}
run_workers &
workers=$!
rc=0
IFRT_SEQUENCER_ADDRESS="$head:$grpc_port" "$@" || rc=$?
pkill -P "$workers" srun 2>/dev/null || true
kill "$workers" "$sequencer" 2>/dev/null || true
wait || true
exit $rc
