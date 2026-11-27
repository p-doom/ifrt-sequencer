#!/bin/bash
# Run a single-controller JAX program inside a Slurm allocation: sequencer and controller on the first node,
# WORKERS_PER_NODE workers (1 = one per host, 8 = one per GPU) on every node.
# Usage: slurm_run.sh WORKERS_PER_NODE COMMAND...  (COMMAND sees IFRT_SEQUENCER_ADDRESS)
set -euo pipefail
wpn=$1
shift
gpus=$(nvidia-smi -L | wc -l)
case $wpn in
  1) local_ids=$(seq -s, 0 $((gpus - 1))) ;;
  "$gpus") local_ids= ;;
  *) echo "WORKERS_PER_NODE must be 1 or $gpus" >&2; exit 2 ;;
esac
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
grpc_port=$((20000 + SLURM_JOB_ID % 20000))
worker_port=$((grpc_port + 1))
num_workers=$((SLURM_JOB_NUM_NODES * wpn))
python -m ifrt_sequencer.sequencer --grpc-port "$grpc_port" --worker-port "$worker_port" \
  --num-workers "$num_workers" ${IFRT_SEQUENCER_ARGS:-} &
sequencer=$!
srun --propagate=NONE --ntasks="$num_workers" --ntasks-per-node="$wpn" --kill-on-bad-exit=1 \
  bash -c "ulimit -l unlimited; ${local_ids:+export JAX_LOCAL_DEVICE_IDS=$local_ids;} \
           exec python -m ifrt_sequencer.worker --sequencer $head:$worker_port" &
workers=$!
rc=0
IFRT_SEQUENCER_ADDRESS="$head:$grpc_port" "$@" || rc=$?
kill "$workers" "$sequencer" 2>/dev/null || true
wait || true
exit $rc
