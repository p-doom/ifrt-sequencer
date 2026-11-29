# ifrt-sequencer

Single-controller JAX on Slurm GPU clusters, built from stock parts. One Python process sees every GPU of the
allocation through jaxlib's IFRT proxy client (`JAX_PLATFORMS=proxy`). The sequencer implements the IFRT proxy
gRPC protocol. It appends every operation to one sequence-numbered log. Every worker is an ordinary
multi-controller JAX process (stock jaxlib and CUDA plugin, `jax.distributed`), and every worker replays that
log in order.

- Programs compile on one of the workers that own their devices, using XLA's own multi-process GPU machinery.
- Cross-mesh `device_put` uses PjRt's NCCL point-to-point path.
- Every device launches its NCCL work in log order, so collectives from different programs cannot deadlock on
  ordering (`spec/Dispatch.tla`). PjRt launches cross-host transfers from its own per-device threads, so before
  its next program or copy a worker waits until its earlier transfers have landed.

## Run

```bash
python -m ifrt_sequencer.build_protos    # once, generates ifrt_sequencer/_gen from protos/ (XLA 187a5eb5)
# inside an sbatch allocation; 1 = one worker per host, or the GPU count per node = one worker per GPU:
IFRT_SEQUENCER_COMPILE_CACHE=/cache/dir scripts/slurm_run.sh 1 python my_program.py
```

`my_program.py` calls `ifrt_sequencer.client.connect(os.environ["IFRT_SEQUENCER_ADDRESS"])` before using JAX.
After that it is a plain JAX program over `jax.devices()`. To move a pytree between disjoint meshes with a
different sharding, use `ifrt_sequencer.reshard.reshard`. JAX's own `device_put` for that case gathers on the
controller's host.

## Running an omegalax program multi-node

```bash
#!/bin/bash
#SBATCH --nodes=2 --gres=gpu:4 --ntasks-per-node=4 --cpus-per-task=8 --mem=400G
set -euo pipefail
export IFRT_SEQUENCER_COMPILE_CACHE=/shared/ifrt_compile_cache   # read and written by the sequencer only
export NCCL_IB_HCA=mlx5 NCCL_DMABUF_ENABLE=0                     # whatever NCCL needs on this cluster
ulimit -l unlimited
cd /path/to/ifrt-sequencer
scripts/slurm_run.sh 1 python /path/to/train.py --my-flags       # 1 = one worker per node
```

The batch script runs on the first node. `slurm_run.sh` starts the sequencer and the workers there and on every
other node, runs the command with `IFRT_SEQUENCER_ADDRESS` set, and exits with the command's status. It also
exits if the sequencer dies. Inside `train.py`:

```python
import os
from ifrt_sequencer import client
from ifrt_sequencer.reshard import reshard

client.connect(os.environ["IFRT_SEQUENCER_ADDRESS"])   # before any other use of JAX
import jax
mesh = jax.make_mesh(...)                              # over jax.devices(): every GPU of the job
```

- Do not call `jax.distributed.initialize()`. `jax.process_count()` is 1 and every device is addressable, so
  per-process data loading loads the whole global batch on the controller. Batches go to the workers through the
  proxy's host buffers (about 0.4 GB/s), which suits token batches but not bulk data.
- Checkpoints: register `checkpoint.PyTreeCheckpointHandler` in place of orbax's `PyTreeCheckpointHandler`
  (omegalax does this itself under the proxy). The workers write and read the arrays in orbax's PyTree format,
  readable by stock orbax and vice versa; orbax on the controller keeps the directory bookkeeping (8B fp32: 5.8 s
  restore, same as multi-controller orbax). Stock orbax handlers would move every byte through the controller
  (8B: 69 s).
- To move weights between meshes, such as trainer FSDP to engine TP replicas, use `reshard(params, shardings)`.
- Worker layout: with one worker per host, any program whose devices are spread unevenly over the nodes hangs
  in XLA's NCCL clique setup. Meshes from `jax.make_mesh` over whole nodes are even. In either layout
  `jax.devices()` lists each node's GPUs together, as in multi-controller JAX; the sequencer refuses to start
  workers launched otherwise (srun inside an srun step defaults to `--distribution=cyclic`).

## Semantics

- **Worker failure.** A worker failure, or a hang caught by the watchdog (`--watchdog-timeout`), surfaces as a
  `JaxRuntimeError` on the controller. `slurm_run.sh` restarts the workers, and the sequencer recompiles every
  live executable on them (from `--compile-cache` when possible). Jitted functions keep working; arrays created
  before the failure are lost and must be restored.
- **Compilation.** One participating worker compiles each program. The sequencer keeps the binary in
  `--compile-cache`, and every participant loads that same binary, so all of them run identical code.
- **Host callbacks.** `jax.debug.print`, `io_callback` and `pure_callback` run in the controller process. The
  worker executing the program forwards each call through the sequencer and blocks that device until the result
  comes back.
- **Not supported.** Colocated Python, string arrays, `ReshardArrays` (use `reshard`) and
  `RemapArrays` other than relisting one array's shards in another device order fail with `UNIMPLEMENTED`.

## Test

```bash
python -m pytest tests/   # multi-process CPU workers: end-to-end, fail-stop, recovery, randomized soak
```
