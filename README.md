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

## Semantics

- **Worker failure.** A worker failure, or a hang caught by the watchdog (`--watchdog-timeout`), surfaces as a
  `JaxRuntimeError` on the controller. `slurm_run.sh` restarts the workers, and the sequencer recompiles every
  live executable on them (from `--compile-cache` when possible). Jitted functions keep working; arrays created
  before the failure are lost and must be restored.
- **Compilation.** One participating worker compiles each program. The sequencer keeps the binary in
  `--compile-cache`, and every participant loads that same binary, so all of them run identical code.
- **Not supported.** Host callbacks, colocated Python, string arrays, `ReshardArrays` (use `reshard`) and
  `RemapArrays` other than relisting one array's shards in another device order fail with `UNIMPLEMENTED`.

## Test

```bash
python -m pytest tests/   # multi-process CPU workers: end-to-end, fail-stop, recovery, randomized soak
```
