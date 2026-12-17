# Environment variables

Every environment variable KempnerForge reads, grouped by source.
Authoritative locations in the tree:
[`kempnerforge/distributed/setup.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/setup.py),
[`kempnerforge/resilience/elastic.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/elastic.py),
[`kempnerforge/metrics/logger.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/logger.py),
[`kempnerforge/resilience/signal_handler.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/signal_handler.py),
and the helper launch scripts under
[`scripts/slurm/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/scripts/slurm).

## Rank / world-size (torchrun or SLURM)

Read by `get_world_info()` in
[`kempnerforge/distributed/setup.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/distributed/setup.py).
Each torchrun-style var falls back to the SLURM equivalent, so the
same entry point works under both launchers.

| Variable | Fallback | Purpose |
|----------|----------|---------|
| `RANK` | `SLURM_PROCID` | Global rank (0..world_size-1) |
| `LOCAL_RANK` | `SLURM_LOCALID` | Rank within a node (0..gpus_per_node-1) |
| `WORLD_SIZE` | `SLURM_NTASKS` | Total number of ranks |

`get_world_info()` reads whichever is set and then calls
`os.environ.setdefault(...)` on all three, so downstream code
(PyTorch, WandB, logging) sees a torchrun-shaped environment even on
srun-direct launches.

## Rendezvous (MASTER_ADDR / MASTER_PORT)

| Variable | Set by | Notes |
|----------|--------|-------|
| `MASTER_ADDR` | user / launch script / `init_distributed()` | If unset, `init_distributed()` runs `scontrol show hostnames $SLURM_JOB_NODELIST | head -n1` |
| `MASTER_PORT` | user / launch script / `init_distributed()` | If unset, derived from `SLURM_JOB_ID` via a seeded RNG; otherwise picked by binding an ephemeral socket |

The SLURM launch helpers
([`scripts/slurm/multinode.sh`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/slurm/multinode.sh),
[`_run_training.sh`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/slurm/_run_training.sh))
export both before `srun` so every rank agrees. `init_distributed()`
only fills in missing values; it never overwrites.

## NCCL / Gloo (auto-set by `_set_nccl_env()`)

`init_distributed()` calls `_set_nccl_env()`, which detects the IB
interface (`ls /sys/class/net | grep '^ib'`) and populates defaults:

| Variable | Default | Purpose |
|----------|---------|---------|
| `NCCL_SOCKET_IFNAME` | detected IB interface (e.g. `ib0`) | NCCL bootstrap transport |
| `GLOO_SOCKET_IFNAME` | same as above | Gloo (used by DCP async checkpoint coordination) |
| `NCCL_IB_DISABLE` | `0` | Keep InfiniBand RDMA enabled |
| `NCCL_NET_GDR_LEVEL` | `2` | GPUDirect RDMA level: enables GPU→NIC DMA |

All four use `setdefault`, so anything you export before launch wins.
The launch scripts also set `NCCL_IB_GID_INDEX=3`, which NCCL reads and
the Python code does not. There is no `NCCL_TIMEOUT` setting: neither NCCL
nor PyTorch reads that variable. `distributed.nccl_timeout_sec` sets the
timeout of the default process group and of the group of every mesh
dimension.

## glibc malloc (loader worker memory)

The training launch scripts under
[`scripts/slurm/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/scripts/slurm)
export two glibc variables that no Python module reads:

| Variable | Value | Purpose |
|----------|-------|---------|
| `MALLOC_MMAP_THRESHOLD_` | `1048576` | Serve every allocation of 1 MiB or more with its own `mmap`, returned to the OS when freed |
| `MALLOC_TRIM_THRESHOLD_` | `4194304` | Return free memory at the top of the heap to the OS once it passes 4 MiB |

Without them, glibc raises its mmap threshold to as much as 32 MiB after the first large free,
so large temporaries such as those of image tiling (a 3 × 3 grid at 512 px makes a float32
canvas of about 28 MB per image) come from the heap of each loader worker, fragment it and are
never given back: worker memory then grows with every sample until the node runs out. glibc
reads the variables when a process starts, so they must be in the launch environment; loader
workers are forked from the rank and inherit them. Setting them from Python is too late.

## OpenMP threads (rank CPU ops)

The same scripts export `OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"`, so a value set before launch wins:

| Variable | Value | Purpose |
|----------|-------|---------|
| `OMP_NUM_THREADS` | `1` | Size the PyTorch intra-op (OpenMP) thread pool of each rank to one thread |

Unset, each rank sizes its pool to every CPU it can see, so the ranks of a node oversubscribe
the cores and any CPU tensor op on a rank (such as a `torch.stack` of image views) slows down
by orders of magnitude while the other ranks wait for it in their next collective. In a
4-node × 4-GPU run, a CPU `torch.stack` took 1.3 to 2.4 s per step instead of 10 to 50 ms,
and setting `OMP_NUM_THREADS=1` took the median step time from 6.67 s to 2.05 s. torchrun sets
the same default when the variable is unset; `srun` launches do not.

## SLURM metadata (resilience)

Read by `get_slurm_info()`, `is_slurm_job()` and `is_slurm_requeue()` in
[`kempnerforge/resilience/elastic.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/elastic.py),
to populate logs and decide whether a job is a restart, and by
`this_run()` in
[`kempnerforge/checkpoint/ownership.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/checkpoint/ownership.py),
whose record in `<checkpoint.dir>/.owner` decides whether the run that
owns a checkpoint directory has ended (see
[Auto-resume § One run per checkpoint directory](../checkpointing/auto-resume.md#one-run-per-checkpoint-directory)).

| Variable | Purpose |
|----------|---------|
| `SLURM_JOB_ID` | Job identifier; also used to derive `MASTER_PORT`, and the owner record's job |
| `SLURM_ARRAY_JOB_ID` | With `SLURM_ARRAY_TASK_ID`, names a job array element in the owner record as `<array job>_<task>` |
| `SLURM_CLUSTER_NAME` | The owner record's cluster: a job is checked with `squeue` only on its own cluster |
| `SLURM_JOB_NAME` | Job name (logged) |
| `SLURM_JOB_NODELIST` | Nodelist; parsed by `scontrol show hostnames` to find `MASTER_ADDR` |
| `SLURM_NNODES` | Node count (logged) |
| `SLURM_NTASKS_PER_NODE` | Tasks per node (logged) |
| `SLURM_RESTART_COUNT` | Non-zero means this is a requeue (used to detect restarts); in the owner record, an earlier attempt of this job has ended |
| `SLURM_JOB_PARTITION` | Partition name (logged) |
| `SLURM_ARRAY_TASK_ID` | Array index when applicable (logged); part of the owner record's job |

## Shutdown lead (forced-exit timer)

Read by `resolve_shutdown_timeouts()` in
[`kempnerforge/resilience/signal_handler.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/signal_handler.py),
which sets the forced-exit timer of a rank that is shutting down (see
[SLURM preemption § Forced-exit timer](../resilience/slurm-preemption.md#forced-exit-timer)).

| Variable | Set by | Purpose |
|----------|--------|---------|
| `KEMPNERFORGE_SHUTDOWN_LEAD_SEC` | `multinode.sh`, `7b_requeue.sh` and `13b_validation.sh` (`120`, their `--signal` lead, unless it is already set, as it must be for a `--signal` lead raised at submit time), `singlenode.sh` (always `30`, to match `torchrun`'s default shutdown timeout, which a `--signal` lead does not change) | Seconds the ranks have from the shutdown `SIGTERM` until they may be killed. With `train.shutdown_timeout_sec` unset a `SIGTERM`'s forced exit fires at three quarters of it, and at 600 s without it; a `SIGUSR1`'s stays at 600 s, since no kill follows it. A timeout set at or above it gets a startup warning. A value that is not a positive number of seconds stops the run at startup; an empty one counts as unset |

## Logging

| Variable | Read in | Purpose |
|----------|---------|---------|
| `NO_COLOR` | [`kempnerforge/metrics/logger.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/logger.py) | Disables ANSI color codes in logs when set to any truthy value |
| `RANK` | same | Used to prefix log lines with the current rank |

## Experiment tracking (MLflow / Databricks)

Read by the metrics config
([`kempnerforge/config/metrics.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/config/metrics.py),
at load), the MLflow backend
([`kempnerforge/metrics/mlflow/backend.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/mlflow/backend.py)),
the eval publisher
([`kempnerforge/metrics/mlflow/publish.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/mlflow/publish.py)),
MLflow itself, or the Databricks SDK; the backend and the publisher prepare the Databricks
variables through one helper in
[`kempnerforge/metrics/mlflow/auth.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/metrics/mlflow/auth.py).
KempnerForge only fills these when they are unset (the token alias and the profile export also
fill an empty `DATABRICKS_TOKEN` or `DATABRICKS_CONFIG_PROFILE`), so a non-empty value you
export always wins. `scripts/check_env.py` reads the auth variables too, to report which route
a shell has.
Setup and auth routes: [MLflow backend](../metrics-and-profiling/mlflow.md).

| Variable | Read by | Purpose |
|----------|---------|---------|
| `MLFLOW_TRACKING_URI` | config, backend | Tracking URI when `metrics.mlflow_tracking_uri` is unset (config, then this, then `databricks`) |
| `MLFLOW_EXPERIMENT` | backend | Experiment when `metrics.mlflow_experiment` is unset; an absolute workspace path on Databricks |
| `DATABRICKS_HOST`, `DATABRICKS_TOKEN` | SDK | The environment auth route; override the values of a profile selected by a `databricks://<profile>` URI or `DATABRICKS_CONFIG_PROFILE`, and with none selected, setting either one makes the SDK ignore `~/.databrickscfg` |
| `DATABRICKS_API_TOKEN` | backend, publisher | Alias copied into an unset or empty `DATABRICKS_TOKEN` for a Databricks URI |
| `DATABRICKS_CONFIG_PROFILE` | SDK | `~/.databrickscfg` profile; set from a `databricks://<profile>` tracking URI by the backend and the publisher when unset or empty. A value naming another profile is kept with a warning: MLflow's tracking calls and the experiment lookup then use the URI's profile, and SDK clients built from the environment alone, MLflow's run-artifact uploads among them, use this one |
| `DATABRICKS_AUTH_TYPE` | SDK | Never set by KempnerForge; `pat` is recommended in job scripts using token or profile auth |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | MLflow | Set to `30` by the backend before importing `mlflow` |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` | MLflow | Set to `3` by the backend before importing `mlflow` |
| `MLFLOW_DATABRICKS_ENDPOINT_HTTP_RETRY_TIMEOUT` | MLflow | Set to `60` by the backend before importing `mlflow` |
| `MLFLOW_DISABLE_TELEMETRY` | MLflow | Set to `true` by the backend before importing `mlflow`, so MLflow's usage telemetry never draws from Python's `random` after a resume restored it; export `false` to keep the telemetry ([MLflow § Usage telemetry](../metrics-and-profiling/mlflow.md#usage-telemetry)) |
| `MLFLOW_ACTIVE_MODEL_ID` | MLflow, publisher | MLflow's process-wide active model (`mlflow.set_active_model` sets one too); never set by KempnerForge. While one is set, the eval publisher refuses to publish metrics that have no model to link to, since `log_batch` would silently link them to it |

## User-facing launch-script variables

Read only by the SLURM helpers under
[`scripts/slurm/`](https://github.com/KempnerInstitute/KempnerForge/tree/main/scripts/slurm),
not by any Python module:

| Variable | Default | Purpose |
|----------|---------|---------|
| `KEMPNERFORGE_LOG_DIR` | `${SLURM_SUBMIT_DIR:-$PWD}/logs/distributed` | Per-rank log destination for `_run_training.sh`, `_run_distributed_tests.sh`, `_dcgm_monitor.sh` |
| `IB_IFNAME` | `ib0` (fallback in `interactive.sh`) | IB interface for the NCCL/Gloo exports in the launch scripts |
| `PYTORCH_CUDA_ALLOC_CONF` | (unset) | Passed through in `scripts/slurm/interactive.sh` and the MoE-EP benchmark scripts as `expandable_segments:True` |

## Who sets what

| Source | Variables it populates |
|--------|------------------------|
| User / job script | `KEMPNERFORGE_LOG_DIR`, `IB_IFNAME`, `PYTORCH_CUDA_ALLOC_CONF`, optionally `NCCL_*` overrides |
| `torchrun` | `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` |
| `srun` (SLURM) | `SLURM_*` (incl. `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`, `SLURM_JOB_*`) |
| `scripts/slurm/_run_training.sh` | Exports `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`, `NCCL_*`, `GLOO_*` before calling the trainer |
| `scripts/slurm/multinode.sh`, `7b_requeue.sh`, `13b_validation.sh`, `singlenode.sh` | `KEMPNERFORGE_SHUTDOWN_LEAD_SEC`, the lead their ranks get after the shutdown signal |
| `scripts/slurm/multinode.sh`, `7b_requeue.sh`, `13b_validation.sh`, `singlenode.sh`, `interactive.sh`, `_run_training.sh` | `MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_`, so loader workers return large frees to the OS |
| `scripts/slurm/multinode.sh`, `7b_requeue.sh`, `13b_validation.sh`, `singlenode.sh`, `interactive.sh`, `_run_training.sh` | `OMP_NUM_THREADS` (1 unless already set), so the ranks of a node do not oversubscribe its CPUs |
| `init_distributed()` | Fills missing `RANK`/`LOCAL_RANK`/`WORLD_SIZE` from `SLURM_*`, missing `MASTER_ADDR`/`MASTER_PORT`, and all four `NCCL_*`/`GLOO_*` defaults |
| MLflow backend, eval publisher | `DATABRICKS_CONFIG_PROFILE` (from a `databricks://<profile>` URI) and `DATABRICKS_TOKEN` (from `DATABRICKS_API_TOKEN`) when unset or empty; the backend also fills the three `MLFLOW_*` HTTP defaults and `MLFLOW_DISABLE_TELEMETRY` above |

## See also

- [SLURM launch scripts](https://github.com/KempnerInstitute/KempnerForge/tree/main/scripts/slurm):
  how `multinode.sh`, `_run_training.sh`, and friends assemble these
  variables end-to-end.
- [Architecture § One-slide overview](../architecture/index.md):
  where `RANK`/`LOCAL_RANK`/`WORLD_SIZE` feed into the mesh
  construction.
- [Benchmarks § MoE Expert Parallelism](benchmarks.md#moe-expert-parallelism):
  where `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is
  load-bearing.
