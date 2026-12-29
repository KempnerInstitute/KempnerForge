# Resubmitting a preempted run

On a preemptible partition SLURM can take a job's nodes at any time. With
`#SBATCH --requeue` the job goes back in the queue at the same size and
waits there until that many nodes are free again.

[`kempnerforge/resilience/supervisor.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/kempnerforge/resilience/supervisor.py)
adds a supervisor, a small process on a CPU allocation. It submits the
training job (the worker), watches it, and when SLURM preempts the worker
or loses one of its nodes, submits it again, on fewer nodes while the
larger size waits too long in the queue. Each new job resumes from the
newest checkpoint through [auto-resume](../checkpointing/auto-resume.md),
and DCP loads that checkpoint on the new number of GPUs (see
[Resharding](../checkpointing/resharding.md)). A run started from a
named checkpoint with `checkpoint.resume_path` needs nothing more: every
job gets the same arguments, the first starts from that checkpoint, and
the later ones resume the run's own (see
[Auto-resume § Starting a new run from a named checkpoint](../checkpointing/auto-resume.md#starting-a-new-run-from-a-named-checkpoint)).
The supervisor counts the newest checkpoint in `checkpoint.dir` toward
`train.max_steps` only when it records that source, as a worker's start
checks it, so another run's checkpoint left there never finishes this
one (see the details below).

The supervisor does not make a job elastic: a preemption still stops every
rank, and the run loses the steps since its last checkpoint.

## Worked example

Train a 7B model on 8 nodes of a preemptible partition, and accept 4 or 2
nodes when 8 are not free within an hour. Save this as
`supervise_7b.sh` in the repository and submit it with
`sbatch supervise_7b.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=kf-supervisor
#SBATCH --partition=<cpu-partition>
#SBATCH --account=<account-name>
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%j_%x.out

uv run python scripts/supervise.py --nodes=8,4,2 \
    --pending-limit-sec=3600 --max-restarts=20 \
    --sbatch-arg=--partition=<preemptible-partition> \
    scripts/slurm/multinode.sh configs/train/7b.toml \
    --data.dataset_path=<your shards> --train.max_steps=50000 \
    --checkpoint.ignore_rank_state_mismatch=true
```

The supervisor job needs one CPU and under 1 GB of memory, most of it for
importing torch to read the config; it sleeps between checks. Run it as a
batch job like this one, not on a login node, since it runs for days. The
worker script must take the config and its overrides as its arguments, as
`scripts/slurm/multinode.sh` does, and every argument after the config is a
config override passed to every worker job.

Its log, with the timestamps left out, tells the story of the run:

```text
INFO Submitted job 4100 on 8 nodes
WARNING Job 4100 waited 3600 s for 8 nodes, past the 3600 s limit: cancelled it, asking for 4 instead
INFO Submitted job 4101 on 4 nodes
INFO Auto-resume: found latest checkpoint at /path/to/KempnerForge/checkpoints/7b/step_21000
WARNING Job 4101 ended PREEMPTED; submitting it again (restart 1 of 20)
INFO Submitted job 4102 on 8 nodes
INFO Auto-resume: found latest checkpoint at /path/to/KempnerForge/checkpoints/7b/step_38000
WARNING Job 4102 completed at its time limit (172740 s of 172800 s) with the newest checkpoint at step 38000 of 50000; submitting it again (restart 2 of 20)
INFO Submitted job 4103 on 8 nodes
INFO Auto-resume: found latest checkpoint at /path/to/KempnerForge/checkpoints/7b/step_50000
INFO Job 4103 completed and the newest checkpoint is at step 50000 of 50000: finished
```

The supervisor exits with status 0 when the newest checkpoint reaches
`train.max_steps`, 1 when it stops otherwise, and 2 on a bad argument.

## What it does

The supervisor reads the worker's state with `sacct` once per poll
interval and acts on it:

| The worker | The supervisor |
|------------|----------------|
| waits in the queue `--pending-limit-sec` after its submission | cancels it and submits it on the next node count; the last one waits as long as it takes |
| ends in any state with the newest checkpoint at `train.max_steps` | stops: finished |
| ends `PREEMPTED`, `NODE_FAIL` or `BOOT_FAIL` short of `train.max_steps` | submits it again on the first node count, up to `--max-restarts` times |
| ends `COMPLETED` short of `train.max_steps` within 15 minutes of its time limit | submits it again on the first node count, as a restart (see [Time limits](#time-limits)) |
| ends `COMPLETED` short of `train.max_steps` earlier, or with no time limit `sacct` gives a number for | stops: the worker stopped on a `SIGUSR1` or on the NaN check |
| ends in any other state, such as `FAILED`, `OUT_OF_MEMORY`, `TIMEOUT` or `CANCELLED` | stops, naming the state and the exit code |

A few details:

- When the worker ends, the supervisor looks at the newest checkpoint
  first, so a worker that saved `train.max_steps` and then failed in its
  teardown, or was preempted, finishes the run instead of being submitted
  again.
- Each submission after a preemption, a node failure or a stop at the time
  limit asks for the first node count again, so a run that stepped down
  returns to its full size when the queue allows. `--max-restarts` counts
  these resubmissions; a step-down does not count.
- The step-down happens at the first check after the limit, so with the
  default poll interval up to 10 minutes after it.
- The supervisor passes `--nodes` and `--no-requeue` to `sbatch` after your
  `--sbatch-arg` options, so they win over those and over the script's
  `#SBATCH --nodes` and `#SBATCH --requeue`. Without `--no-requeue`, SLURM
  would put a preempted worker back in the queue at its old size itself.
- A worker seen running and then waiting in the queue again gets the full
  pending limit again.
- A failed `sbatch` stops the supervisor, since it may have queued the job
  anyway: check `squeue` before you start it again. A failed `sacct` or
  `scancel` is tried again at the next check. A job that reads `CANCELLED`
  after its step-down's `scancel` reported an error counts as cancelled by
  the step-down, since only the reply was lost, and the step-down goes on.
  The supervisor stops when SLURM gives no state for the worker for an
  hour, and for three checks in a row.
- A run whose newest checkpoint already reached `train.max_steps` submits
  nothing.
- For a run started with `checkpoint.resume_path`, the newest checkpoint
  in `checkpoint.dir` must record that source as `resumed_from` in its
  `metadata.json`, the check a worker's start makes, before either
  decision on `train.max_steps`: before the first submission, and when a
  worker ends. One that records no source or another, or whose
  `metadata.json` cannot be read, is another run's, which a worker would
  refuse at startup, so the supervisor stops, not finished, submits
  nothing, and names the checkpoint, both sources and what to change. The
  recorded path is compared, not opened, so a run whose source has since
  been removed still finishes. An empty `checkpoint.dir` has nothing to
  check: the first worker starts from the source.

## Changing size

A job on fewer nodes runs on a smaller world size, and auto-resume refuses
a checkpoint saved on another world size unless the config sets
`checkpoint.ignore_rank_state_mismatch = true` (see
[Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)).
The supervisor refuses several node counts without it, before it submits
anything. With it, a resume on another size keeps the step, the model,
optimizer and scheduler state and the data position, and seeds the
random streams anew from the run's seed and the resumed step; a resume on
the size that saved the checkpoint is exact, as before. A data position
that cannot carry over to the new size, such as one in a checkpoint saved
before the loader recorded its batch size, stops the worker at startup
instead, naming the reason, unless the config also sets
`checkpoint.allow_data_restart = true`, which starts the data again at
its first sample; a worker that stops so stops the supervisor.

Every node count must fit the run's parallel layout: nodes times GPUs per
node must be divisible by `dp_replicate × tp × pp × cp × ep`, with
`distributed.dp_shard` left at -1. A worker whose size does not fit fails at
startup, which stops the supervisor.

A smaller job also has a smaller data-parallel size. With
`train.global_batch_size` unset, each step trains on `train.batch_size ×
train.grad_accum_steps × data-parallel size` samples, fewer than before,
while the learning-rate schedule still counts steps: the supervisor
resubmits the same overrides and does not change `train.grad_accum_steps`.
Set `train.global_batch_size` to keep the global batch through a
step-down: each worker derives `train.grad_accum_steps` from its own
data-parallel size, so a job on half the nodes takes twice the
micro-steps per step and trains on the same number of samples (see
[Validation rules § Global batch size at setup](../configuration/validation-rules.md#global-batch-size-at-setup)).
Leave `train.grad_accum_steps` out of the config, or at 1, since a fixed
value fits one size only. Every node count must then also give a
data-parallel size that divides `global_batch_size` into whole micro-steps
of `train.batch_size`: a worker whose data-parallel size does not divide
it fails at startup, naming the operands, which stops the supervisor.
Each resume compares its global batch with the one the checkpoint
records, and refuses another (see
[Auto-resume](../checkpointing/auto-resume.md#where-its-called)).

### Runs that keep their size

A stream's data position resumes only on the data-parallel size that saved
it: `data.hf_streaming = true` saves a count of batches of a split that
depends on the data-parallel size, so a resume on another size stops
even with `checkpoint.ignore_rank_state_mismatch`, and with
`checkpoint.allow_data_restart` too the data would start over from its
first sample. The supervisor refuses several node counts for such a run
before it submits anything, with either setting; give it one. It loads
the config and the overrides as the worker does and follows the data
pipeline's choice of loader.

A single dataset (`data.dataset_path`, or `data.hf_dataset_name` without
streaming), a weighted `[[data.datasets]]` mixture and the dataset of a VLM
run save a position in the epoch's global sample order, which resumes on
any size (see
[Stateful dataloader § Resuming on another data-parallel size](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size)),
and a run on random tokens has no data position to keep. A mixture
checkpoint saved before mixtures used one global order resumes its data
position on no size (see
[Mixing and annealing § Limitations](../data/mixing-and-annealing.md#limitations)).

## Cluster policy

On FASRC's clusters, which host the Kempner partitions, a program that
submits and watches jobs follows FASRC's
[responsibilities](https://docs.rc.fas.harvard.edu/kb/responsibilities/),
and the supervisor does:

- It reads job states with `sacct`, as FASRC asks of such a program, one
  `sacct` per check. It checks every `--poll-interval-sec`, 600 seconds by
  default, and refuses an interval under 60 seconds: FASRC allows `sacct`
  once a minute at most, and asks that `squeue` and `scontrol`, which block
  the scheduler, run about once every 10 minutes and never more than once
  a minute.
- It starts an `sbatch` at least one second after the previous one
  returned; FASRC asks for 0.5 to 1 second between submissions.
- It never changes a file's times. If `checkpoint.dir` is on scratch, the
  [scratch policy](https://docs.rc.fas.harvard.edu/kb/policy-scratch/)
  purges old files there, and changing their times to keep them from the
  purge is not allowed. Copy a checkpoint you want to keep to lab storage.

## Time limits

A worker that reaches its time limit saves its emergency checkpoint and
exits before SLURM ends it (see [SLURM preemption](slurm-preemption.md)),
so its job ends `COMPLETED` short of `train.max_steps`. The supervisor reads
the job's run time and time limit (`ElapsedRaw` and `TimelimitRaw`) in the
same `sacct` call as its state. A job that completed within 15 minutes of
its limit (`TIME_LIMIT_MARGIN_SEC`) is submitted again on the first node
count, as a restart, so a run longer than the worker's time limit goes on
job after job; `scripts/slurm/multinode.sh` asks for 48 hours.

A job that completed earlier stopped on a `SIGUSR1` or on the NaN check, and
the supervisor stops, as it does when `sacct` gives the limit as no number,
such as `UNLIMITED`. The rule cannot tell those stops from a stop at the
limit when they fall in its last 15 minutes: such a job is submitted again
too, within `--max-restarts`, and under a time limit of 15 minutes or less
every stop counts as one at the limit. A worker whose emergency save does
not finish before the limit ends `FAILED` or `TIMEOUT`, and the supervisor
stops. So does one under `scripts/slurm/singlenode.sh` even when the save
finished, since its `torchrun` exits with status 1 (see
[SLURM preemption](slurm-preemption.md)). A launch script that asks for its
shutdown signal more than 14 minutes before the limit, rather than the 120
seconds the shipped scripts ask for, can end outside the margin, since SLURM
may send the signal a minute early, and then stops the supervisor.

## Restarting the supervisor

The supervisor keeps its state in memory. When its own job ends, at its
time limit or by `scancel`, it logs the worker job it leaves behind, which
keeps running:

```text
WARNING Supervisor stopped; job 4102 is left as it is. To watch it again, start the supervisor with --job-id=4102
```

Start the next supervisor with the same arguments and `--job-id=4102`: it
watches that job instead of submitting one. Without `--job-id` it would
submit a second worker on the same checkpoint directory while the first
one runs. It does not step down a job given with `--job-id`, since it did
not choose that job's size, and its count of restarts starts at 0. To let a
pending job given with `--job-id` step down, cancel it with `scancel` and
start the supervisor without `--job-id`.

## Stopping a supervised run

Stop the worker as usual, `scancel --signal=USR1 <job>` for a checkpoint
first (see [SLURM preemption § SIGUSR1](slurm-preemption.md#sigusr1)). It
ends `COMPLETED` before `train.max_steps`, or `CANCELLED` after a plain
`scancel`, and the supervisor stops without submitting it again. A
`SIGUSR1` stop in the last 15 minutes of the job's time limit looks like a
stop at the limit and is submitted again (see [Time limits](#time-limits)),
so in that window cancel the supervisor's own job first.

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `SCRIPT` | | batch script that takes a config and overrides, like `scripts/slurm/multinode.sh` |
| `CONFIG` | | training config; the arguments after it are config overrides for every job |
| `--nodes` | required | node counts to ask for, largest first, such as `8,4,2` |
| `--pending-limit-sec` | 3600 | how long a job may wait in the queue before the next smaller size |
| `--max-restarts` | 10 | resubmissions after a preemption, a node failure or a stop at the time limit |
| `--poll-interval-sec` | 600 | seconds between checks of the worker's state, at least 60 |
| `--sbatch-arg` | none | an `sbatch` option for every worker job, such as `--sbatch-arg=--partition=<name>`; repeat it for more |
| `--job-id` | none | a worker job to watch first instead of submitting one |

From Python, `Supervisor` takes the same settings; `run()` returns a
`SupervisorResult` with `finished`, `reason` and `restarts`:

```python
from kempnerforge.resilience import Supervisor

result = Supervisor(
    "scripts/slurm/multinode.sh",
    "configs/train/7b.toml",
    ["--train.max_steps=50000", "--checkpoint.ignore_rank_state_mismatch=true"],
    [8, 4, 2],
).run()
```

Every SLURM command goes through one runner, `Slurm(runner)`. Pass a
runner that answers `sbatch`, `sacct` and `scancel` to try the supervisor
without a cluster, as `tests/unit/test_supervisor.py` does.

## See also

- [SLURM preemption](slurm-preemption.md): what a worker does when SLURM
  signals it, and `--requeue`.
- [Auto-resume](../checkpointing/auto-resume.md): how each new worker finds
  the checkpoint it resumes from.
- [`scripts/supervise.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/supervise.py):
  the command line.
