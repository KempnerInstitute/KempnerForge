# Resume on another GPU count or GPU model

A long run rarely gets the same allocation every time it is queued. This
guide moves a run between allocations, for example from 4 H100s to 8
H200s, and keeps it the same training run: the same model and optimizer
state, the same data order (a streamed dataset excepted, see
[Limits](#limits)), and the same global batch and learning-rate
schedule. It uses auto-resume from the run's own `checkpoint.dir`, so
nothing is converted and no new run is started. To start new runs from
one of its checkpoints instead, each in a directory of its own, see
[Start a new run from a named checkpoint](#start-a-new-run-from-a-named-checkpoint).

## What to set

| The next job has | Set on the resume | Why |
|------------------|-------------------|-----|
| The same GPU count, another GPU model (H100 to H200) | nothing | A checkpoint holds no GPU-model state, and the topology is the one that saved it, so this is an exact resume: every rank restores its own RNG streams and loader state |
| Another GPU count | the first run's `train.global_batch_size`, and `checkpoint.ignore_rank_state_mismatch = true` | `grad_accum_steps` is derived for the new data-parallel size, so each step still trains on the same number of sequences; the flag lets the resume go on when each rank's saved RNG and loader state no longer fit the topology |
| Both | as for another GPU count | |

A setting tied to the GPU must still run on the new model:
`model.flash_attention_impl = "FA3"`, for one, needs a Hopper GPU such as
the H100 or H200, and fails at startup on another.

Set `train.global_batch_size` from the first job on. The checkpoint then
records it, and a resume that would train on another global batch, such
as one started without the setting on another GPU count, is refused
before it reads any state (see
[Auto-resume](../checkpointing/auto-resume.md#where-its-called)). Leave
`train.grad_accum_steps` out of the config, or at 1, its default: the
training setup derives it, and any other value must equal the derived
one, so a value that fits the first job fails at startup on another GPU
count.

`checkpoint.ignore_rank_state_mismatch` can stay set on every job: when
the checkpoint holds per-rank state (see
[Train state](../checkpointing/train-state.md#per-rank-state-schema-v1))
and the topology is the one that saved it, each rank still restores its
own RNG streams and loader state. The flag lets a change of topology
through and nothing else: per-rank state that is incomplete or
malformed stops the resume with the flag as without it, naming the
checkpoint and the warm start that goes on without that state, and a
resume whose data position cannot carry over to the new GPU count stops
too (see [Limits](#limits)).

The table assumes every job runs the same `tp`, `pp` and `ep`, so that
the GPU count sets the data-parallel size, the world size divided by
`tp × pp × ep`. Changing `tp` or `ep` on as many GPUs changes the
data-parallel size too, so such a job needs the same two settings as a
change of GPU count.

## Example: 4 GPUs, then 8

The run's config sets the global batch in sequences, and the
per-GPU micro-batch:

```toml
[train]
batch_size = 4
global_batch_size = 256
seq_len = 2048
```

The first job runs on one node of 4 GPUs. The training setup derives
`grad_accum_steps = 256 / (4 × 4) = 16`:

```bash
uv run torchrun --nproc_per_node=4 scripts/train.py configs/train/my_run.toml \
    --checkpoint.dir=/checkpoints/my_run \
    --checkpoint.ignore_rank_state_mismatch=true
```

A later job gets two nodes of 4 GPUs. It passes the same config and
overrides to 8 ranks, here through `scripts/slurm/multinode.sh`:

```bash
sbatch --nodes=2 scripts/slurm/multinode.sh configs/train/my_run.toml \
    --checkpoint.dir=/checkpoints/my_run \
    --checkpoint.ignore_rank_state_mismatch=true
```

It finds the latest checkpoint in `checkpoint.dir` and derives
`grad_accum_steps = 256 / (8 × 4) = 8`. Each step still trains on 256
sequences of 2,048 tokens. Rank 0 logs the derivation at startup, and
the checkpoints the job writes record the same global batch.

Under the [supervisor](../resilience/supervisor.md), which submits the
job again after a preemption and steps down to fewer nodes when the
larger size waits too long in the queue, set both in the config or pass
them as overrides after it: the supervisor passes every override to each
job it submits, and refuses several node counts without the flag.

## Start a new run from a named checkpoint

To try several moves from the same step, as the measurements in
[What to expect](#what-to-expect) do, start each one as a new run from
that checkpoint with `checkpoint.resume_path`, rather than a copy of the
checkpoint in each run's `checkpoint.dir`. The new run continues the
checkpoint exactly, as an auto-resume of it would, with the settings
above for another GPU count or model, and saves its own checkpoints in
its own `checkpoint.dir`:

```bash
sbatch --nodes=2 scripts/slurm/multinode.sh configs/train/my_run.toml \
    --checkpoint.resume_path=/checkpoints/my_run/step_150 \
    --checkpoint.dir=/checkpoints/my_run_from_150_on_8 \
    --checkpoint.ignore_rank_state_mismatch=true
```

Name the step directory itself, not the run's directory or its `latest`
link, which moves with each save, and keep `train.max_steps` above the
source's step, or the start is refused. The source is only read, so the
original run can go on training in its own directory. The new run logs
to new W&B and MLflow runs, and each of its checkpoints records the
source as `resumed_from` in `metadata.json`. A requeue of the new run,
or a job the supervisor submits again with the same arguments, resumes
the new run's own checkpoints; with `resume_path` still set, a
`checkpoint.dir` whose checkpoints record another source is refused (see
[Auto-resume § Starting a new run from a named checkpoint](../checkpointing/auto-resume.md#starting-a-new-run-from-a-named-checkpoint)).
A `checkpoint.load_path` warm start is another thing: it restores rank
0's data position and RNG streams on every rank and compares neither the
topology nor the global batch.

## What carries over

| State | Same GPU count | Another GPU count, with the flag |
|-------|----------------|----------------------------------|
| `step`, `tokens_seen` | continue | continue |
| Model, optimizer, scheduler | continue | continue, resharded by DCP onto the new topology |
| Data position | each rank continues its own | continues at the next unread sample of the epoch's global order for a map-style dataset; a streamed dataset (`data.hf_streaming`) cannot continue, so the resume stops, unless `checkpoint.allow_data_restart = true` restarts its data, with a warning |
| RNG streams | each rank restores its own | seeded anew from `train.seed` and the resumed step, so they do not repeat the streams the run started with |

The data order does not depend on the RNG streams, so after a change of
GPU count the run reads the same sequences, in the same steps, as it
would have without the move, up to the last step that ends inside the
epoch; only the split of each step's sequences across ranks and
micro-steps changes. An epoch ends at a micro-batch, not at an optimizer
step: the samples too few for one more batch on every rank are left
unread, so how many there are depends on the data-parallel size and
`batch_size` (see
[Stateful dataloader § Resuming on another data-parallel size](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size)).
When the move changes that number, the step that runs into the next
epoch takes another mix of the two epochs' samples than it would have
without the move, and every later step trains other samples, since the
next epoch's order starts at another point of a step. Each later epoch
end adds the change in that number again, so the two runs drift further
apart epoch by epoch. When the move leaves that number as it was, the
steps match on into the next epochs.

For example, with an epoch of 1,010 samples, 64 sequences per step and
`batch_size = 8`, 4 GPUs (`grad_accum_steps = 2`) leave 18 samples of
epoch 0 unread and 2 GPUs (`grad_accum_steps = 4`) leave 2. A run moved
from 4 to 2 GPUs after step 10 trains the same samples as a run that
stays on 4 GPUs through step 15. Its step 16 then takes 48 samples of
epoch 0 and 16 of epoch 1, against 32 and 32, and each later step of
epoch 1 differs from the 4-GPU run's in 16 of its 64 samples. Each
later epoch end moves the runs another 16 samples apart: from step 32 on,
32 of each step's 64 samples differ, and from step 48 on, 48. With an
epoch of 1,000 samples both leave 8 unread, and every step matches.

See
[Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)
for the full rules, including checkpoints saved by older versions.

## The learning rate and schedule

With the global batch fixed, every step trains on as many sequences as
before the move, so the learning rate, warmup and decay need no change:
the scheduler continues from the saved step with the saved base
learning rate.

Without `train.global_batch_size`, `grad_accum_steps` stays as
configured, and a change of GPU count changes the global batch with it:
twice the GPUs train on twice the sequences per step, while the schedule
goes on as if nothing changed. To train on another global batch on
purpose, start a new run from the checkpoint with `checkpoint.load_path`,
`checkpoint.resume_path` unset, and a new, empty `checkpoint.dir`. Such a warm start restores
`train_state.pt`, so it continues the saved schedule from its saved peak
learning rate, whatever `optimizer.lr` is now (see
[Train state § Scheduler state](../checkpointing/train-state.md#scheduler-state)).
To choose another learning rate for the new batch, warm-start from the
weights alone, with
`checkpoint.exclude_from_loading = ["optimizer", "train_state"]`: the
optimizer state, the step, the schedule and the data order then start
afresh (see
[Auto-resume § Where it's called](../checkpointing/auto-resume.md#where-its-called)).

## Checking a resume

Two tools show whether a resumed run continued the training it left.

- **The data each step trained on.** Set `data.batch_record = true` from
  the first job on. Rank 0 of every job then appends to
  `batch_record.jsonl` in `checkpoint.dir` one line per step, with the
  position in the epoch's sample order the step started and ended at, and
  a resumed job first writes a `resume` line with the checkpoint, the
  step and the position it restored (see
  [Stateful dataloader § Recording what each step trained on](../data/stateful-dataloader.md#recording-what-each-step-trained-on)).
  The resume continues the data when its `resume` line's position is the
  `after` of the restored step's line and each step after it starts where
  the previous one ended. Two runs, such as the uninterrupted run and the
  resumed one, trained on the same samples where their step lines hold the
  same positions, and for a mixture the same weights, which the record
  writes where they change, up to the end of the epoch (see
  [What carries over](#what-carries-over)). A streamed dataset is
  refused, since its position names no sample.
- **The state two checkpoints hold.**
  `scripts/compare_checkpoints.py A B` compares every model tensor and
  optimizer entry, bitwise, and the step, `tokens_seen`, scheduler state
  and data position, whatever GPU count saved each checkpoint, and exits 0
  when they match (see [Comparing checkpoints](../checkpointing/compare.md)).
  Record a checkpoint before you copy or move it with `--digest`, and
  compare the copy with the record before the next job resumes from it.
  The first checkpoint the resumed run saves can be compared with the
  uninterrupted run's checkpoint of the same step: the two can differ in
  the last bits, as two runs on the same GPUs can (see [Limits](#limits)),
  and the report gives each tensor's largest absolute difference, which
  `--atol` and `--rtol` can bound. The source that a run started with
  `checkpoint.resume_path` records as `resumed_from` is listed and not
  compared, as the tracking runs are.

## Held-out loss across a move

`eval.steps` counts batches per data-parallel rank. Each rank scores its
own share of the eval set in a fixed order (positions `r`, `r + dp`, ...
for rank `r`), so a job scores `eval.steps × data-parallel size ×
batch_size` held-out sequences, and the same ones whenever that product
is the same, as long as each rank's share of the eval set holds
`eval.steps` full batches. To compare held-out loss before and after a
change of GPU count, scale `eval.steps` inversely with the data-parallel
size, for example 64 on 4 GPUs and 32 on 8.

## Limits

- **The global batch must divide.** The data-parallel size times
  `batch_size` must divide `global_batch_size`, or the job fails at
  startup naming the operands (see
  [Validation rules § Global batch size at setup](../configuration/validation-rules.md#global-batch-size-at-setup)).
  256 sequences at `batch_size = 4` fit 4, 8 or 16 GPUs but not 12. Pick
  a global batch that fits every allocation you may get: 768 fits 4, 8,
  12, 16 and 24 GPUs at `batch_size = 4`.
- **Pipeline parallelism.** `train.global_batch_size` is refused with
  `pp > 1`, where `grad_accum_steps` is the number of pipeline
  microbatches.
- **Streamed data.** A streamed dataset (`data.hf_streaming = true`)
  keeps its data position only on the data-parallel size that saved it:
  on another GPU count every rank refuses the resume, naming the changed
  data-parallel size, since it would train the saved weights on data
  started again from the first sample. Set
  `checkpoint.allow_data_restart = true` beside the flag to go on that
  way, with a warning. A checkpoint saved before the loader recorded its
  batch size, or a mixture checkpoint saved before mixtures used one
  global order, is refused the same way (see
  [Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size)).
  The supervisor refuses several node counts for a streamed run (see
  [Resubmitting a preempted run § Runs that keep their size](../resilience/supervisor.md#runs-that-keep-their-size)).
- **Masked labels.** The loss of a micro-step is the mean over its
  unmasked label positions, and the micro-steps and ranks are averaged.
  When labels are masked, as with `data.pack_sequences = true` or VLM
  data, regrouping the same sequences into other micro-steps weighs
  their tokens slightly differently. Unpacked token data, where every
  label counts, is not affected in a dense model.
- **MoE balancing.** Some MoE terms are computed over each micro-batch's
  tokens: the softmax router's auxiliary loss (`moe.aux_loss_weight`, on
  by default), the sigmoid router's `moe.sequence_aux_loss_weight`, the
  routes `moe.capacity_factor > 0` drops and the scale
  `moe.gradient_scale = true` gives each expert. Regrouping the same
  sequences into other micro-steps changes them slightly, on unpacked
  data too.
- **Floating point.** A resumed run is not bitwise identical to the
  uninterrupted one. In the measurements below, the first resumed step's
  loss matched to the bit on the same GPU count, and every later step
  differed, on the same GPUs too; see below for how large the
  differences are, and
  [Train state § Bitwise reproducibility on GPU](../checkpointing/train-state.md#bitwise-reproducibility-on-gpu)
  for why.

## What to expect

Measured with a 149M-parameter decoder-only model (bf16, AdamW, FSDP2,
global batch 256 × 2,048 tokens) trained for 250 steps. Each run was
resumed from its step-150 checkpoint on another allocation, on H100 and
H200 nodes of 4 GPUs: the same GPU model and count (a plain restart),
another GPU count (4 to 8, 8 to 4), another GPU model (H100 to H200,
H200 to H100), or both. Every resumed run was compared with the same run
trained without interruption, over three seeds for runs started on 4
H100s or 8 H200s and one seed for runs started on 8 H100s or 4 H200s.
These runs set `grad_accum_steps` per job (16 on 4 GPUs, 8 on 8); one
more group, started on 4 H100s, set `train.global_batch_size` to 256
instead, and its numbers fall within the bounds below. The measurements
do not cover masked or streamed data, other optimizers, tensor, pipeline
or expert parallelism, other GPU generations, or larger models and
longer runs.

- Every resumed run starts from exactly the uninterrupted run's state:
  every model and optimizer tensor, the scheduler, the step and the data
  position match, and each of the 100 steps after the resume trains on
  the same 256 sequences.
- The first resumed step's loss is bitwise equal on the same GPU count,
  including a change of GPU model, and within 1e-7 on another count,
  where each micro-step averages another group of the step's sequences.
  On the same layout, H100 and H200 give that loss to the bit.
- After the first resumed step, the training losses drift apart by up
  to about 8e-4. A plain restart on the original GPU model and count
  drifts too, by 7.1e-5 to 6.5e-4 here, and every move stayed within
  3.2 times the plain restart of the same seed. Training is not bitwise
  reproducible from run to run here: two runs started from step 0 with
  the same seed, even on the same GPUs, agree for two steps and drift
  apart from the third.
- One hundred steps after the resume, held-out loss is within 2.1e-4 of
  the uninterrupted run's in every case. Over three seeds, the 95%
  interval of the mean difference lies within ±4e-4 for every move, the
  plain restart included.

## See also

- [Resharding § Scaling a run to a different world size](../checkpointing/resharding.md#scaling-a-run-to-a-different-world-size):
  what the flag keeps and drops, in full.
- [Auto-resume](../checkpointing/auto-resume.md): how a job finds its
  checkpoint, and the global batch comparison.
- [Stateful dataloader § Resuming on another data-parallel size](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size):
  how the data position carries over.
- [Stateful dataloader § Recording what each step trained on](../data/stateful-dataloader.md#recording-what-each-step-trained-on)
  and [Comparing checkpoints](../checkpointing/compare.md): the record
  and the comparison of [Checking a resume](#checking-a-resume).
- [Scaling guide](scaling-guide.md): choosing the global batch.
- [Resubmitting a preempted run](../resilience/supervisor.md): the
  supervisor that resubmits a job on fewer nodes.
