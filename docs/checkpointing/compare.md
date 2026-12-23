# Comparing checkpoints

[`scripts/compare_checkpoints.py`](https://github.com/KempnerInstitute/KempnerForge/blob/main/scripts/compare_checkpoints.py)
compares two checkpoints entry by entry, whatever layout saved each, and
says whether they hold the same training state. It runs in one CPU
process, without a distributed launch. Here it compares a checkpoint saved
on 2 ranks with the same state loaded on 4 ranks and saved again, after
one element of the token embedding was changed:

```bash
uv run python scripts/compare_checkpoints.py \
    /checkpoints/two_ranks/step_1 /checkpoints/four_ranks/step_1
```

```text
A: /checkpoints/two_ranks/step_1
B: /checkpoints/four_ranks/step_1
model.token_embedding.embedding.weight: 1 of 512 values differ, largest absolute difference 1
Not compared, as they describe the layout or the saving run, and differ: train_state.dataloader.batches_yielded, train_state.dataloader.sampler.num_replicas, train_state.global_batch.dp_size, train_state.global_batch.grad_accum_steps, train_state.per_rank, train_state.rng, metadata.global_batch.dp_size, metadata.global_batch.grad_accum_steps
Compared 12 model tensors, 62 optimizer entries, 0 other entries, 16 train state fields and 5 metadata.json fields: 1 differ, 0 only in A, 0 only in B.
The checkpoints differ.
```

Without the changed element, the same comparison ends `0 differ, 0 only in A,
0 only in B.` and `The checkpoints match.`, and exits 0.

It exits 0 when the checkpoints match, 1 when anything differs, and 2 when
it cannot compare them: on a usage error, such as a path that is not a
checkpoint step directory, and on an error reading a checkpoint, such as a
shard file that was lost, which it prints.
`A` and `B` are `step_N` directories, or links to one such as `latest`,
or digests (see [Digests](#digests)). The logic lives in
`kempnerforge.checkpoint.compare`, whose `compare_checkpoints` returns
the same comparison to Python code.

## What is compared

- **Every DCP entry, by name.** A tensor is compared by shape, dtype and
  value, and any other entry, such as an optimizer param group's `lr` or
  `betas`, by equality. Model tensors (`model.*`) and optimizer entries
  (`optimizer.*`, including the per-parameter moments and `step`) are
  counted apart. A difference names the entry; for a tensor it gives how
  many elements differ and the largest absolute difference among all of
  them. An entry that only one checkpoint holds is reported with its dtype
  and shape.
- **`train_state.pt`**, field by field, each leaf of a nested record on
  its own: `step`, `tokens_seen`, the scheduler state, the data position,
  and the run's other records, such as `phase_idx`, `plugins` and the
  `global_batch_size` of the global batch record. The data position is
  the part that means the same on any layout: the epoch, the
  `global_position` in the epoch's sample order, the dataset length, and
  the sampler's epoch, seed and, for a mixture, its weights (see
  [Stateful dataloader](../data/stateful-dataloader.md#resuming-on-another-data-parallel-size)).
  For a streamed dataset it is each data-parallel rank's epoch and batch
  count, from the per-rank state. A checkpoint saved before the loader
  recorded `global_position` counts the part of the epoch one rank
  consumed, which the resume continues: its `batches_yielded`, the
  sampler's `num_replicas` and, when it records one, its `batch_size` are
  compared as saved. The count is not turned into samples: a resume reads
  it in batches of its own batch size, whatever batch size the checkpoint
  records, so the same samples counted in two batch sizes resume at
  different samples. A mixture's per-rank `samples_consumed` from an
  earlier version is compared with `num_replicas`.
- **`metadata.json`**, field by field.

DCP keeps each tensor as the chunks the saving ranks held, and reads it
back whole whatever layout saved it, so a checkpoint saved on 2 ranks
compares with one saved on 4, under FSDP, HSDP, tensor or expert
parallelism alike. A checkpoint saved under pipeline parallelism keeps one
DCP index per stage: its entries are named `pp<k>/` and their key, so it
compares with a checkpoint of the same pipeline degree. Two pipeline
layouts are reported as a `layout` difference, and their entries are not
compared; the degree a pipeline checkpoint's `metadata.json` records as
`pp` is a difference of its own, `metadata.pp`.

## What is not compared

Some fields describe the layout or the run that saved a checkpoint rather
than the state it holds. They are listed, with whether they differ, but a
difference in them does not count:

| Field | Why |
|-------|-----|
| `train_state.rng`, `train_state.per_rank` | Each rank's RNG streams and loader state, one entry per saving rank |
| `train_state.dataloader.batch_size`, `batches_yielded`, `base_seed_rng_state`; `train_state.dataloader.sampler.num_replicas`, `rank` | The loader's micro-batch, its count in this layout's batches, and the CPU RNG state its workers' seeds came from (see [Worker RNG](../data/stateful-dataloader.md#worker-rng)); in a checkpoint saved before `global_position` was recorded, the count, `num_replicas` and any `batch_size` beside the count are the position, and are compared as saved (above) |
| `dp_size`, `batch_size`, `grad_accum_steps` of `global_batch`, in both files | A resume on another layout changes them while `global_batch_size` stays (see [Resume on another GPU count or GPU model](../how-to/resume-on-different-gpus.md)) |
| `wandb_run_id`, `mlflow_run_id`, `metadata.json`'s `tracking` | The tracking runs that saved the checkpoint |
| `resumed_from`, in both files | The checkpoint a run started from with `checkpoint.resume_path`, which only that run's checkpoints record (see [Auto-resume § Starting a new run from a named checkpoint](auto-resume.md#starting-a-new-run-from-a-named-checkpoint)) |

`--json` prints them under `not_compared`, each with its `differs` flag.

## Tolerances

Tensors are compared bitwise by default, so `-0.0` differs from `0.0`, and
NaN matches only a NaN of the same bits. With `--atol` or `--rtol`, or
both, an element matches when `|a - b| <= atol + rtol × |b|`, computed in
float64, with NaN matching NaN, as `torch.isclose` decides. A bool tensor
is always compared bitwise, and values that are not tensors always by
equality.

```bash
uv run python scripts/compare_checkpoints.py run_a/step_250 run_b/step_250 --atol 1e-6
```

## JSON output

`--json` prints one object: the two paths, `match`, the tolerances, the
counts of what was compared, each difference, and the fields not compared.
For the checkpoint above against the same state saved as step 2, with the
`not_compared` list shortened to two of its 13 entries:

```json
{
 "a": "/checkpoints/two_ranks/step_1",
 "b": "/checkpoints/four_ranks/step_2",
 "match": false,
 "atol": null,
 "rtol": null,
 "compared": {"model": 12, "optimizer": 62, "other": 0, "train_state": 16, "metadata": 5},
 "differences": [
  {"key": "train_state.step", "kind": "value", "a": 1, "b": 2},
  {"key": "metadata.step", "kind": "value", "a": 1, "b": 2}
 ],
 "not_compared": [
  {"key": "train_state.dataloader.batch_size", "differs": false},
  {"key": "train_state.dataloader.sampler.num_replicas", "differs": true}
 ]
}
```

A difference's `kind` is `value` (with `numel`, `differing` and
`max_abs_diff` for a tensor, or the two values `a` and `b`), `digest`,
`shape`, `dtype`, `type` (a tensor against another value), `only_in_a`,
`only_in_b`, or `layout`.

## Digests

`--digest A` prints a JSON record of one checkpoint: the SHA-256 digest of
each tensor's bytes with its shape and dtype, every other entry's value,
the compared fields of the train state and `metadata.json`, and a digest
of each field not compared. A digest takes the place of either checkpoint
in a comparison, which then compares digests, so a checkpoint can be
recorded once, before it is copied, moved or deleted, and compared later:

```bash
uv run python scripts/compare_checkpoints.py --digest /checkpoints/run_a/step_150 > step_150.json
uv run python scripts/compare_checkpoints.py step_150.json /scratch/copy_of_run_a/step_150
```

A digest holds no values, so a comparison with one reports a changed tensor
as `digest`, without the largest difference, and refuses `--atol` and
`--rtol`.

## Memory and time

Entries are read one at a time: DCP reads the chunks of one entry from the
shard files and assembles it, so the process holds at most one tensor of
each checkpoint, and compares the two in slices of 16M elements. Reading a
tensor opens the shard file of every rank that held a chunk of it, so a
checkpoint saved on many ranks takes longer to read than its size alone
suggests.

## Trust

Reading a checkpoint unpickles its DCP index, its entries that are not
tensors and its `train_state.pt`, as a load does, and refuses a
`train_state.pt` another user owns (see
[Loading runs pickle](index.md#loading-runs-pickle)). Compare only
checkpoints you trust.

## See also

- [Resume on another GPU count or GPU model § Checking a resume](../how-to/resume-on-different-gpus.md#checking-a-resume):
  the comparison together with the record of each step's data.
- [Stateful dataloader § Recording what each step trained on](../data/stateful-dataloader.md#recording-what-each-step-trained-on):
  `data.batch_record`.
- [Train state](train-state.md): what `train_state.pt` holds.
