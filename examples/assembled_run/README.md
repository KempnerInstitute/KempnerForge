# Assembled-run example

A text-model training run assembled step by step from the pieces that
`run_training` (`kempnerforge/training/entry.py`) builds, in the order it builds
them, with the ordering constraints written down. `scripts/train.py` hands the
whole job to `run_training`; `train.py` here builds the job itself, so an
experiment that has to own one phase, such as how the model or the data is
built, can start from a run that works and keep the order. `kempnerforge/`
never imports this directory, so it can be deleted without touching the core.
The [training loop](../../docs/training/training-loop.md#entry-point-setup)
page describes the same phases from the core's side.

The order is not evident from the pieces, and getting it wrong rarely crashes.
The data position shows what such a mistake costs, and it is one the training
loop does stop. The restore runs before the dataloader exists, so the
checkpoint manager keeps the saved position, and a separate call applies it
once the loader is built:

```python
data = build_data_pipeline(config, runtime)
ckpt_mgr.apply_dataloader_state(data.dataloader)
```

Every rank makes the call, with a loader or without one, since the ranks first
share what their loaders can do with the position. Leave it out and the model,
optimizer and scheduler would resume while
the loader started over, so the run would train again on batches it has
already seen. `run_training_loop` refuses such a run: before its first step it
raises a `RuntimeError` that names `apply_dataloader_state`.

## Layout

```
examples/assembled_run/
├── README.md
├── train.py              # the run, phase by phase; train.py <config.toml> [overrides]
├── configs/
│   └── tiny_cpu.toml     # a model that trains on one CPU process
└── tests/
    └── test_assembled_run.py   # end to end on one CPU process: stop, resume, data, losses
```

## Run it

On one CPU process, on a shard of random tokens below the tiny model's
vocabulary size of 256, written under `data/`, which git ignores:

```bash
mkdir -p data/tokens
uv run python -c "import numpy as np; np.save('data/tokens/shard_0.npy', \
    np.random.default_rng(0).integers(0, 256, 1_000_000, dtype=np.uint16))"
uv run python examples/assembled_run/train.py examples/assembled_run/configs/tiny_cpu.toml \
    --data.dataset_path=data/tokens
```

It trains 2000 steps and saves a checkpoint every 500 to
`checkpoints/assembled_run` (set `--checkpoint.dir` to keep runs apart). Once it
has logged `Shutdown handler registered`, send it `SIGUSR1` or `SIGTERM`, for
example with `kill -USR1 <pid>` from another shell, and it saves an emergency
checkpoint at the end of the step and exits; the same command then resumes from
that checkpoint, at the data position it stopped at. A signal that arrives
before that line, while Python starts up, ends the process with no checkpoint.
Ctrl-C is not a shutdown signal: the run stops without an emergency checkpoint,
and the next one resumes from the last checkpoint saved on the interval.

On GPUs, `train.py` takes a text-model config as `scripts/train.py` does:

```bash
uv run torchrun --nproc_per_node=4 examples/assembled_run/train.py <config.toml> \
    --data.dataset_path=<your shards>
```

## The ordering constraints

`train()` builds the phases in this order. The docstring of the function named
first in each item states the constraint again, with its reason, beside the
code; the names after it are the core pieces it orders.

1. **The shutdown timeouts before the process group** (`train`;
   `resolve_shutdown_timeouts`). A malformed `KEMPNERFORGE_SHUTDOWN_LEAD_SEC`
   stops the run before any rank joins the process group.
2. **The runtime before any build phase** (`start_runtime`;
   `setup_distributed`). The config is checked for the world size, and
   `model.flash_attention_impl` activated when it is set, before the
   process group starts, and the model is built on the runtime's device and
   mesh, its initial weights drawn from the RNGs seeded with `train.seed`.
   With `train.global_batch_size` set, `train.grad_accum_steps` is derived
   from the mesh's data-parallel size here, before any phase reads it, and
   `run_training_loop` refuses a run in which it was not.
3. **The shutdown handler before the first build phase, and retired last**
   (`train`; `ShutdownHandler`). A `SIGTERM` or `SIGUSR1` during the build does
   not kill the process: the loop saves the emergency checkpoint at its first
   step boundary. `run_training_loop` never retires the handler, and `train`
   calls `finish()` only after the process group is destroyed, so a second
   signal cannot cut the emergency checkpoint's flush or the teardown short.
4. **The loss before the model** (`build_model_and_loss`; `build_loss_fn`,
   `build_model`). With `distributed.pp > 1` the pipeline schedule, built with
   the model, computes the loss.
5. **The autocast dtype after the model** (`build_model_and_loss`;
   `autocast_dtype`). With `train.fp32_master_weights`, forward passes run under
   `torch.autocast` only where no FSDP2 wrap casts the weights, which only the
   built model shows.
6. **The optimizer after the model's parallel wrap, and the scheduler after the
   optimizer** (`build_optimizer_and_scheduler`; `build_optimizer`,
   `build_scheduler`). FSDP2 replaces each parameter with a sharded `DTensor`,
   and the optimizer has to hold those.
7. **The checkpoint manager after the model and the optimizer, and `claim_dir`
   before the restore and any save** (`resume`; `build_checkpoint_manager`,
   `check_resume_path`, `CheckpointManager.claim_dir`). The manager holds
   both, and saves and loads their state; the claim keeps two live runs out of
   one `checkpoint.dir`. Before the claim, a `checkpoint.resume_path` that
   cannot start the run is refused, as far as the paths tell without a load,
   so a refused start writes nothing: not into the run it would start from,
   and not a `checkpoint.dir` of its own. A claim that raises after rank 0
   holds it, or a restore that raises after the claim, releases it, since
   the run has saved nothing.
8. **The restore after the model, the optimizer and the scheduler** (`resume`;
   `restore_checkpoint`). It restores their state and the RNGs', refuses a
   checkpoint that does not fit the built model before reading any of its
   tensors, and returns the step the run starts from. An auto-resume also
   writes the tracking run ids the checkpoint saved into `config.metrics`.
9. **The tracking backends after the restore and before the first save**
   (`start_tracking`; `MetricsTracker.init_backends`,
   `CheckpointManager.set_tracking_source` and `set_checkpoint_registrar`). The
   backends continue the runs the restore named, and every checkpoint records
   them.
10. **The ranks' agreement on the data build before `apply_dataloader_state`**
    (`build_data`; `build_data_pipeline`, `check_phase_weights`,
    `CheckpointManager.agree`). Every rank reports whether it built its data,
    with a sampler that takes every data phase's weights, before any rank goes
    on, so a build that fails on one rank fails the run on every rank, the
    others with an error naming it. Leave the agreement out and the other ranks
    go on into collectives that rank never joins, such as the training loop's
    first, which holds them until the process-group timeout
    (`distributed.nccl_timeout_sec`, 1800 s by default) or the launcher's kill.
    On a resume, the check of the data position can fail on them first, with a
    lost-connection error that does not say what failed.
11. **`apply_dataloader_state` after the restore and the loader, and before the
    loader's first batch** (`build_data`;
    `CheckpointManager.apply_dataloader_state`). The case above: the data is
    built after the restore, as `run_training` builds it, so the load keeps the
    position and this call applies it; left out, `run_training_loop` raises
    before its first step. Called before the restore it finds nothing to apply,
    and the loop then raises as if it were left out. Every rank calls it, since
    the ranks check the position together before any of them applies it.
12. **The phases after the restore and the data** (`build_data`;
    `build_phase_state`). It applies each data phase that starts at or before
    the restored step, so the run starts in the phase it stopped in, at that
    phase's `lr_scale` and, on a mixture, with its weights on the sampler.
13. **The NaN count and the documents seen after the restore** (`train`;
    `NaNDetector`, `TrainingSession`). The detector continues the count of NaN
    steps in a row that the checkpoint saved, so a resumed run stops at the step
    an uninterrupted one stops at, and the session continues the count of
    documents seen, for a step body that reports documents.
14. **The teardown on the success path only** (`train`;
    `CheckpointManager.release_dir`, `destroy_distributed`,
    `ShutdownHandler.finish`). The tracker closes on every path, since its
    backends are rank-local. Releasing `checkpoint.dir`, destroying the process
    group and retiring the shutdown handler run only once the loop has
    returned: destroying the process group while an exception unwinds would
    meet ranks still inside a collective. A run that raised in its loop leaves
    its claim, which the next run takes over once it has ended, and its handler
    armed, so the forced-exit timer still bounds its exit. One that raised
    before its loop began has saved nothing, so its claim is released.

## What it leaves out

- **VLM runs**, which it refuses. `run_training` adds steps for them: the
  optimizer built while the modules a freeze stage unfreezes later require
  gradients, the model's `tokens_per_image` for the data, and the dynamic
  FlexAttention shapes of packed rows.
- **The `step_fn` and `data_fn` arguments** of `run_training`: replace
  `select_step_fn(config)` or `build_data_pipeline` in `train.py` instead. A
  data builder of your own must return the `dp_rank` and `dp_size` of
  `get_dp_info(runtime.device_mesh)`, which `run_training` checks of a
  `data_fn`.

## Tests

```bash
uv run pytest examples/assembled_run/tests -v
```

The tests run `train.py` end to end on one CPU process, with
`configs/tiny_cpu.toml` cut to 6 steps on random tokens. They stop a run with
`SIGUSR1`, the manual stop (`scancel --signal=USR1`), after step 3, and resume
it in the same `checkpoint.dir`:

- The resumed run reads the batches an uninterrupted run reads after step 3,
  and the step losses of the two runs together equal the uninterrupted run's.
  Without `apply_dataloader_state` this test fails.
- With `apply_dataloader_state` made a no-op, the resumed run stops before its
  first step with the error that names the call, and saves no checkpoint.
- On a mixture of two sources that a phase reweights at step 2, the resumed run
  reads the uninterrupted run's batches too, which it does not when
  `build_phase_state` gets step 0 instead of the restored step.
- A NaN streak that stops an uninterrupted run at step 3 stops a run resumed
  inside it at step 3 too, and a step body that reports documents counts them
  on across the resume.
- The signal leaves the emergency checkpoint as `latest`, the claim on
  `checkpoint.dir` released and the `SIGTERM` and `SIGUSR1` handlers as they
  were. A run whose hook raises keeps its claim and its shutdown handler.
- A data build that fails, on a token directory with no shards or on a data
  phase whose weights the sampler refuses, goes through the ranks' agreement on
  the build. When the agreement reports that another rank's build failed, a
  resume stops there, before `apply_dataloader_state`.
- A VLM config is refused before anything is built, and the entry point passes
  the config and its overrides through.

CI runs them in the `assembled-run-tests` job of
`.github/workflows/ci-example.yml`, for changes to this directory,
`kempnerforge/`, `pyproject.toml`, `uv.lock` or the workflow.
