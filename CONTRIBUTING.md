# Contributing to KempnerForge

## Environment Setup

### Prerequisites

- Python >= 3.12
- CUDA-capable GPU (for integration/distributed/e2e tests)
- [uv](https://docs.astral.sh/uv/) package manager

Install uv if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Clone and Install

```bash
git clone git@github.com:KempnerInstitute/KempnerForge.git
cd KempnerForge

# Install all dependencies (creates .venv automatically)
uv sync
```

### Verify Your Setup

Run the checks CI runs on a PR that changes code:

```bash
# Lint + format + type check
uv run ruff check .
uv run ruff format --check .
uv run pyright kempnerforge/

# Unit tests (no GPU needed)
uv run pytest tests/unit/ -v --timeout=60
```

If all four pass, your environment is ready.

### GPU Access on SLURM Clusters

Unit tests run on CPU. Integration, distributed, and e2e tests require GPUs via SLURM.

```bash
# Interactive allocation — 1 node, 4 GPUs (for integration + distributed tests)
salloc --partition=<partition-name> --account=<account-name> \
  --nodes=1 --gpus-per-node=4 --cpus-per-task=16 --mem=256G --time=2:00:00

# Once allocated, run GPU tests inside the allocation:

# Integration tests (1 GPU)
srun --ntasks=1 --gpus-per-node=1 uv run pytest tests/integration/ -v

# Distributed tests (4 GPUs, via torchrun)
uv run torchrun --nproc_per_node=4 -m pytest tests/distributed/ -v

# E2E tests (4 GPUs, opt-in)
uv run pytest tests/e2e/ --e2e -v
```

## Contribution Terms

By submitting a contribution, you confirm that you have not knowingly introduced a bug or vulnerability into it without disclosing it, for any purpose, including research or the evaluation of human or automated reviewers. Known limitations are welcome when the pull request states them. If you want to study our review process, contact the maintainers before you submit anything. A contribution that breaks this is reverted, and its author may be blocked from the project and reported to their institution.

Maintainers may take over a pull request: push changes to its branch or carry it into a new pull request, modify it further, and then merge or close it.

## Contribution Workflow

### Step 1: Open an Issue

Every change starts with an issue. Open one on GitHub before writing code.

**Bug report — include:**
- What happened vs. what you expected
- Steps to reproduce (config file, command, error traceback)
- Environment: GPU type, node count, PyTorch version (`python -c "import torch; print(torch.__version__)"`)

**Feature request — include:**
- What the feature does and why it's needed
- Which config sections or modules it touches
- Whether it's backward compatible (existing configs should keep working)

**Example issue body (feature):**

```
Add WSD sqrt cooldown variant.

Currently `wsd_decay_type` supports cosine and linear. Sqrt cooldown
(lr * sqrt(1 - progress)) gives a gentler ramp-down useful for
long-context fine-tuning.

Touches: `kempnerforge/training/scheduler.py`, `kempnerforge/config/scheduler.py`.
Backward compatible — new option, existing configs unchanged.
```

### Step 2: Create a Branch

```bash
git checkout -b <category>/<short-description> main
```

Branch naming convention:

| Prefix | Use |
|--------|-----|
| `feat/` | New feature |
| `fix/` | Bug fix |
| `refactor/` | Code cleanup, no behavior change |
| `test/` | Adding or fixing tests |
| `docs/` | Documentation only |
| `bench` | Benchmarking code |

Examples: `feat/context-parallelism`, `fix/checkpoint-resume-rank0`, `refactor/cleanup-eval-registry`.

### Step 3: Make Changes and Test

Write your code. Write tests. Then run the pre-push checklist:

```bash
# 1. Format (auto-fix)
uv run ruff format .

# 2. Lint (auto-fix what it can)
uv run ruff check --fix .

# 3. Type check
uv run pyright kempnerforge/

# 4. Unit tests
uv run pytest tests/unit/ -v --timeout=60

# 5. If you changed distributed code, also run:
uv run torchrun --nproc_per_node=4 -m pytest tests/distributed/ -v

# 6. If you changed the training loop, optimizers, or parallelism, also run:
uv run pytest tests/e2e/ --e2e -v
```

### Step 4: Commit and Push

```bash
git add <files>
git commit -m "Add WSD sqrt cooldown scheduler variant"
git push -u origin feat/wsd-sqrt-cooldown
```

Commit message style:
- Imperative mood: "Add", "Fix", "Remove", "Update" (not "Added", "Fixes")
- Short first line (under 72 characters)
- Body for context if needed, but keep it brief

### Step 5: Open a Pull Request

Open a PR on GitHub targeting `main`. Use this structure:

```markdown
## Summary
- Add `sqrt` option to `scheduler.wsd_decay_type`
- Implement sqrt cooldown curve in `build_wsd_scheduler()`
- Add unit tests for the new decay curve

## Testing
- [ ] `uv run ruff check` passes
- [ ] `uv run ruff format --check` passes
- [ ] `uv run pyright kempnerforge/` passes
- [ ] `uv run pytest tests/unit/ -v` passes (N tests, 0 failures)
- [ ] `uv run pytest tests/e2e/ --e2e -v` passes (if applicable)
- [ ] Tested on N GPUs with config: `configs/train/debug.toml --scheduler.wsd_decay_type=sqrt`

## Contribution terms
- [ ] I have read the contribution terms and this PR follows them

Closes #42
```

Include `Closes #N` to auto-close the issue on merge.

**PR guidelines:**
- Keep PRs focused. One feature or fix per PR.
- If your change is large, break it into smaller PRs that each leave the codebase in a working state.
- Respond to review comments. Push follow-up commits (don't force-push during review).
- Leave `CHANGELOG.md` alone: open PRs that each add an entry there conflict with one another. Put every user-visible change and behavior note in the PR's Summary instead. Each release's section of `CHANGELOG.md` is written when the release is cut, from GitHub's generated release notes, which group the merged PRs by label (`.github/release.yml`), and from those Summaries.

## Code Style

- **Formatter/linter:** ruff, 100-character line length, Python 3.12 target.
- **Naming:** `snake_case` everywhere. Module names match their primary class/function.
- **Imports:** sorted by ruff (`isort` rules). `kempnerforge` is first-party.
- **Type annotations:** used throughout. Pyright runs in CI with zero errors — keep it that way.
- **Comments:** none in source beyond what the code needs to work: shebang, coding declaration, `#SBATCH`, `# type:`, `# noqa:`, `# pyright:`, `# ruff:`, `# fmt:`, `# pragma: no cover`. Put it in a docstring or in `docs/`, or let naming and structure carry it.
- **Docstrings:** document the public interface: contract, parameters, return value, exceptions, externally relevant behavior. Not a home for implementation narration, and not needed on an obvious method.

```bash
# Auto-fix lint issues
uv run ruff check --fix .

# Auto-format
uv run ruff format .

# Type check (must be zero errors)
uv run pyright kempnerforge/
```

## CI Pipeline

CI runs on every push to `main` and every PR. Every job that runs must pass before merge.

| Job | What it checks | Runs on |
|-----|----------------|---------|
| `lint` | `ruff check` + `ruff format --check` + `pyright` | Every push/PR |
| `unit-tests` | `pytest tests/unit/ -v --timeout=60` on Python 3.12 and 3.14 with `uv.lock`, and on Python 3.12 with every runtime dependency at its lower bound in `pyproject.toml` (the `unit-tests (dependency floors)` leg, which first checks that each one is installed at exactly that bound) | Manual dispatch, and pushes/PRs that change a file outside `docs/`, `examples/`, `.claude-plugin/`, `plugins/`, `benchmarks/` and the repository files the workflow's `changes` job lists (such as `README.md`, `CONTRIBUTING.md` and `codebase-map.json`). When every changed file is in that set and one of them is `README.md`, `CONTRIBUTING.md`, a `.md`, `.py` or `.sh` file under `docs/`, `examples/` or `plugins/`, a `.toml` file under `examples/`, or a `.json` file in `.claude-plugin/` or under `plugins/`, the `unit-tests (doc pages)` job runs just the tests that read those files |
| `integration-cpu` | `pytest tests/integration/ -m "not slow"` on a CPU runner, so the integration tests that need a GPU skip | Manual dispatch |
| `<example>-tests` | `examples/<example>/tests` in one pytest session, manual-only tiers excluded | Pushes/PRs touching `examples/<example>/`, `kempnerforge/`, `pyproject.toml`, `uv.lock` or the workflow |

Every job runs on a CPU runner. No workflow runs the GPU tiers (`tests/distributed/`, `tests/e2e/` and `tests/smoke/`) or the integration tests that need a GPU, so run the ones your change affects on GPUs yourself (see GPU Access on SLURM Clusters and Step 3). The Codecov report and the coverage badge in `README.md` count the unit tests alone.

The most common CI failure is `ruff format --check`. Run `uv run ruff format --check .` locally before pushing.

## Testing

### Test Organization

| Directory | GPU? | When to run | What it covers |
|-----------|------|-------------|----------------|
| `tests/unit/` | No | Always | Config validation, model shapes, data pipeline logic, scheduler curves |
| `tests/integration/` | 1 GPU | GPU changes | Checkpoint round-trips, compiled model, single train step |
| `tests/distributed/` | 4 GPUs | Parallelism changes | FSDP, TP, EP, multi-GPU correctness |
| `tests/e2e/` | 4 GPUs | Training loop changes | Full training runs as subprocesses |
| `tests/smoke/` | 4 GPUs | Major changes | Parallelism config matrix |

### Writing Tests

**Unit tests** must run on CPU without a GPU. Use shared fixtures from `tests/conftest.py`:

```python
import pytest
import torch
from kempnerforge.config.schema import ModelConfig

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Available fixtures from conftest.py:
#   tiny_model_config  — ModelConfig(dim=64, n_layers=2, n_heads=2, ...)
#   small_model_config — ModelConfig(dim=128, n_layers=4, n_heads=4, ...)
#   tiny_job_config    — Full JobConfig with tiny model, 10 steps
#   device             — cuda if available, else cpu
#   random_batch       — dict with input_ids and labels tensors
#   mmap_data_dir      — temp dir with small .npy token files


class TestMyFeature:
    def test_output_shape(self, tiny_model_config):
        model = build_something(tiny_model_config)
        out = model(torch.randn(2, 32, 64))
        assert out.shape == (2, 32, 64)

    def test_default_config_value(self):
        m = ModelConfig()
        assert m.my_new_field == 0  # disabled by default

    def test_rejects_invalid_config(self):
        with pytest.raises(ValueError, match="must be positive"):
            ModelConfig(my_new_field=-1)
```

**Test patterns:**
- Group related tests in a class (e.g., `TestRMSNorm`, `TestSigmoidRouter`).
- Test the happy path, edge cases, and invalid inputs.
- Every config field with constraints needs both a default-value test and a rejection test.
- Use `pytest.raises(ValueError, match="...")` with a match pattern for validation tests.

**Multi-process tests** run real collectives on CPU ranks over gloo. Use `tests/gloo_ranks.py`: `spawn(fn, world, *args)` starts `fn(rank, world, port, *args)` on every rank, and the rank does its work inside `with gloo_group(rank, world, port):`. The test process holds the rendezvous port open until the ranks finish, and a rank leaves the group only once every rank has finished its block (a block that raises leaves at once). The wait to leave gives up after 45 s, or the `timeout` given to `gloo_group`, and names the ranks still in their block. Leaving tears the group down, so finish background collectives, such as an async save's, before the block returns. Never pick a free port and release it for the ranks to bind later: another process can take it in between. To time one part of the ranks' work, such as a save, without counting their start-up and exit, use `run_to_outcomes`. Starting the ranks takes seconds, far longer than a small model's work, and under `--timeout=60` a fixture's spawns count against the first test that uses it, so start each test's ranks once. A rank may join, leave and join again; when the ranks do not all join the same groups, as when two save before four resume, give each `gloo_group` a `name`. A named group is keyed by its name and the count of the process's joins under that name, so ranks that skip a named group still meet the others in the next one, and the ranks that joined a name may join it again.

### Running Specific Tests

```bash
# By keyword
uv run pytest tests/unit/ -k "test_output_shape"

# By file
uv run pytest tests/unit/test_model.py -v

# By class
uv run pytest tests/unit/test_config.py::TestModelConfig -v

# By specific test
uv run pytest tests/unit/test_router.py::TestSigmoidTopKRouter::test_bias_adjustment -v
```

## Project Structure

```
kempnerforge/
  config/        — One dataclass per domain (model.py, training.py, distributed.py, ...)
                   schema.py re-exports all config classes for backward compat
                   registry.py — component registry for models, optimizers, schedulers, losses
                   loader.py — TOML parsing + CLI override merging
                   job.py — top-level JobConfig with cross-section validation
  model/         — Transformer blocks, attention, MLP, MoE, routers, norms, RoPE, embeddings
  distributed/   — DeviceMesh, FSDP2, tensor/expert/pipeline parallelism, FP8
  data/          — MemoryMappedDataset, MixtureDataset, StatefulDataLoader, samplers
  training/      — Optimizers, loss functions, LR schedulers, gradient utils, training hooks
  checkpoint/    — DCP-based distributed checkpointing with sync/async save
  resilience/    — SLURM signal handling, NaN detection, GPU/NCCL health checks
  metrics/       — MetricsTracker, MFU, WandB/TensorBoard backends, rank-aware logger
  profiling/     — torch.profiler integration
configs/
  model/         — Model size presets (llama_7b.toml, ...)
  train/         — Training configs (debug.toml, 7b.toml, moe_24gpu.toml, ...)
scripts/
  train.py       — Main training entry point
  slurm/         — SLURM launch scripts (singlenode.sh, multinode.sh, interactive.sh)
tests/
  unit/          — No GPU required
  integration/   — Single GPU
  distributed/   — Multi-GPU via torchrun
  e2e/           — Opt-in full training runs (--e2e)
  smoke/         — Parallelism config matrix (--smoke)
  conftest.py    — Shared fixtures (tiny configs, data helpers)
```

## Where to Contribute

- **Examples (`examples/<name>/`) are the place for most new work:** an experiment's configs, its own `train.py`, data-preparation and conversion scripts, evaluation, and any custom components it registers through the config's `plugins` list, as long as a config field selects them by name; the enum-backed selectors (the scheduler name, the model norm and activation) accept a registered name as well as their built-in values. Keep each example self-contained, with its own README and tests.
- **Core (`kempnerforge/`) takes only general building blocks that any model can use:** an optimizer, a scheduler, a norm, router or MLP, a parallelism axis, or a general model option. A new building block enters through the registry or a general config field, and every code change in core, bug fixes included, comes with tests. Core contains no reference to `examples/`; example modules reach it only through the `plugins` list the config names. Anything that goes into core needs a PR labeled `core`, and it is merged only after the KempnerForge team approves it.
- **When in doubt, start in an example.** Move something into core once a second, unrelated use needs it.

## Adding a New Feature

### New config field

1. Add the field to the appropriate dataclass in `kempnerforge/config/` (e.g., `model.py`, `training.py`).
2. **Default must preserve existing behavior.** Use `0`, `False`, `"none"`, or equivalent so existing configs keep working without changes.
3. Add validation in `__post_init__` if the field has constraints.
4. If it needs to be in `schema.py` re-exports, add it there.
5. Add unit tests in `tests/unit/test_config.py`: default value, valid values, rejection of invalid values.
6. Cross-section validation goes in `kempnerforge/config/job.py`: `JobConfig.__post_init__` runs when the config loads (e.g., the video and VLM packing checks), and `JobConfig.validate(world_size)` runs at launch, once the world size is known (e.g., "MoE + PP is not supported").

### New model component

1. Create a module in `kempnerforge/model/` or add to an existing one.
2. If it's a swappable component (like a router or norm variant), register it:
   ```python
   from kempnerforge.config.registry import registry
   registry.register("router", "my_router", _build_my_router)
   ```
3. Wire it up via config — a string field selects the registered builder (e.g., `router = "sigmoid_topk"` under `[model.moe]`).
4. Add unit tests for shapes, dtypes, edge cases, and backward/gradient flow.
5. If it changes distributed behavior, add distributed tests.

### New optimizer or scheduler

1. Implement in `kempnerforge/training/optimizer.py` or `scheduler.py`.
2. Register via the registry.
3. Add the name to the config validation.
4. Unit test the optimizer step and scheduler curve shape.
5. Add an E2E test that trains for a few steps and verifies loss descent.

### New parallelism mode

1. Implement in `kempnerforge/distributed/`.
2. Add config fields in `kempnerforge/config/distributed.py`.
3. Update `validate_world_size()` if it adds a new mesh dimension.
4. Respect the parallelism application order — wrong order causes silent correctness bugs:
   1. **Float8 Training**: converts `nn.Linear` to `Float8Linear` (excludes experts/router), which the TP plan then gives torchao's float8 styles
   2. **Tensor Parallelism**: must see the blocks before AC wraps them
   3. **Expert Parallelism**: partitions MoE experts across EP group
   4. **Activation Checkpointing**: wraps blocks in `CheckpointWrapper`
   5. **FSDP2**: shards everything (uses float8 all-gather when FP8 is enabled without TP)
5. Add distributed tests with `torchrun --nproc_per_node=4`.
6. Add an E2E test with the new parallelism configuration.

### New TOML config preset

If your feature needs a new training configuration (e.g., a new parallelism combination at a specific GPU count):

1. Add the TOML file in `configs/train/`.
2. Name it descriptively: `<model>_<gpus>_<parallelism>.toml` (e.g., `7b_16gpu_tp4.toml`).
3. Add it to the "Available configs" table in `README.md`.

### New training hook

Hooks extend the training loop without modifying it:

```python
from kempnerforge.training.hooks import TrainingHook, StepContext

class MyHook(TrainingHook):
    def on_step_end(self, ctx: StepContext) -> None:
        # ctx has: step, loss, grad_norm, lr, tokens_seen, model, optimizer
        if ctx.step % 100 == 0:
            do_something(ctx.model)
```

Available hook points: `on_train_begin`, `on_step_end`, `on_nan_step`, `on_eval_end`, `on_checkpoint_save`, `on_train_end`.

## Configuration System

All behavior is controlled by typed dataclasses. Configs layer: **defaults -> TOML file -> CLI overrides**.

```bash
# CLI overrides use --section.key=value
uv run python scripts/train.py configs/train/debug.toml \
  --model.dim=512 --train.max_steps=100 --optimizer.lr=1e-4
```

Config rules:
- New fields must default to disabled/off so existing configs keep working.
- Validate in `__post_init__` — fail fast with a clear `ValueError`.
- Cross-section validation goes in `JobConfig.__post_init__`, which runs when the config loads (e.g., the video and VLM packing checks), or in `JobConfig.validate(world_size)`, which runs at launch (e.g., "EP requires MoE").

## Writing Docs

Documentation lives in `docs/` and is built with Sphinx. It deploys to GitHub Pages
automatically on every push to `main` — PRs only build the site (no deploy) to catch
warnings before merge.

### Build locally

```bash
# One-time: install docs deps into .venv
uv sync --group docs

# One-shot HTML build (same command CI runs)
uv run make -C docs html

# Strict build (fail on any warning — matches CI)
uv run make -C docs strict

# Live-reload server while writing pages (browser at http://127.0.0.1:8000)
uv run make -C docs live

# Clean build artifacts (also removes auto-generated API stubs)
uv run make -C docs clean
```

Output lands in `docs/_build/html/index.html`. Both `_build/` and the
`docs/api/generated/` stub tree are gitignored.

### Where pages live

| Path | What goes here |
|------|----------------|
| `docs/index.md` | Landing page and top-level toctree |
| `docs/api/index.md` | API reference root — `autosummary` auto-generates per-module pages |
| `docs/<topic>/` | Narrative guides (architecture, training, distributed, MoE, checkpointing, ...) |
| `docs/_static/` | CSS/images referenced by the site |
| `docs/conf.py` | Sphinx configuration (theme, extensions, intersphinx mapping) |

To add a new narrative page, drop a `.md` file under `docs/` and reference it from the
`toctree` in `docs/index.md` (or from a section-specific index page).

### Style conventions

- **Markdown by default.** Use MyST flavored markdown (`.md`). Only fall back to `.rst`
  when you need a docutils feature MyST doesn't cover.
- **Use fenced directives** for admonitions and toctrees:
  ````markdown
  ```{note}
  Body of the note.
  ```
  ````
- **Cross-reference code** with `` {py:class}`kempnerforge.model.transformer.Transformer` ``
  (or `func`, `meth`, `mod`). Let intersphinx handle PyTorch links — e.g.
  `` {py:class}`torch.Tensor` ``.
- **Docstrings use Google style** (`Args:` / `Returns:` / `Raises:`). Napoleon converts
  them to RST at build time.
- **Strict build matters.** CI runs `sphinx-build -W`, so unresolved references and
  malformed docstrings fail the build. Fix them at the source rather than silencing.

### Adding a new top-level module to the API reference

`autosummary` picks up everything listed in `docs/api/index.md`. When you add a new
top-level subpackage under `kempnerforge/`, add its dotted name to that list and run a
local strict build to confirm it renders.

## Logging

Use the rank-aware logger in all library code:

```python
from kempnerforge.metrics.logger import get_logger
logger = get_logger(__name__)

logger.info("Training started")  # Only prints on rank 0
```

Never use `print()`. The logger suppresses output on non-zero ranks to avoid duplicated lines in distributed runs.

## Dependencies

```bash
# Add a runtime dependency
uv add <package>

# Add a dev-only dependency
uv add --group dev <package>
```

Always use `uv`, never pip, conda, or venv. PyTorch is pinned to the CUDA 13.0 index in `pyproject.toml`.

Every runtime dependency needs a lower bound (`uv add` writes one at the version it resolves), and every library `kempnerforge` imports must be declared, even one another dependency already installs; `tests/unit/test_check_dependency_floors.py` checks both. The `unit-tests (dependency floors)` CI leg installs each runtime dependency at its lower bound and runs the unit tests, so a bound must be a version the code works with. Its install takes the lowest version the other requirements allow, which is newer than a bound set below that, so the leg first runs `scripts/check_dependency_floors.py`: it fails, naming each one, when a dependency in `[project].dependencies` or the `video` extra is installed at a version other than its lower bound, is missing, or declares no inclusive lower bound (`>=`, `~=` or `==`). Raise such a bound to the version the leg installed, and lower a bound only after that leg passes with it. The install takes only releases uploaded before the cutoff date it passes to `--exclude-newer`, so the packages no bound fixes stay the same from run to run. A bound, or a new dependency, whose release is newer than the cutoff does not resolve there: move the date in `.github/workflows/ci.yml` forward in the same PR, to a time already past at which the leg passes, as a UTC timestamp.

The build backend is pinned too. `[build-system]` asks for hatchling with no bound, and `uv.lock` does not lock what a build installs, so `[tool.uv] build-constraint-dependencies` in `pyproject.toml` pins hatchling, each package it needs, and `editables`, which hatchling installs for an editable build such as `uv sync`, each to one version. `uv sync`, and `uv pip install -e .` run from the repository root, build KempnerForge with those versions, in every CI job and locally, so a new release of any of them changes no build until a PR moves the pins. To move them, set the list to what `printf 'hatchling\neditables\n' | uv pip compile --no-header --no-annotate -` prints, then run `uv lock`, which copies the list into `uv.lock`. The floor leg's `--exclude-newer` cutoff applies to its build too, so a pin on a release uploaded after the cutoff fails that leg's install: move the date forward in the same PR, as for a bound.

## Quick Reference

```bash
# Setup
uv sync

# Pre-push checklist (run all before every push)
uv run ruff format .
uv run ruff check .
uv run pyright kempnerforge/
uv run pytest tests/unit/ -v --timeout=60

# GPU tests (inside a SLURM allocation)
uv run pytest tests/integration/ -v
uv run torchrun --nproc_per_node=4 -m pytest tests/distributed/ -v
uv run pytest tests/e2e/ --e2e -v

# Run a single test
uv run pytest tests/unit/test_model.py::TestRMSNorm::test_output_shape -v

# Debug training run
uv run python scripts/train.py configs/train/debug.toml

# Multi-GPU training (its own checkpoint dir, so it does not resume the debug run)
uv run torchrun --nproc_per_node=4 scripts/train.py configs/train/debug.toml \
    --checkpoint.dir=checkpoints/debug_4gpu
```

## Common Pitfalls

| Mistake | Why it breaks | Fix |
|---------|---------------|-----|
| Skip `ruff format --check` | CI format check fails even when lint passes | Run `uv run ruff format` before pushing |
| GPU-dependent unit test | CI unit tests run on CPU-only runners | Use `DEVICE = torch.device("cuda" if ... else "cpu")` |
| Wrong parallelism order | Silent numerical correctness bugs | Follow the 5-step order: FP8 -> TP -> EP -> AC -> FSDP |
| `print()` in library code | Duplicated output on every rank | Use `get_logger(__name__)` |
| New config without validation | Invalid values accepted silently | Add `__post_init__` check + rejection test |
| New config with breaking default | Existing configs break | Default to disabled (`0`, `False`, `"none"`) |
| Modifying `train.py` for extensibility | Couples experiment code to the training loop | Use `TrainingHook` subclass instead |
