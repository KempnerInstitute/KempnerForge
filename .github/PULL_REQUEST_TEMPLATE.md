## Summary
<!-- Bullet points of what this PR does -->

## Testing
- [ ] `uv run ruff check .` passes
- [ ] `uv run ruff format --check .` passes
- [ ] `uv run pyright kempnerforge/` passes (0 errors)
- [ ] `uv run pytest tests/unit/ -v --timeout=60` passes
- [ ] If distributed code changed: `uv run torchrun --nproc_per_node=4 -m pytest tests/distributed/ -v`
- [ ] If training loop / parallelism / optimizers changed: `uv run pytest tests/e2e/ --e2e -v`

## Contribution terms
- [ ] I have read the [contribution terms](https://github.com/KempnerInstitute/KempnerForge/blob/main/CONTRIBUTING.md#contribution-terms) and this PR follows them

Closes #
