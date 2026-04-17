# autoresearch-lite

Lightweight Karpathy-style autoresearch loop for CIFAR-10 CNN training on
Apple Silicon. An LLM iteratively proposes one focused modification to
`train.py`, the experiment runs, and improvements are kept while regressions
are reverted via `git reset`. Output is a `results.tsv` row per experiment.

## Run

```bash
uv sync
uv run python run_loop.py --num-experiments 10
```

Required env: `ANTHROPIC_API_KEY`.

## Files

- `train.py` — single-file CIFAR-10 CNN. The only file the LLM may modify.
- `program.md` — the LLM's instructions / "research org code".
- `run_loop.py` — the autoresearch driver loop.
- `nrr_integration.py` — Negative Result Repository integration (see below).
- `results.tsv` — append-only experiment log (Karpathy-compatible columns).
- `nrr_decisions.log` — one JSON record per NRR check.

## NRR integration

This loop is wired to the
[Negative Result Repository (NRR)](https://github.com/t46/negative-result-repository).
After every LLM proposal and before training, `NRR.check_proposal()` is called
with the proposal description and the diffed hyperparameter changes. The verdict
controls what happens next:

- `proceed` — run the experiment as usual.
- `caution` — run anyway; the warning is recorded in `nrr_decisions.log`.
- `avoid` — reject the proposal, send NRR's reason back to the LLM, and ask for
  a different direction. Up to `MAX_NRR_RETRIES` (default 3) retries; if all
  three are still rejected the experiment is skipped and an `NRR-skipped`
  `discard` row is written.

This converts NRR from post-hoc failure analysis into an in-loop guard rail.
With the seed dataset of 21 experiments, NRR's strongest pattern
(`AVOID increasing LEARNING_RATE from current value. All 4 attempts failed.`,
confidence 1.00) is the one most likely to fire — so the LLM no longer wastes
a 60-second training run re-discovering "LR up does not work here".

To turn the integration off:

```bash
uv run python run_loop.py --disable-nrr
```

## Integration design notes

- NRR is reloaded from `results.tsv` at the start of every experiment, so newly
  appended rows immediately influence the next decision.
- `extract_config_changes(old_code, new_code)` parses the top-of-file
  hyperparameter constants out of `train.py` to build the `config_changes` dict
  expected by `check_proposal()`. Architecture-class changes (new `nn.Module`
  subclasses, etc.) are flagged with an `ARCHITECTURE=modified` marker.
- The LLM is told *which* description was rejected and *why*, so it can avoid
  rephrasing the same idea on the retry.
