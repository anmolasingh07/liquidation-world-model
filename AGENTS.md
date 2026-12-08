# AGENTS.md

Project: liquidation-world-model. A world model (Ha & Schmidhuber style) for
optimal liquidation, benchmarked against the Almgren-Chriss closed form.

Rules for every session:
- CONTRACT.md in the repo root is the source of truth for all interfaces.
  Never change an interface in CONTRACT.md without saying so in your PR title.
- Work only in the files your task names. Work on your own branch, open a PR.
- Python 3.12, numpy, torch, cma, pandas, pyarrow, matplotlib, pytest.
- Every module ships with pytest tests. Fix random seeds everywhere.
- Must run on a MacBook Air (CPU or torch "mps"). No CUDA assumptions.
- Tests: run `pytest` and make sure it passes before opening a PR.
