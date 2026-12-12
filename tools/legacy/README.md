# Legacy one-time scripts

These scripts changed files in place while a milestone was being built. Their
changes are already part of `main`, so a normal checkout never needs them.
They stay in the repository so the history of each milestone can be replayed.

| Script | Milestone | What it did |
|---|---|---|
| `patch_train_lk08.py` | LK-08 | Added `--no-register` and `--output-dir` to `src/model/train.py` so CI can train without registering. |
| `apply_lk11.py` | LK-11 | Patched the LK-10 `docker-compose.yaml` with the Prometheus, Grafana and metrics-proxy services. |

Both scripts refuse to run when the target is already patched or when the
expected starting state is missing.
