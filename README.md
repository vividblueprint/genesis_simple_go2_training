# Go2 Genesis Workspace

Install the Python 3.12 environment from the workspace root.

```bash
uv sync --locked
```

Open the Go2 viewer.

```bash
uv run --locked test_genesis.py
```

Run one PPO training iteration on the GPU with 16 environments.

```bash
uv run --locked go2_train.py --num-envs 16 --max-iterations 1 --exp-name go2-smoke
```

Training appends a number to the log directory when an experiment name is reused,
so previous checkpoints stay available.

Play a saved policy in the viewer. Keep the checkpoint next to its `cfgs.json`.

```bash
uv run --locked play.py logs/go2-smoke/model_0.pt
```
