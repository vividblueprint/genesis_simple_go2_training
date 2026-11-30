# Go2 Genesis Workspace

Install the Python 3.12 environment from the workspace root.

```bash
uv sync --locked
```

Open the Go2 viewer.

```bash
uv run --locked go2_test_env.py
```

Run one PPO training iteration on the GPU with 16 environments.

```bash
uv run --locked train.py --num-envs 16 --max-iterations 1 --exp-name go2-smoke
```

Training prints the run directory. Reusing an experiment name creates a numbered
directory and preserves the earlier checkpoints.

Play a saved policy in the viewer. Keep the checkpoint next to its `cfgs.json`.

```bash
uv run --locked play.py logs/go2-smoke/model_0.pt
```

## Read the code

| File | Start here |
| --- | --- |
| `go2_env.py` | `step()` applies joint targets, advances physics, computes rewards, and resets finished environments. `get_observations()` builds the 45-value policy input. |
| `train.py` | `get_cfgs()` defines the robot and task settings. `main()` saves those settings to JSON and hands training to PPO. |
| `play.py` | Loads the saved settings and actor weights, then feeds the policy's actions back into the environment. |
