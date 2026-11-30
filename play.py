import argparse
import json
from pathlib import Path

import genesis as gs
import torch
from rsl_rl.runners import OnPolicyRunner

from go2_env import Go2Env


def main():
    parser = argparse.ArgumentParser(description="Play a saved Go2 walking policy in the Genesis viewer.")
    parser.add_argument("checkpoint", type=Path, help="Path to a training checkpoint, such as model_1000.pt")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of Go2s to display")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    config_path = args.checkpoint.with_name("cfgs.json")
    if not config_path.is_file():
        parser.error(f"Training configuration not found: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        configs = json.load(file)
    env_cfg = configs["env_cfg"]
    if env_cfg.get("task", "walking") != "walking":
        parser.error("Playback expects a Go2 walking checkpoint")

    gs.init(backend=gs.gpu, logging_level="warning")
    env = Go2Env(
        args.num_envs,
        env_cfg,
        configs["obs_cfg"],
        {"reward_scales": {}},
        configs["command_cfg"],
        show_viewer=True,
    )
    runner = OnPolicyRunner(env, configs["train_cfg"], device=env.device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)
    observations = env.get_observations()

    try:
        with torch.inference_mode():
            while env.scene.viewer.is_alive():
                observations, _, _, _ = env.step(policy(observations))
    except KeyboardInterrupt:
        pass
    except gs.GenesisException as error:
        if str(error) != "Viewer closed.":
            raise


if __name__ == "__main__":
    main()
