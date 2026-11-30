import argparse
import json
from itertools import count
from pathlib import Path

import genesis as gs
from rsl_rl.runners import OnPolicyRunner

from go2_env import Go2Env


def get_train_cfg(exp_name):
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["policy"],
        },
        "num_steps_per_env": 24,
        "save_interval": 100,
        "run_name": exp_name,
        "logger": "tensorboard",
    }


def get_cfgs():
    # Insertion order is the policy's joint order: FR, FL, RR, RL.
    joint_angles = {
        "FR_hip_joint": 0.0,
        "FR_thigh_joint": 0.8,
        "FR_calf_joint": -1.5,
        "FL_hip_joint": 0.0,
        "FL_thigh_joint": 0.8,
        "FL_calf_joint": -1.5,
        "RR_hip_joint": 0.0,
        "RR_thigh_joint": 1.0,
        "RR_calf_joint": -1.5,
        "RL_hip_joint": 0.0,
        "RL_thigh_joint": 1.0,
        "RL_calf_joint": -1.5,
    }
    env_cfg = {
        "num_actions": len(joint_angles),
        "default_joint_angles": joint_angles,
        "joint_names": list(joint_angles),
        "kp": 20.0,
        "kd": 0.5,
        "termination_if_roll_greater_than": 10,
        "termination_if_pitch_greater_than": 10,
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }
    obs_cfg = {
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.3,
        "reward_scales": {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.2,
            "lin_vel_z": -1.0,
            "base_height": -50.0,
            "action_rate": -0.005,
            "similar_to_default": -0.1,
        },
    }
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [0.5, 0.5],
        "lin_vel_y_range": [0, 0],
        "ang_vel_range": [0, 0],
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser(description="Train a Go2 walking policy with PPO.")
    parser.add_argument("-e", "--exp-name", default="go2-walking", help="Experiment name under logs/")
    parser.add_argument("-b", "--num-envs", type=int, default=4, help="Number of parallel environments")
    parser.add_argument("--max-iterations", type=int, default=101, help="Number of learning iterations")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument(
        "--viz", nargs="?", const="true", default="false", type=str.lower,
        choices=("true", "false"), help="Open the viewer during training",
    )
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")

    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)
    gs.init(backend=gs.gpu, logging_level="warning", seed=args.seed, performance_mode=True)
    env = Go2Env(args.num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=args.viz == "true")

    run_dir = Path(f"logs/{args.exp_name}")
    log_dir = run_dir
    for suffix in count(2):
        try:
            log_dir.mkdir(parents=True)
            break
        except FileExistsError:
            log_dir = run_dir.with_name(f"{run_dir.name}-{suffix}")

    configs = {
        "env_cfg": env_cfg,
        "obs_cfg": obs_cfg,
        "reward_cfg": reward_cfg,
        "command_cfg": command_cfg,
        "train_cfg": train_cfg,
    }
    with (log_dir / "cfgs.json").open("w", encoding="utf-8") as file:
        json.dump(configs, file, indent=2)
        file.write("\n")

    print(f"Saving checkpoints and logs to {log_dir}")
    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=env.device)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
