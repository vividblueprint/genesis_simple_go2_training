import math
from pathlib import Path

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat
from tensordict import TensorDict


URDF_DIR = Path(__file__).resolve().parent / "robot" / "urdf"


class Go2Env:
    """Batched Go2 velocity tracking with position-controlled joints."""

    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.device = gs.device
        self.cfg = env_cfg
        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_cfg = reward_cfg

        self.dt = 0.02
        self.episode_length_s = env_cfg["episode_length_s"]
        self.max_episode_length = math.ceil(self.episode_length_s / self.dt)
        self.command_interval = max(1, int(env_cfg["resampling_time_s"] / self.dt))

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False,
                max_collision_pairs=20,
                tolerance=1e-5,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(num_envs))),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(8.0, -8.0, 6.0),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=60,
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.URDF(file=str(URDF_DIR / "plane/plane.urdf"), fixed=True))
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=str(URDF_DIR / "go2/urdf/go2.urdf"),
                pos=env_cfg["base_init_pos"],
                quat=env_cfg["base_init_quat"],
                links_to_keep=env_cfg.get("links_to_keep", ()),
            )
        )
        self.scene.build(n_envs=num_envs, env_spacing=(1.5, 1.5), n_envs_per_row=math.isqrt(num_envs))

        floats = {"device": self.device, "dtype": gs.tc_float}
        joint_names = env_cfg["joint_names"]
        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(name).dofs_idx_local[0] for name in joint_names],
            device=self.device,
            dtype=gs.tc_int,
        )
        self.control_dof_idx, self.actions_dof_idx = self.motors_dof_idx.sort()
        self.robot.set_dofs_kp([env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][name] for name in joint_names], **floats
        )
        self.init_base_pos = torch.tensor(env_cfg["base_init_pos"], **floats)
        base_quat = torch.tensor(env_cfg["base_init_quat"], **floats)
        self.inv_base_init_quat = inv_quat(base_quat)
        # Genesis expects the floating base followed by the joints in simulator order.
        self.init_qpos = torch.cat((self.init_base_pos, base_quat, self.default_dof_pos[self.actions_dof_idx]))
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], **floats)
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)

        self.commands = torch.zeros((num_envs, command_cfg["num_commands"]), **floats)
        command_ranges = (command_cfg["lin_vel_x_range"], command_cfg["lin_vel_y_range"], command_cfg["ang_vel_range"])
        self.command_min, self.command_max = torch.tensor(command_ranges, **floats).unbind(dim=1)
        lin_scale, ang_scale = self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]
        self.commands_scale = torch.tensor([lin_scale, lin_scale, ang_scale], **floats)

        self.base_pos = torch.zeros((num_envs, 3), **floats)
        self.base_lin_vel = torch.zeros_like(self.base_pos)
        self.base_ang_vel = torch.zeros_like(self.base_pos)
        self.projected_gravity = torch.zeros_like(self.base_pos)
        self.actions = torch.zeros((num_envs, self.num_actions), **floats)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.rew_buf = torch.zeros(num_envs, **floats)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=gs.tc_int)

        self.reward_terms = {
            name: (scale * self.dt, getattr(self, f"_reward_{name}"))
            for name, scale in reward_cfg["reward_scales"].items()
        }
        self.episode_sums = {name: torch.zeros_like(self.rew_buf) for name in self.reward_terms}
        self.reset()

    def reset(self):
        all_envs = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        with torch.inference_mode():
            self._reset_envs(all_envs)
        return self.get_observations()

    def get_observations(self):
        # 3 angular velocity + 3 gravity + 3 commands + 12 positions + 12 velocities + 12 actions.
        observations = torch.cat(
            (
                self.base_ang_vel * self.obs_scales["ang_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.actions,
            ),
            dim=1,
        )
        return TensorDict({"policy": observations}, batch_size=[self.num_envs])

    def step(self, actions):
        clip = self.cfg["clip_actions"]
        self.actions = actions.clamp(-clip, clip)
        motor_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        targets = self.default_dof_pos + self.cfg["action_scale"] * motor_actions
        self.robot.control_dofs_position(targets[:, self.actions_dof_idx], self.control_dof_idx)
        self.scene.step()
        self.episode_length_buf += 1

        roll, pitch = self._read_state()
        solver_error = self.scene.rigid_solver.get_error_envs_mask()
        fallen = (roll.abs() > self.cfg["termination_if_roll_greater_than"]) | (
            pitch.abs() > self.cfg["termination_if_pitch_greater_than"]
        )
        failed = fallen | solver_error
        timeout = self.episode_length_buf >= self.max_episode_length
        done = timeout | failed

        self.rew_buf.zero_()
        for name, (weight, reward_fn) in self.reward_terms.items():
            reward = reward_fn() * weight
            reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0).masked_fill(solver_error, 0.0)
            self.rew_buf += reward
            self.episode_sums[name] += reward

        # PPO only bootstraps episodes that ended because of the time limit.
        self._resample_commands(self.episode_length_buf % self.command_interval == 0)
        extras = {
            "time_outs": (timeout & ~failed).to(dtype=gs.tc_float),
            "episode": self._reset_envs(done),
        }
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, done, extras

    def _read_state(self):
        self.base_pos = self.robot.get_pos()
        base_quat = self.robot.get_quat()
        world_to_body = inv_quat(base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), world_to_body)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), world_to_body)
        self.projected_gravity = transform_by_quat(self.global_gravity, world_to_body)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)

        relative_quat = transform_quat_by_quat(self.inv_base_init_quat, base_quat)
        roll, pitch, _ = quat_to_xyz(relative_quat, rpy=True, degrees=True).unbind(dim=1)
        return roll, pitch

    def _reset_envs(self, done):
        self.robot.set_qpos(self.init_qpos, envs_idx=done, zero_velocity=True)
        mask = done[:, None]
        for state, initial_value in (
            (self.base_pos, self.init_base_pos),
            (self.projected_gravity, self.init_projected_gravity),
            (self.dof_pos, self.default_dof_pos),
        ):
            torch.where(mask, initial_value, state, out=state)

        for state in (self.base_lin_vel, self.base_ang_vel, self.dof_vel, self.actions, self.last_actions):
            state.masked_fill_(mask, 0.0)
        self.episode_length_buf.masked_fill_(done, 0)
        self._resample_commands(done)

        count = done.sum().clamp_min(1)
        episode = {}
        for name, total in self.episode_sums.items():
            episode[f"rew_{name}"] = total.masked_fill(~done, 0.0).sum() / count / self.episode_length_s
            total.masked_fill_(done, 0.0)
        return episode

    def _resample_commands(self, mask):
        commands = self.command_min + (self.command_max - self.command_min) * torch.rand_like(self.commands)
        torch.where(mask[:, None], commands, self.commands, out=self.commands)

    def _reward_tracking_lin_vel(self):
        error = (self.commands[:, :2] - self.base_lin_vel[:, :2]).square().sum(dim=1)
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        error = (self.commands[:, 2] - self.base_ang_vel[:, 2]).square()
        return torch.exp(-error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return self.base_lin_vel[:, 2].square()

    def _reward_base_height(self):
        return (self.base_pos[:, 2] - self.reward_cfg["base_height_target"]).square()

    def _reward_action_rate(self):
        return (self.last_actions - self.actions).square().sum(dim=1)

    def _reward_similar_to_default(self):
        return (self.dof_pos - self.default_dof_pos).abs().sum(dim=1)
