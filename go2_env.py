import math
from pathlib import Path

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat
from tensordict import TensorDict


URDF_DIR = Path(__file__).resolve().parent / "robot" / "urdf"


class Go2Env:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device
        self.cfg = env_cfg
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg
        self.obs_scales = obs_cfg["obs_scales"]
        self.simulate_action_latency = env_cfg["simulate_action_latency"]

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
            )
        )
        self.scene.build(n_envs=num_envs, env_spacing=(1.5, 1.5), n_envs_per_row=math.isqrt(num_envs))

        float_options = {"device": self.device, "dtype": gs.tc_float}
        joint_names = env_cfg["joint_names"]
        joint_angles = env_cfg["default_joint_angles"]
        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(name).dofs_idx_local[0] for name in joint_names],
            device=self.device,
            dtype=gs.tc_int,
        )
        self.control_dof_idx, self.actions_dof_idx = self.motors_dof_idx.sort()
        self.robot.set_dofs_kp([env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        self.default_dof_pos = torch.tensor([joint_angles[name] for name in joint_names], **float_options)
        self.init_base_pos = torch.tensor(env_cfg["base_init_pos"], **float_options)
        self.init_base_quat = torch.tensor(env_cfg["base_init_quat"], **float_options)
        self.inv_base_init_quat = inv_quat(self.init_base_quat)
        # The floating base is followed by the hinge angles in URDF order.
        self.init_qpos = torch.cat(
            (self.init_base_pos, self.init_base_quat, self.default_dof_pos[self.actions_dof_idx])
        )
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], **float_options)
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)

        self.commands = torch.zeros((num_envs, self.num_commands), **float_options)
        limits = torch.tensor(
            [command_cfg[key] for key in ("lin_vel_x_range", "lin_vel_y_range", "ang_vel_range")],
            **float_options,
        )
        self.command_min, self.command_max = limits.unbind(dim=1)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            **float_options,
        )

        self.base_pos = torch.zeros((num_envs, 3), **float_options)
        self.base_quat = torch.zeros((num_envs, 4), **float_options)
        self.base_euler = torch.zeros_like(self.base_pos)
        self.base_lin_vel = torch.zeros_like(self.base_pos)
        self.base_ang_vel = torch.zeros_like(self.base_pos)
        self.projected_gravity = torch.zeros_like(self.base_pos)
        self.actions = torch.zeros((num_envs, self.num_actions), **float_options)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.rew_buf = torch.zeros(num_envs, **float_options)
        self.reset_buf = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=self.device, dtype=gs.tc_int)

        self.reward_scales = {name: scale * self.dt for name, scale in reward_cfg["reward_scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {name: torch.zeros_like(self.rew_buf) for name in self.reward_scales}
        self.extras = {}
        self.reset()

    def reset(self):
        self.reset_buf.fill_(True)
        self._reset_idx(self.reset_buf)
        self._update_observation()
        return self.get_observations()

    def _reset_idx(self, env_mask):
        self.robot.set_qpos(self.init_qpos, envs_idx=env_mask, zero_velocity=True)

        mask = env_mask[:, None]
        for state, initial_value in (
            (self.base_pos, self.init_base_pos),
            (self.base_quat, self.init_base_quat),
            (self.projected_gravity, self.init_projected_gravity),
            (self.dof_pos, self.default_dof_pos),
        ):
            torch.where(mask, initial_value, state, out=state)

        for state in (
            self.base_euler, self.base_lin_vel, self.base_ang_vel,
            self.dof_vel, self.actions, self.last_actions,
        ):
            state.masked_fill_(mask, 0.0)
        self.episode_length_buf.masked_fill_(env_mask, 0)

        count = env_mask.sum().clamp_min(1)
        episode = {}
        for name, total in self.episode_sums.items():
            episode[f"rew_{name}"] = total.masked_fill(~env_mask, 0.0).sum() / count / self.episode_length_s
            total.masked_fill_(env_mask, 0.0)
        self.extras["episode"] = episode
        self._resample_commands(env_mask)

    def _resample_commands(self, env_mask):
        commands = self.command_min + (self.command_max - self.command_min) * torch.rand_like(self.commands)
        torch.where(env_mask[:, None], commands, self.commands, out=self.commands)

    def _update_observation(self):
        self.obs_buf = torch.cat(
            (
                self.base_ang_vel * self.obs_scales["ang_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.actions,
            ),
            dim=-1,
        )

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf}, batch_size=[self.num_envs])

    def step(self, actions):
        clip = self.env_cfg["clip_actions"]
        self.actions = actions.clamp(-clip, clip)
        motor_actions = self.last_actions if self.simulate_action_latency else self.actions
        targets = self.default_dof_pos + self.env_cfg["action_scale"] * motor_actions

        # The policy's joint order can differ from the simulator's DOF order.
        self.robot.control_dofs_position(targets[:, self.actions_dof_idx], self.control_dof_idx)
        self.scene.step()
        self.episode_length_buf += 1

        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(self.inv_base_init_quat, self.base_quat),
            rpy=True,
            degrees=True,
        )
        inverse_quat = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), inverse_quat)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), inverse_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inverse_quat)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)

        time_out = self.episode_length_buf >= self.max_episode_length
        roll_failed = self.base_euler[:, 0].abs() > self.env_cfg["termination_if_roll_greater_than"]
        pitch_failed = self.base_euler[:, 1].abs() > self.env_cfg["termination_if_pitch_greater_than"]
        solver_error = self.scene.rigid_solver.get_error_envs_mask()
        failure = roll_failed | pitch_failed | solver_error
        self.reset_buf = time_out | failure

        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            reward = reward_func() * self.reward_scales[name]
            reward = torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0).masked_fill(solver_error, 0.0)
            self.rew_buf += reward
            self.episode_sums[name] += reward

        self._resample_commands(self.episode_length_buf % self.command_interval == 0)
        self.extras["time_outs"] = (time_out & ~failure).to(dtype=gs.tc_float)
        self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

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
