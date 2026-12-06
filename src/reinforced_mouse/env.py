"""Isaac Lab environment: a touch-only Micromouse in a random labyrinth.

What the policy gets to see
    Five numbers per step: the three touch sensors (0 or 1) and the two wheel commands it sent last.
    No position, no heading, no distance sensors, no map.

What only the critic sees (training only)
    True position, heading, walls and the way to the target. See :meth:`MouseMazeEnv._privileged`.

What the policy does
    Sets the speed of the left and right wheel, each in [-1, 1].
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import isaaclab.sim as sim_utils
import torch
import warp as wp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from newton import ModelFlags

from .assets import (
    ASSET_DIR,
    TOUCH_NAMES,
    WALL_MARGIN,
    WHEEL_JOINTS,
    MouseGeometry,
    build_arena,
    build_mouse,
    wall_name,
)
from .maze import MazePool, MazeSpec, wall_limit

GEOMETRY = MouseGeometry()
WALL_HEIGHT = 0.05

POLICY_OBS_DIM = len(TOUCH_NAMES) + len(WHEEL_JOINTS)
CRITIC_OBS_DIM = 24


@configclass
class MouseSceneCfg(InteractiveSceneCfg):
    """One arena and one mouse per environment."""

    arena: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Arena", spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET_DIR / "arena.usda"))
    )
    mouse: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Mouse",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSET_DIR / "mouse.usda"),
            articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, GEOMETRY.wheel_radius), joint_pos={".*": 0.0}),
        actuators={
            # A velocity servo. Stall force at the floor is about 2 * 0.006 / 0.016 = 0.75 N.
            "wheels": ImplicitActuatorCfg(
                joint_names_expr=[".*_wheel_joint"],
                stiffness=0.0,
                damping=2.0e-3,
                joint_effort_limit=6.0e-3,
                armature=2.0e-6,
            )
        },
    )
    touch: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Mouse/chassis",
        sensor_shape_prim_expr=["{ENV_REGEX_NS}/Mouse/chassis/touch_[^/]*"],
    )


@configclass
class MouseMazeEnvCfg(DirectRLEnvCfg):
    """Settings of the environment. Create it with :func:`make_env_cfg`."""

    # spaces
    observation_space: int = POLICY_OBS_DIM
    state_space: int = CRITIC_OBS_DIM
    action_space: int = len(WHEEL_JOINTS)

    # timing: physics at 200 Hz, the network acts at 20 Hz
    decimation: int = 10
    episode_length_s: float = 60.0
    compute_final_obs: bool = True
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=10,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=160,
                nconmax=40,
                iterations=20,
                ls_iterations=50,
                cone="pyramidal",
                integrator="implicitfast",
                # Walls change size and place at every reset. Newton's own collision pipeline reads them
                # fresh each step; MuJoCo's keeps bounds that were computed once.
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(broad_phase="explicit"),
            # How early contacts are created. The default of 1 cm is made for human-sized robots.
            default_shape_cfg=NewtonShapeCfg(gap=0.001),
        ),
    )
    scene: MouseSceneCfg = MouseSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True)

    # robot
    max_speed: float = 0.4
    """Floor speed of a wheel at full command [m/s]."""
    touch_threshold: float = 0.02
    """Contact force that closes a touch switch [N]."""

    # labyrinths
    maze: MazeSpec = MazeSpec()
    num_train_mazes: int = 4096
    num_eval_mazes: int = 1024
    train_maze_seed: int = 1
    eval_maze_seed: int = 1_000_003
    """Evaluation labyrinths come from their own seed and are never used for training."""
    evaluation: bool = False
    """Use the evaluation labyrinths: environment ``i`` always gets labyrinth ``i``, from its real start."""
    random_start_probability: float = 0.5
    """Training only: how often to start in a random cell with a random heading."""
    start_position_noise: float = 0.015
    """Maximum offset from the cell centre at the start [m]."""
    start_heading_noise: float = 0.25
    """Maximum heading error at the start [rad]."""

    # reward
    reward_progress: float = 1.0
    """Per cell of corridor travelled towards the target (negative when moving away)."""
    reward_target: float = 5.0
    """For reaching the target."""
    reward_step: float = -0.01
    """Per control step, so that faster is better."""


def make_env_cfg(num_envs: int, device: str = "cuda:0", seed: int = 0, **overrides) -> MouseMazeEnvCfg:
    """Create the environment settings and write the USD files they refer to."""
    cfg = MouseMazeEnvCfg()
    for name, value in overrides.items():
        if not hasattr(cfg, name):
            raise ValueError(f"Unknown environment setting: {name!r}")
        setattr(cfg, name, value)
    if isinstance(cfg.maze, dict):
        cfg.maze = MazeSpec(**cfg.maze)
    cfg.scene.num_envs = num_envs
    cfg.sim.device = device
    cfg.seed = seed

    side = cfg.maze.grid * cfg.maze.cell_size
    cfg.scene.env_spacing = side + 0.4
    walls = wall_limit(cfg.maze)
    build_mouse(ASSET_DIR / "mouse.usda", GEOMETRY)
    arena = build_arena(ASSET_DIR / f"arena_{cfg.maze.grid}x{walls}.usda", side, walls, WALL_HEIGHT)
    cfg.scene.arena.spawn.usd_path = str(arena)
    return cfg


class _Mazes:
    """A :class:`MazePool` as tensors."""

    def __init__(self, pool: MazePool, device: str):
        def tensor(array):
            return torch.as_tensor(array, device=device)

        self.pool = pool
        self.walls = tensor(pool.walls)
        self.wall_used = tensor(pool.wall_used)
        self.start = tensor(pool.start)
        self.start_heading = tensor(pool.start_heading)
        self.steps = tensor(pool.steps_to_target)
        self.next_cells = tensor(pool.next_cells)
        self.openings = tensor(pool.openings)

    def __len__(self) -> int:
        return len(self.pool)


class MouseMazeEnv(DirectRLEnv):
    """Vectorized labyrinth environment. Every environment has its own labyrinth."""

    cfg: MouseMazeEnvCfg

    def __init__(self, cfg: MouseMazeEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.mouse = self.scene["mouse"]
        self.touch_sensor = self.scene["touch"]
        self._wheel_ids = self._ids(self.mouse.find_joints(list(WHEEL_JOINTS), preserve_order=True)[0])
        self._touch_ids = self._ids(self.touch_sensor.find_sensors(list(TOUCH_NAMES), preserve_order=True)[0])

        spec = cfg.maze
        self.pitch = spec.cell_size
        self.half_side = spec.grid * spec.cell_size / 2
        walls = wall_limit(spec)
        if cfg.evaluation:
            pool = MazePool.generate(spec, cfg.num_eval_mazes, cfg.eval_maze_seed, walls)
        else:
            pool = MazePool.generate(spec, cfg.num_train_mazes, cfg.train_maze_seed, walls)
        self.mazes = _Mazes(pool, self.device)
        self._bind_walls(walls)

        n, device = self.num_envs, self.device
        self.maze_ids = torch.zeros(n, dtype=torch.long, device=device)
        self.actions = torch.zeros(n, len(WHEEL_JOINTS), device=device)
        self.distance = torch.zeros(n, device=device)
        self.progress = torch.zeros(n, device=device)
        self.reached_target = torch.zeros(n, dtype=torch.bool, device=device)
        self.tipped_over = torch.zeros(n, dtype=torch.bool, device=device)

    # -- control ------------------------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions.clamp(-1.0, 1.0)
        self._wheel_targets = self.actions * (self.cfg.max_speed / GEOMETRY.wheel_radius)

    def _apply_action(self) -> None:
        self.mouse.actuators.target_command.set_velocity_index(value=self._wheel_targets, joint_ids=self._wheel_ids)

    # -- observations -------------------------------------------------------------------------------

    def touch(self) -> torch.Tensor:
        """Left, centre and right touch sensor as 0 or 1. Shape (num_envs, 3)."""
        forces = self.touch_sensor.data.net_normal_forces_w.torch[:, self._touch_ids]
        return (forces.norm(dim=-1) > self.cfg.touch_threshold).float()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        touch = self.touch()
        policy = torch.cat((touch, self.actions), dim=-1)
        return {"policy": policy, "critic": torch.cat((policy, self._privileged()), dim=-1)}

    def _privileged(self) -> torch.Tensor:
        """What only the critic may know. Shape (num_envs, 19)."""
        position, heading = self.planar_pose()
        cell = self._cell(position)
        offset = (position - self._centre(cell)) / self.pitch
        following = self.mazes.next_cells[self.maze_ids, cell[:, 0], cell[:, 1]]
        after = self.mazes.next_cells[self.maze_ids, following[:, 0], following[:, 1]]
        cos, sin = heading.cos(), heading.sin()

        def to_mouse_frame(v: torch.Tensor) -> torch.Tensor:
            return torch.stack((cos * v[:, 0] + sin * v[:, 1], cos * v[:, 1] - sin * v[:, 0]), dim=-1)

        velocity = self.mouse.data.root_com_vel_w.torch
        return torch.cat(
            (
                offset,
                torch.stack((cos, sin), dim=-1),
                to_mouse_frame(offset),
                to_mouse_frame((following - cell).float()),
                to_mouse_frame((after - following).float()),
                self.mazes.openings[self.maze_ids, cell[:, 0], cell[:, 1]].float(),
                to_mouse_frame(velocity[:, :2]) / self.cfg.max_speed,
                velocity[:, 5:6] / 10.0,
                (self.distance / self.pitch / 20.0).unsqueeze(-1),
                (self.episode_length_buf / self.max_episode_length).unsqueeze(-1),
            ),
            dim=-1,
        )

    # -- reward and termination ---------------------------------------------------------------------

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        position, _ = self.planar_pose()
        distance = self.distance_to_target(position)
        self.progress = self.distance - distance
        self.distance = distance
        self.reached_target = distance < 0.35 * self.pitch
        self.tipped_over = self.mouse.data.projected_gravity_b.torch[:, 2] > -0.7
        time_out = self.episode_length_buf >= self.max_episode_length
        terminated = self.reached_target | self.tipped_over
        return terminated, time_out & ~terminated

    def _get_rewards(self) -> torch.Tensor:
        return (
            self.cfg.reward_progress * self.progress / self.pitch
            + self.cfg.reward_target * self.reached_target
            - self.cfg.reward_target * self.tipped_over
            + self.cfg.reward_step
        )

    # -- reset --------------------------------------------------------------------------------------

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device).long()
        count = len(ids)

        if self.cfg.evaluation:
            self.maze_ids[ids] = ids % len(self.mazes)
        else:
            self.maze_ids[ids] = torch.randint(len(self.mazes), (count,), device=self.device)
        maze = self.maze_ids[ids]
        self._place_walls(ids)

        cell, heading = self.mazes.start[maze], self.mazes.start_heading[maze]
        if not self.cfg.evaluation:
            elsewhere = torch.rand(count, device=self.device) < self.cfg.random_start_probability
            random_cell = self._random_cells(maze)
            random_heading = torch.randint(4, (count,), device=self.device) * (math.pi / 2)
            cell = torch.where(elsewhere[:, None], random_cell, cell)
            heading = torch.where(elsewhere, random_heading, heading)
        position = self._centre(cell) + self._noise((count, 2), self.cfg.start_position_noise)
        heading = heading + self._noise((count,), self.cfg.start_heading_noise)

        pose = torch.zeros(count, 7, device=self.device)
        pose[:, :2] = position + self.scene.env_origins[ids, :2]
        pose[:, 2] = self.scene.env_origins[ids, 2] + GEOMETRY.wheel_radius
        pose[:, 5], pose[:, 6] = (heading / 2).sin(), (heading / 2).cos()  # quaternion as (x, y, z, w)
        index = ids.to(torch.int32)
        self.mouse.write_root_pose_to_sim_index(root_pose=pose, env_ids=index)
        self.mouse.write_root_velocity_to_sim_index(root_velocity=torch.zeros(count, 6, device=self.device), env_ids=index)
        wheels = torch.zeros(count, self.mouse.num_joints, device=self.device)
        self.mouse.write_joint_position_to_sim_index(position=wheels, env_ids=index)
        self.mouse.write_joint_velocity_to_sim_index(velocity=wheels, env_ids=index)

        self.actions[ids] = 0.0
        self.distance[ids] = self._distance(maze, position)

    # -- geometry -----------------------------------------------------------------------------------

    def planar_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Position relative to the centre of the arena [m] and heading [rad]."""
        pose = self.mouse.data.root_link_pose_w.torch
        position = pose[:, :2] - self.scene.env_origins[:, :2]
        x, y, z, w = pose[:, 3:7].unbind(-1)
        return position, torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def distance_to_target(self, position: torch.Tensor) -> torch.Tensor:
        """Length of the way to the target through the corridors [m]."""
        return self._distance(self.maze_ids, position)

    def _distance(self, maze: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        cell = self._cell(position)
        following = self.mazes.next_cells[maze, cell[:, 0], cell[:, 1]]
        steps = self.mazes.steps[maze, cell[:, 0], cell[:, 1]].clamp(min=0)
        # Straight to the opening that leads on, then cell by cell. In the target cell the "opening" is the
        # cell centre itself, because the target cell is its own successor.
        waypoint = (self._centre(cell) + self._centre(following)) / 2
        return (position - waypoint).norm(dim=-1) + (steps - 0.5).clamp(min=0) * self.pitch

    def _cell(self, position: torch.Tensor) -> torch.Tensor:
        cell = ((position + self.half_side) / self.pitch).floor().long()
        return cell.clamp(0, self.cfg.maze.grid - 1)

    def _centre(self, cell: torch.Tensor) -> torch.Tensor:
        return (cell + 0.5) * self.pitch - self.half_side

    def _random_cells(self, maze: torch.Tensor) -> torch.Tensor:
        """A random reachable cell, other than the target, of each given maze."""
        candidates = (self.mazes.steps[maze] > 0).flatten(1).float()
        flat = torch.multinomial(candidates, 1).squeeze(-1)
        grid = self.cfg.maze.grid
        return torch.stack((flat // grid, flat % grid), dim=-1)

    def _noise(self, shape: tuple[int, ...], limit: float) -> torch.Tensor:
        return (2 * torch.rand(shape, device=self.device) - 1) * limit

    def _ids(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=self.device)

    # -- walls --------------------------------------------------------------------------------------

    def _bind_walls(self, count: int) -> None:
        """Find the wall boxes of every environment in the Newton model."""
        self._newton = self.sim.physics_manager
        model = self._newton.get_model()
        index_of = {label: index for index, label in enumerate(model.shape_label)}
        paths = [f"/World/envs/env_{env}/Arena/" for env in range(self.num_envs)]
        ids = [[index_of[path + wall_name(wall)] for wall in range(count)] for path in paths]
        self._wall_shapes = torch.tensor(ids, dtype=torch.long, device=self.device)
        self._shape_transform = wp.to_torch(model.shape_transform)
        self._shape_scale = wp.to_torch(model.shape_scale)

    def _place_walls(self, env_ids: torch.Tensor) -> None:
        """Arrange the wall boxes of the given environments into their labyrinths."""
        maze = self.maze_ids[env_ids]
        boxes, used = self.mazes.walls[maze], self.mazes.wall_used[maze]
        origins = self.scene.env_origins[env_ids]
        shapes = self._wall_shapes[env_ids]

        transform = torch.zeros(*shapes.shape, 7, device=self.device)
        transform[..., :2] = boxes[..., :2] - self.half_side + origins[:, None, :2]
        # Boxes this labyrinth does not need are parked far below the floor.
        transform[..., 2] = torch.where(used, WALL_HEIGHT / 2, -10.0) + origins[:, None, 2]
        transform[..., 6] = 1.0
        scale = torch.full((*shapes.shape, 3), WALL_HEIGHT / 2, device=self.device)
        scale[..., :2] = torch.where(used[..., None], boxes[..., 2:] - WALL_MARGIN, 0.01)

        self._shape_transform[shapes] = transform
        self._shape_scale[shapes] = scale
        self._newton.add_model_change(ModelFlags.SHAPE_PROPERTIES)
