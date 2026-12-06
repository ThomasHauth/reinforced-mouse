"""Tests of the simulated mouse. They need an NVIDIA GPU."""

import math

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs an NVIDIA GPU", allow_module_level=True)

from reinforced_mouse.assets import MouseGeometry
from reinforced_mouse.env import CRITIC_OBS_DIM, POLICY_OBS_DIM, MouseMazeEnv, make_env_cfg
from reinforced_mouse.rollout import WallFollower, run

NUM_ENVS = 64


@pytest.fixture(scope="module")
def env():
    # Isaac Lab allows one simulation per process, so all tests share this one.
    env = MouseMazeEnv(make_env_cfg(NUM_ENVS, evaluation=True, num_eval_mazes=NUM_ENVS))
    yield env
    env.close()


def place(env, position, heading):
    """Put every mouse at a position relative to the centre of its arena."""
    n = env.num_envs
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, :2] = position + env.scene.env_origins[:, :2]
    pose[:, 2] = MouseGeometry().wheel_radius
    pose[:, 5], pose[:, 6] = torch.sin(heading / 2), torch.cos(heading / 2)
    env.mouse.write_root_pose_to_sim_index(root_pose=pose)
    env.mouse.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))


def drive(env, left, right, steps):
    action = torch.tensor([[left, right]], device=env.device).expand(env.num_envs, 2)
    touched = torch.zeros(env.num_envs, 3, device=env.device)
    for _ in range(steps):
        obs, *_ = env.step(action)
        touched = torch.maximum(touched, obs["policy"][:, :3])
    return obs, touched


def closed_directions(env):
    """For every environment, a heading in which the start cell has a wall."""
    start = env.mazes.start[env.maze_ids]
    openings = env.mazes.openings[env.maze_ids, start[:, 0], start[:, 1]]
    return (~openings).float().argmax(dim=-1) * (math.pi / 2)


def test_observation_shapes(env):
    obs, _ = env.reset()
    assert obs["policy"].shape == (NUM_ENVS, POLICY_OBS_DIM)
    assert obs["critic"].shape == (NUM_ENVS, CRITIC_OBS_DIM)


def test_mouse_rests_still_and_untouched(env):
    env.reset()
    before, heading_before = env.planar_pose()
    before, heading_before = before.clone(), heading_before.clone()
    _, touched = drive(env, 0.0, 0.0, 20)
    after, heading_after = env.planar_pose()
    assert (after - before).norm(dim=-1).max() < 1e-3
    assert (heading_after - heading_before).abs().max() < 1e-2
    assert touched.sum() == 0


def test_mouse_drives_at_the_commanded_speed(env):
    env.reset()
    start, _ = env.planar_pose()
    heading = env.mazes.start_heading[env.maze_ids]
    place(env, start.clone(), heading)
    drive(env, 0.5, 0.5, 4)
    velocity = env.mouse.data.root_com_vel_w.torch[:, :2]
    forward = velocity[:, 0] * torch.cos(heading) + velocity[:, 1] * torch.sin(heading)
    assert torch.allclose(forward, torch.full_like(forward, 0.5 * env.cfg.max_speed), rtol=0.1)


def test_mouse_turns_left_when_the_right_wheel_is_faster(env):
    env.reset()
    drive(env, -0.3, 0.3, 5)
    assert (env.mouse.data.root_com_vel_w.torch[:, 5] > 1.0).all()


@pytest.mark.parametrize(
    ("angle", "expected"), [(0.0, (0, 1, 0)), (math.radians(35), (0, 0, 1)), (-math.radians(35), (1, 0, 0))]
)
def test_the_right_sensor_feels_the_wall(env, angle, expected):
    # Heading to the left of the wall's normal means that the right corner hits first, and vice versa.
    env.reset()
    normal = closed_directions(env)
    centre = env._centre(env.mazes.start[env.maze_ids])
    place(env, centre, normal + angle)
    first = torch.zeros(env.num_envs, 3, device=env.device)
    for _ in range(12):
        obs, *_ = env.step(torch.full((env.num_envs, 2), 0.4, device=env.device))
        touch = obs["policy"][:, :3]
        first = torch.where(first.any(dim=-1, keepdim=True), first, touch)
    assert first.any(dim=-1).all(), "every mouse must feel the wall"
    hit = (first == torch.tensor(expected, device=env.device, dtype=first.dtype)).all(dim=-1)
    assert hit.float().mean() > 0.95


def test_walls_hold_and_mice_stay_in_the_corridors(env):
    env.reset()
    generator = torch.Generator(device=env.device).manual_seed(0)
    action = torch.zeros(env.num_envs, 2, device=env.device)
    for step in range(300):
        if step % 10 == 0:
            action = 2 * torch.rand(env.num_envs, 2, device=env.device, generator=generator) - 0.6
        env.step(action)
        cell = env._cell(env.planar_pose()[0])
        assert (env.mazes.steps[env.maze_ids, cell[:, 0], cell[:, 1]] >= 0).all()
        assert not env.tipped_over.any()


def test_distance_shrinks_along_the_route(env):
    env.reset()
    for index in range(8):
        maze = env.mazes.pool.mazes[int(env.maze_ids[index])]
        cells = torch.tensor(maze.route, device=env.device)
        ids = env.maze_ids[index].expand(len(cells))
        distance = env._distance(ids, env._centre(cells))
        assert (distance[1:] < distance[:-1]).all()
        assert distance[-1].item() == pytest.approx(0.0, abs=1e-5)


def test_touch_is_enough_to_solve_the_labyrinth(env):
    assert run(env, WallFollower()).success_rate > 0.5
