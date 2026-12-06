import numpy as np
import pytest

from reinforced_mouse.maze import MazePool, MazeSpec, count_turns, generate_maze, wall_limit

SPECS = [MazeSpec(), MazeSpec(dead_ends=0), MazeSpec(grid=4, turns=4), MazeSpec(grid=8, turns=20, dead_ends=6)]


@pytest.fixture(params=SPECS, ids=lambda s: f"grid{s.grid}-turns{s.turns}-dead{s.dead_ends}")
def mazes(request):
    rng = np.random.default_rng(0)
    return [generate_maze(request.param, rng) for _ in range(100)]


def test_route_has_the_requested_number_of_turns(mazes):
    for maze in mazes:
        assert abs(maze.num_turns - maze.spec.turns) <= maze.spec.turns_tolerance
        assert len(set(maze.route)) == len(maze.route)


def test_labyrinth_has_no_loops_and_is_connected(mazes):
    for maze in mazes:
        assert len(maze.links) == len(maze.cells) - 1
        assert (maze.steps_to_target() >= 0).sum() == len(maze.cells)


def test_following_next_cells_reproduces_the_route(mazes):
    for maze in mazes:
        following, cell, visited = maze.next_cells(), maze.start, [maze.start]
        while cell != maze.target:
            cell = tuple(int(v) for v in following[cell])
            visited.append(cell)
        assert tuple(visited) == maze.route
        assert maze.steps_to_target()[maze.start] == len(maze.route) - 1


def test_walls_block_exactly_the_closed_borders(mazes):
    for maze in mazes[:20]:
        boxes, pitch = maze.wall_boxes(), maze.spec.cell_size
        for i, j in maze.cells:
            for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                x, y = (i + 0.5 + di / 2) * pitch, (j + 0.5 + dj / 2) * pitch
                blocked = ((np.abs(boxes[:, 0] - x) <= boxes[:, 2]) & (np.abs(boxes[:, 1] - y) <= boxes[:, 3])).any()
                assert blocked != maze.is_open((i, j), (i + di, j + dj))


def test_pool_is_reproducible_and_fits_the_wall_limit():
    spec = MazeSpec()
    a, b = MazePool.generate(spec, 200, seed=3), MazePool.generate(spec, 200, seed=3)
    assert [m.route for m in a.mazes] == [m.route for m in b.mazes]
    assert a.max_walls <= wall_limit(spec)
    with pytest.raises(ValueError):
        MazePool(a.mazes, max_walls=3)


def test_count_turns():
    assert count_turns([(0, 0), (1, 0), (2, 0)]) == 0
    assert count_turns([(0, 0), (1, 0), (1, 1), (2, 1)]) == 2
