"""Random Micromouse labyrinths with a controlled number of corners.

A labyrinth is a small grid of square cells. One winding route with a fixed number of 90-degree
corners leads from the start cell to the target cell, and short dead ends can branch off it. There
are no loops, so exactly one route reaches the target.

Everything here is plain NumPy. :class:`MazePool` packs many labyrinths into fixed-size arrays so
the simulation can hand a different one to each environment at every reset.

Coordinates: cell ``(i, j)`` has its centre at ``((i + 0.5) * cell, (j + 0.5) * cell)``, with x
growing with ``i`` and y growing with ``j``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

Cell = tuple[int, int]

#: Unit steps, counter-clockwise from +x. The index times 90 degrees is the heading.
DIRECTIONS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


@dataclass
class MazeSpec:
    """What kind of labyrinth to generate."""

    grid: int = 6
    """Cells per side."""
    turns: int = 15
    """Number of 90-degree corners on the route from start to target."""
    turns_tolerance: int = 1
    """Accepted deviation from :attr:`turns`."""
    dead_ends: int = 3
    """Number of dead-end branches to try to add."""
    dead_end_length: int = 2
    """Maximum length of a dead-end branch, in cells."""
    cell_size: float = 0.18
    """Distance between neighbouring cell centres [m]. 18 cm is the classic Micromouse size."""
    wall_thickness: float = 0.012
    """Wall thickness [m]. 12 mm is the classic Micromouse size."""


@dataclass(frozen=True)
class Maze:
    """One labyrinth."""

    spec: MazeSpec
    route: tuple[Cell, ...]
    """Cells from start to target, both included."""
    links: frozenset[frozenset[Cell]]
    """Pairs of neighbouring cells with no wall between them."""

    @property
    def start(self) -> Cell:
        return self.route[0]

    @property
    def target(self) -> Cell:
        return self.route[-1]

    @property
    def start_heading(self) -> float:
        """Heading [rad] that points out of the start cell along the route."""
        return _direction(self.route[0], self.route[1]) * np.pi / 2

    @property
    def num_turns(self) -> int:
        return count_turns(self.route)

    @property
    def cells(self) -> set[Cell]:
        """All cells the mouse can reach."""
        return {cell for link in self.links for cell in link}

    def is_open(self, a: Cell, b: Cell) -> bool:
        return frozenset((a, b)) in self.links

    def neighbours(self, cell: Cell) -> list[Cell]:
        candidates = [(cell[0] + dx, cell[1] + dy) for dx, dy in DIRECTIONS]
        return [other for other in candidates if self.is_open(cell, other)]

    def steps_to_target(self) -> np.ndarray:
        """Cells left to the target along the corridors. Shape (grid, grid), -1 if unreachable."""
        steps = np.full((self.spec.grid, self.spec.grid), -1, dtype=np.int64)
        steps[self.target] = 0
        queue = deque([self.target])
        while queue:
            cell = queue.popleft()
            for other in self.neighbours(cell):
                if steps[other] < 0:
                    steps[other] = steps[cell] + 1
                    queue.append(other)
        return steps

    def next_cells(self) -> np.ndarray:
        """Next cell towards the target, shape (grid, grid, 2). Target and unused cells map to themselves."""
        n = self.spec.grid
        steps = self.steps_to_target()
        result = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), axis=-1)
        for cell in self.cells - {self.target}:
            result[cell] = min(self.neighbours(cell), key=lambda other: steps[other])
        return result

    def openings(self) -> np.ndarray:
        """Whether each cell is open towards each of :data:`DIRECTIONS`. Shape (grid, grid, 4)."""
        result = np.zeros((self.spec.grid, self.spec.grid, 4), dtype=bool)
        for cell in self.cells:
            for index, (dx, dy) in enumerate(DIRECTIONS):
                result[cell][index] = self.is_open(cell, (cell[0] + dx, cell[1] + dy))
        return result

    def wall_boxes(self) -> np.ndarray:
        """Walls as axis-aligned boxes ``(centre x, centre y, half size x, half size y)`` [m].

        Only walls that border a reachable cell are built, and collinear neighbours are merged into
        one box. Merging matters for physics as well as speed: the mouse slides along walls, and
        joints between boxes can snag it.
        """
        n, pitch, half = self.spec.grid, self.spec.cell_size, self.spec.wall_thickness / 2
        cells = self.cells

        def needs_wall(a: Cell, b: Cell) -> bool:
            return (a in cells or b in cells) and not self.is_open(a, b)

        boxes = []
        for line in range(n + 1):
            vertical = [needs_wall((line - 1, k), (line, k)) for k in range(n)]
            horizontal = [needs_wall((k, line - 1), (k, line)) for k in range(n)]
            for first, last in _runs(vertical):
                boxes.append((line * pitch, (first + last) / 2 * pitch, half, (last - first) / 2 * pitch + half))
            for first, last in _runs(horizontal):
                boxes.append(((first + last) / 2 * pitch, line * pitch, (last - first) / 2 * pitch + half, half))
        return np.array(boxes, dtype=np.float32)

    def ascii(self) -> str:
        """Text drawing of the labyrinth, for logs and debugging."""
        n, cells = self.spec.grid, self.cells
        rows = []
        for j in reversed(range(n + 1)):
            line = "+"
            for i in range(n):
                wall = ((i, j) in cells or (i, j - 1) in cells) and not self.is_open((i, j), (i, j - 1))
                line += ("---" if wall else "   ") + "+"
            rows.append(line)
            if j == 0:
                break
            line = ""
            for i in range(n + 1):
                a, b = (i - 1, j - 1), (i, j - 1)
                line += "|" if (a in cells or b in cells) and not self.is_open(a, b) else " "
                if i < n:
                    line += " S " if b == self.start else " T " if b == self.target else "   " if b in cells else "###"
            rows.append(line)
        return "\n".join(rows)


class MazePool:
    """Many labyrinths packed into fixed-size arrays, ready to be copied to the GPU."""

    def __init__(self, mazes: list[Maze], max_walls: int | None = None):
        if not mazes:
            raise ValueError("A maze pool needs at least one maze.")
        self.mazes = mazes
        self.spec = mazes[0].spec
        boxes = [maze.wall_boxes() for maze in mazes]
        needed = max(len(b) for b in boxes)
        self.max_walls = needed if max_walls is None else max_walls
        if needed > self.max_walls:
            raise ValueError(f"A maze needs {needed} wall boxes but only {self.max_walls} are available.")

        count = len(mazes)
        self.walls = np.zeros((count, self.max_walls, 4), dtype=np.float32)
        self.wall_used = np.zeros((count, self.max_walls), dtype=bool)
        for index, b in enumerate(boxes):
            self.walls[index, : len(b)] = b
            self.wall_used[index, : len(b)] = True
        self.start = np.array([maze.start for maze in mazes], dtype=np.int64)
        self.target = np.array([maze.target for maze in mazes], dtype=np.int64)
        self.start_heading = np.array([maze.start_heading for maze in mazes], dtype=np.float32)
        self.steps_to_target = np.stack([maze.steps_to_target() for maze in mazes])
        self.next_cells = np.stack([maze.next_cells() for maze in mazes])
        self.openings = np.stack([maze.openings() for maze in mazes])

    def __len__(self) -> int:
        return len(self.mazes)

    @classmethod
    def generate(cls, spec: MazeSpec, count: int, seed: int, max_walls: int | None = None) -> MazePool:
        rng = np.random.default_rng(seed)
        return cls([generate_maze(spec, rng) for _ in range(count)], max_walls)


def wall_limit(spec: MazeSpec) -> int:
    """Upper bound on the wall boxes any labyrinth of this spec can need.

    Each of the ``2 * (grid + 1)`` grid lines holds ``grid`` segments, so at most every second one
    can start a separate run.
    """
    return 2 * (spec.grid + 1) * ((spec.grid + 1) // 2)


def count_turns(route: tuple[Cell, ...] | list[Cell]) -> int:
    headings = [_direction(a, b) for a, b in zip(route, route[1:])]
    return sum(a != b for a, b in zip(headings, headings[1:]))


def generate_maze(spec: MazeSpec, rng: np.random.Generator, max_tries: int = 10_000) -> Maze:
    """Generate one labyrinth whose route has ``spec.turns`` +- ``spec.turns_tolerance`` corners."""
    for _ in range(max_tries):
        route = _random_route(spec, rng)
        if route is not None:
            links = {frozenset(pair) for pair in zip(route, route[1:])}
            _add_dead_ends(spec, rng, route, links)
            return Maze(spec=spec, route=tuple(route), links=frozenset(links))
    raise RuntimeError(f"No route with {spec.turns} turns found on a {spec.grid}x{spec.grid} grid.")


def _random_route(spec: MazeSpec, rng: np.random.Generator) -> list[Cell] | None:
    """Self-avoiding random walk that stops at the wanted number of corners, or None if it got stuck."""
    wanted = spec.turns + int(rng.integers(-spec.turns_tolerance, spec.turns_tolerance + 1))
    cell = (int(rng.integers(spec.grid)), int(rng.integers(spec.grid)))
    route, visited, heading, turns = [cell], {cell}, None, 0
    while True:
        options = []
        for index, (dx, dy) in enumerate(DIRECTIONS):
            other = (cell[0] + dx, cell[1] + dy)
            if _inside(spec, other) and other not in visited:
                options.append((index, other))
        if not options:
            return None
        index, cell = options[rng.integers(len(options))]
        turns += heading is not None and index != heading
        heading = index
        route.append(cell)
        visited.add(cell)
        if turns == wanted:
            return route


def _add_dead_ends(spec: MazeSpec, rng: np.random.Generator, route: list[Cell], links: set[frozenset[Cell]]) -> None:
    """Grow short branches off the route into unused cells."""
    used = set(route)
    # Branching off the target would not be a dead end the mouse ever has to escape from.
    anchors = [route[index] for index in rng.permutation(len(route) - 1)]
    added = 0
    for anchor in anchors:
        if added == spec.dead_ends:
            return
        cell, length = anchor, 0
        for _ in range(int(rng.integers(1, spec.dead_end_length + 1))):
            free = [(cell[0] + dx, cell[1] + dy) for dx, dy in DIRECTIONS]
            free = [other for other in free if _inside(spec, other) and other not in used]
            if not free:
                break
            other = free[rng.integers(len(free))]
            links.add(frozenset((cell, other)))
            used.add(other)
            cell, length = other, length + 1
        added += length > 0


def _inside(spec: MazeSpec, cell: Cell) -> bool:
    return 0 <= cell[0] < spec.grid and 0 <= cell[1] < spec.grid


def _direction(a: Cell, b: Cell) -> int:
    return DIRECTIONS.index((b[0] - a[0], b[1] - a[1]))


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Half-open index ranges of consecutive True values."""
    runs, first = [], None
    for index, flag in enumerate([*flags, False]):
        if flag and first is None:
            first = index
        elif not flag and first is not None:
            runs.append((first, index))
            first = None
    return runs
