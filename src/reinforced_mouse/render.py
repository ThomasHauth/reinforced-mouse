"""Top-down drawings of recorded runs as an animated GIF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .assets import TOUCH_NAMES, MouseGeometry
from .rollout import Rollout

BACKGROUND, FLOOR, WALL = (24, 26, 32), (44, 48, 58), (214, 218, 226)
TARGET, TRAIL, BODY = (46, 125, 84), (94, 140, 200), (120, 170, 235)
PAD_OFF, PAD_ON = (96, 100, 112), (255, 92, 56)


def save_gif(
    rollout: Rollout,
    path: Path,
    indices: list[int],
    columns: int = 3,
    tile: int = 260,
    speedup: float = 2.0,
    fps: int = 20,
) -> Path:
    """Draw the chosen runs next to each other. Finished runs wait in the target until all are done."""
    oversample = 2
    steps_per_frame = max(1, round(speedup / (fps * rollout.step_dt)))
    last = int(rollout.steps[indices].max())
    backgrounds = [_draw_maze(rollout, index, tile * oversample) for index in indices]
    rows = -(-len(indices) // columns)
    frames = []
    for step in [*range(0, last, steps_per_frame), *[last - 1] * fps]:
        sheet = Image.new("RGB", (columns * tile, rows * tile), BACKGROUND)
        for slot, index in enumerate(indices):
            image = backgrounds[slot].copy()
            _draw_mouse(image, rollout, index, min(step, int(rollout.steps[index]) - 1))
            image = image.resize((tile, tile), Image.LANCZOS)
            sheet.paste(image, (slot % columns * tile, slot // columns * tile))
        frames.append(sheet.quantize(64, dither=Image.Dither.NONE))
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=1000 // fps, loop=0, optimize=True)
    return path


class _View:
    """Converts arena coordinates [m] to pixels."""

    def __init__(self, rollout: Rollout, index: int, size: int):
        spec = rollout.mazes[index].spec
        self.half = spec.grid * spec.cell_size / 2
        self.scale = size / (2 * self.half + 0.06)
        self.middle = size / 2

    def __call__(self, points: np.ndarray) -> list[tuple[float, float]]:
        points = np.atleast_2d(points)
        return [(self.middle + x * self.scale, self.middle - y * self.scale) for x, y in points]

    def box(self, x: float, y: float, hx: float, hy: float) -> list[tuple[float, float]]:
        return [self([[x - hx, y + hy]])[0], self([[x + hx, y - hy]])[0]]


def _draw_maze(rollout: Rollout, index: int, size: int) -> Image.Image:
    maze, view = rollout.mazes[index], _View(rollout, index, size)
    pitch = maze.spec.cell_size
    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for i, j in maze.cells:
        color = TARGET if (i, j) == maze.target else FLOOR
        draw.rectangle(view.box((i + 0.5) * pitch - view.half, (j + 0.5) * pitch - view.half, pitch / 2, pitch / 2), color)
    for x, y, hx, hy in maze.wall_boxes():
        draw.rectangle(view.box(x - view.half, y - view.half, hx, hy), WALL)
    return image


def _draw_mouse(image: Image.Image, rollout: Rollout, index: int, step: int) -> None:
    g, view, draw = MouseGeometry(), _View(rollout, index, image.width), ImageDraw.Draw(image)
    trail = rollout.position[index, : step + 1]
    if len(trail) > 1:
        draw.line(view(trail), fill=TRAIL, width=3)
    position, heading = rollout.position[index, step], rollout.heading[index, step]

    def polygon(x: float, y: float, yaw: float, length: float, width: float, color) -> None:
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (length / 2, width / 2)
        corners = corners @ _rotation(yaw).T + (x, y)
        draw.polygon(view(corners @ _rotation(heading).T + position), fill=color)

    polygon(0, 0, 0, g.body_length, g.body_width, BODY)
    for side in (1, -1):
        polygon(0, side * g.track / 2, 0, 2 * g.wheel_radius, g.wheel_width, BACKGROUND)
    for name, pressed in zip(TOUCH_NAMES, rollout.touch[index, step]):
        x, y, yaw, width = g.pads[name]
        polygon(x, y, np.radians(yaw), 2 * g.pad_thickness, width, PAD_ON if pressed else PAD_OFF)


def _rotation(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
