"""Drunkard's-walk tunnels.

A random 4-way walker carves floor starting from the center, biased to keep going in
its last direction so corridors read as corridors rather than static, and stops once a
target floor coverage is hit. Connected by construction: every carved tile is 4-adjacent
to the previous one.
"""

from __future__ import annotations

import random
from collections import deque

from ascii_cartographer.glyphs import (
    FLOOR,
    GRID_H,
    GRID_W,
    STAIRS,
    START,
    WALL,
    GeneratedMap,
    floor_fraction,
)

MIN_COVERAGE = 0.35
MAX_COVERAGE = 0.45
DIRECTION_BIAS = 0.6  # probability of repeating the last direction
MAX_STEPS = 20_000

DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def _bfs_farthest(grid: list[list[str]], start: tuple[int, int]) -> tuple[int, int]:
    seen = {start}
    queue = deque([start])
    farthest = start
    while queue:
        x, y = queue.popleft()
        farthest = (x, y)
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < GRID_W and 0 <= ny < GRID_H and grid[ny][nx] == FLOOR and (nx, ny) not in seen:
                seen.add((nx, ny))
                queue.append((nx, ny))
    return farthest


def generate(seed: int, target_coverage: float | None = None) -> GeneratedMap:
    """Generate one drunkard's-walk tunnel network deterministically from `seed`."""
    rng = random.Random(seed)
    if target_coverage is None:
        target_coverage = rng.uniform(MIN_COVERAGE, MAX_COVERAGE)

    grid = [[WALL for _ in range(GRID_W)] for _ in range(GRID_H)]
    walkable_area = (GRID_W - 2) * (GRID_H - 2)
    target_tiles = int(walkable_area * target_coverage)

    x, y = GRID_W // 2, GRID_H // 2
    grid[y][x] = FLOOR
    start_pos = (x, y)
    carved = 1
    last_dir = rng.choice(DIRECTIONS)
    steps = 0
    while carved < target_tiles and steps < MAX_STEPS:
        steps += 1
        if rng.random() < DIRECTION_BIAS:
            dx, dy = last_dir
        else:
            dx, dy = rng.choice(DIRECTIONS)
        nx, ny = x + dx, y + dy
        if 1 <= nx <= GRID_W - 2 and 1 <= ny <= GRID_H - 2:
            x, y = nx, ny
            last_dir = (dx, dy)
            if grid[y][x] == WALL:
                grid[y][x] = FLOOR
                carved += 1
        # bumping the border just turns the walker around next iteration

    grid[start_pos[1]][start_pos[0]] = START
    stairs_pos = (x, y)  # the walker's final resting tile: naturally far from the start
    if stairs_pos == start_pos:
        stairs_pos = _bfs_farthest(grid, start_pos)
    if stairs_pos != start_pos:
        grid[stairs_pos[1]][stairs_pos[0]] = STAIRS

    grid_rows = ["".join(row) for row in grid]
    features = {
        "carved_tiles": carved,
        "density": round(floor_fraction(grid_rows), 3),
        "has_stairs": stairs_pos != start_pos,
        "winding": True,
    }
    return GeneratedMap(grid=grid_rows, kind="walk", seed=seed, features=features)
