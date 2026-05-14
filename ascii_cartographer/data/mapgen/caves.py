"""Cellular-automata caves (classic RogueBasin 4-5 rule).

Random fill ~45% wall, iterate the smoothing rule a handful of steps, then keep only
the largest connected floor blob (flood fill) so the result is connected by
construction rather than by luck.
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

FILL_PROB = 0.45
STEPS = 5
BIRTH_LIMIT = 5  # a cell becomes wall if it has >= this many wall neighbors


def _count_wall_neighbors(grid: list[list[str]], x: int, y: int) -> int:
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= GRID_W or ny >= GRID_H:
                count += 1  # out of bounds counts as wall
            elif grid[ny][nx] == WALL:
                count += 1
    return count


def _step(grid: list[list[str]]) -> list[list[str]]:
    new_grid = [[WALL for _ in range(GRID_W)] for _ in range(GRID_H)]
    for y in range(GRID_H):
        for x in range(GRID_W):
            walls = _count_wall_neighbors(grid, x, y)
            new_grid[y][x] = WALL if walls >= BIRTH_LIMIT else FLOOR
    return new_grid


def _flood_components(grid: list[list[str]]) -> list[set[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    components = []
    for y in range(GRID_H):
        for x in range(GRID_W):
            if grid[y][x] != FLOOR or (x, y) in seen:
                continue
            component = set()
            queue = deque([(x, y)])
            seen.add((x, y))
            while queue:
                cx, cy = queue.popleft()
                component.add((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H and grid[ny][nx] == FLOOR and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        queue.append((nx, ny))
            components.append(component)
    return components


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


def generate(seed: int, steps: int = STEPS, fill_prob: float = FILL_PROB) -> GeneratedMap:
    """Generate one CA cave deterministically from `seed`."""
    rng = random.Random(seed)
    grid = [[WALL for _ in range(GRID_W)] for _ in range(GRID_H)]
    for y in range(1, GRID_H - 1):
        for x in range(1, GRID_W - 1):
            grid[y][x] = WALL if rng.random() < fill_prob else FLOOR

    for _ in range(steps):
        grid = _step(grid)
        # keep the outer ring solid so the map stays walled in
        for x in range(GRID_W):
            grid[0][x] = WALL
            grid[GRID_H - 1][x] = WALL
        for y in range(GRID_H):
            grid[y][0] = WALL
            grid[y][GRID_W - 1] = WALL

    components = _flood_components(grid)
    if not components:
        # degenerate all-wall roll: carve a minimal room so there is something to stand on
        for y in range(GRID_H // 2 - 1, GRID_H // 2 + 2):
            for x in range(GRID_W // 2 - 2, GRID_W // 2 + 3):
                grid[y][x] = FLOOR
        components = _flood_components(grid)

    largest = max(components, key=len)
    for y in range(GRID_H):
        for x in range(GRID_W):
            if grid[y][x] == FLOOR and (x, y) not in largest:
                grid[y][x] = WALL

    start_pos = min(largest, key=lambda p: (p[1], p[0]))
    grid[start_pos[1]][start_pos[0]] = START
    stairs_pos = _bfs_farthest(grid, start_pos)
    if stairs_pos != start_pos:
        grid[stairs_pos[1]][stairs_pos[0]] = STAIRS

    grid_rows = ["".join(row) for row in grid]
    features = {
        "chamber_tiles": len(largest),
        "density": round(floor_fraction(grid_rows), 3),
        "has_stairs": stairs_pos != start_pos,
        "organic": True,
    }
    return GeneratedMap(grid=grid_rows, kind="caves", seed=seed, features=features)
