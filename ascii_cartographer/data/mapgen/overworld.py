"""Overworld terrain patches: open-air blob-based noise, not a walled-in dungeon.

Each cell starts as a weighted random pick among grass/water/tree/mountain, then a
majority-vote smoothing pass (like the cave CA, but with four terrain classes instead
of two) turns the salt-and-pepper noise into readable blobs. Grass is the only
floor-class glyph here, so afterward we keep just the largest connected grass blob and
paint over any leftover, disconnected grass patches.
"""

from __future__ import annotations

import random
from collections import Counter, deque

from ascii_cartographer.glyphs import FLOOR, GRID_H, GRID_W, MOUNTAIN, START, TREE, WATER, GeneratedMap

TERRAIN_GLYPHS = (FLOOR, TREE, WATER, MOUNTAIN)
SMOOTH_STEPS = 3

# Named biome weight presets over (grass, tree, water, mountain). describe.py uses the
# `biome` feature key, derived from whichever terrain ends up dominant, to pick templates.
BIOME_WEIGHTS = {
    "plains": (0.60, 0.20, 0.12, 0.08),
    "forest": (0.30, 0.55, 0.10, 0.05),
    "wetland": (0.35, 0.15, 0.45, 0.05),
    "highland": (0.35, 0.15, 0.05, 0.45),
}


def _weighted_terrain(rng: random.Random, weights: tuple[float, float, float, float]) -> str:
    return rng.choices(TERRAIN_GLYPHS, weights=weights, k=1)[0]


def _smooth(grid: list[list[str]]) -> list[list[str]]:
    new_grid = [row[:] for row in grid]
    for y in range(GRID_H):
        for x in range(GRID_W):
            counts = Counter()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                        counts[grid[ny][nx]] += 1
            new_grid[y][x] = counts.most_common(1)[0][0]
    return new_grid


def _flood_components(grid: list[list[str]], glyph: str) -> list[set[tuple[int, int]]]:
    seen: set[tuple[int, int]] = set()
    components = []
    for y in range(GRID_H):
        for x in range(GRID_W):
            if grid[y][x] != glyph or (x, y) in seen:
                continue
            component = set()
            queue = deque([(x, y)])
            seen.add((x, y))
            while queue:
                cx, cy = queue.popleft()
                component.add((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H and grid[ny][nx] == glyph and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        queue.append((nx, ny))
            components.append(component)
    return components


def generate(seed: int, biome: str | None = None) -> GeneratedMap:
    """Generate one overworld terrain patch deterministically from `seed`."""
    rng = random.Random(seed)
    if biome is None:
        biome = rng.choice(list(BIOME_WEIGHTS))
    weights = BIOME_WEIGHTS[biome]

    grid = [[_weighted_terrain(rng, weights) for _ in range(GRID_W)] for _ in range(GRID_H)]
    for _ in range(SMOOTH_STEPS):
        grid = _smooth(grid)

    components = _flood_components(grid, FLOOR)
    if components:
        largest = max(components, key=len)
        for y in range(GRID_H):
            for x in range(GRID_W):
                if grid[y][x] == FLOOR and (x, y) not in largest:
                    # repaint the stranded patch as whatever obstacle dominates its
                    # neighborhood, falling back to tree if that is somehow also grass
                    counts = Counter()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < GRID_W and 0 <= ny < GRID_H and grid[ny][nx] != FLOOR:
                                counts[grid[ny][nx]] += 1
                    grid[y][x] = counts.most_common(1)[0][0] if counts else TREE
    else:
        largest = set()

    if not largest:
        # degenerate roll with no grass at all: carve a small clearing at the center
        cx, cy = GRID_W // 2, GRID_H // 2
        for y in range(cy - 1, cy + 2):
            for x in range(cx - 2, cx + 3):
                grid[y][x] = FLOOR
        largest = {(x, y) for y in range(cy - 1, cy + 2) for x in range(cx - 2, cx + 3)}

    start_pos = min(largest, key=lambda p: (p[1], p[0]))
    grid[start_pos[1]][start_pos[0]] = START

    grid_rows = ["".join(row) for row in grid]
    total = GRID_W * GRID_H
    fractions = {
        glyph: round(sum(row.count(glyph) for row in grid_rows) / total, 3) for glyph in TERRAIN_GLYPHS
    }
    features = {
        "biome": biome,
        "grass_frac": fractions[FLOOR],
        "tree_frac": fractions[TREE],
        "water_frac": fractions[WATER],
        "mountain_frac": fractions[MOUNTAIN],
    }
    return GeneratedMap(grid=grid_rows, kind="overworld", seed=seed, features=features)
